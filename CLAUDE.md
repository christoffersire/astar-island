# Astar Island — Project Instructions

## Current Best Strategy

**V10** (`strategies/v10_validated.py`) — realistic backtest mean 83.55 (budget=50), live scores 86.9 (R21).
- Cross-seed pooling (csw=0.10), 1D regime kernel (bw=0.10), no Markov blend (mb=0, mub=0)
- Defaults tuned via 40K-task config sweep (576 configs × 14 rounds × 5 realizations)
- Query value: +5.5 pts (budget=0→50), +3.9 pts from first 10 queries alone
- Pure prior (budget=0) scores ~77.4 — always use all 50 queries
- Per-round optimal configs vary significantly — use `gcp/round_optimizer.py` at round time

## Data Pipeline

### Ground Truth
- **Official GT**: fetched from `GET /astar-island/analysis/{round_id}/{seed_idx}`
- **Cache**: `data/ground_truth_cache.json` (19 rounds, 95 seeds)
- **Refresh**: `python cache_ground_truth.py` (requires AINM_TOKEN)

### Preprocessed Data (fast loading)
- **GCS**: `gs://astar-island-data/preprocessed/{round_id}/`
- **Local**: `data/preprocessed/{round_id}/`
- **Contents per round**:
  - `gt_seed_N.npy` — (40,40,6) official GT probability distributions
  - `initial_grid_seed_N.npy` — (40,40) year-0 terrain grid
  - `transitions.npz` — Markov transition matrices per context key
  - `seed_N_year50.npy` — (n_replays,40,40) replay year-50 outcomes
  - `parameters.json` — survival_rate + wealth_port per replay
- **Regenerate**: `python gcp/preprocess_replays.py --all` on a VM with replays
- **Size**: 26MB preprocessed vs 17GB raw JSON (800x compression)
- Components auto-detect preprocessed data and use it when available

### Raw Replays
- **GCS**: `gs://astar-island-data/replays/` (17GB, 16.4k files)
- **Local on VMs**: `data/replays/{round_id}/seed_{N}/replay_*.json`
- Only needed for preprocessing — backtests should use preprocessed data

## Round Deployment Workflow

**CRITICAL: Test before submitting.** Only 5 submissions (1 per seed), resubmission untested. Always use all 50 queries (+5.5 pts vs pure prior).

1. **Analyze all 5 seeds** (0-5 min): Fetch grids, run `/analyze-round`, record `n_settlements`, `n_ports`, `n_coastal`
2. **Run round optimizer on GCP** (5-15 min): `bash gcp/deploy_round_optimizer.sh <settl> <ports> <coastal>` — DB lookup + refinement sweep finds best config for this map
3. **Deploy winning config with budget=50** (15-25 min): Single submission after evidence-based config selection
4. **Hard deadline**: Always leave 10-min buffer before round close
5. **Emergency (<5 min left)**: Deploy V10 default immediately — even budget=0 scores ~77

### Config Database
Pre-computed config → performance mapping for instant round-time lookup. Refresh after adding new GT data:
```bash
bash gcp/deploy_config_db.sh 5   # 5 VMs, ~2 min, auto-deletes
# Then merge: python gcp/precompute_config_db.py --merge results/config_db_*.json --output results/config_db.json
```

### Pre-round analysis tool
```python
from components.round_strategizer import RoundStrategizer
rs = RoundStrategizer()
rs.v10_scores = {...}  # from latest backtest
analysis = rs.analyze(initial_grid)
print(analysis.summary())
```

## Backtesting

### Quick backtest (standard mock — fast)
```python
from evaluation.backtest import backtest_strategy
from strategies.v10_validated import V10Strategy
result = backtest_strategy(V10Strategy)
```

### Realistic backtest (competition-faithful)
```python
from evaluation.backtest import backtest_strategy_realistic
result = backtest_strategy_realistic(V10Strategy, n_realizations=5)
```
Uses fixed year-50 realizations per seed — no noise averaging from repeated queries.

### GCP backtests
Run on existing VMs (reuse `astar-backtest` c2-standard-60). Never create many small VMs — parallelize within one large machine using ProcessPoolExecutor.

## Compute Resources

Unlimited GCP compute available. Project: `ai-nm26osl-1799`, zone: `europe-north1-b`.

**Policy**: Reuse existing large VMs. Only create new VMs when truly needed. Use `c2-standard-60` for parallel workloads. Delete VMs when done to avoid cost.

**Active VMs**: Check with `gcloud compute instances list --project=ai-nm26osl-1799`

Deployment scripts are in `gcp/`.

## Architecture Decision Records (ADRs)

Track significant architectural decisions in `docs/adr/` using the format:

- File: `docs/adr/NNNN-title.md` (zero-padded sequence number)
- Template:
  ```
  # NNNN. Title

  **Date:** YYYY-MM-DD
  **Status:** proposed | accepted | deprecated | superseded by NNNN

  ## Context
  What is the issue that we're seeing that is motivating this decision?

  ## Decision
  What is the change that we're proposing?

  ## Consequences
  What becomes easier or more difficult because of this change?
  ```

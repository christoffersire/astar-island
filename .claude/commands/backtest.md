---
name: backtest
description: Run leave-one-round-out cross-validation on a prediction strategy for the Astar Island competition. Use this whenever evaluating a strategy, comparing approaches, checking if code changes improve scores, or when the user says "backtest", "cross-validate", "evaluate strategy", "compare strategies", or "how does X score". Even if they just say "test it" or "how good is it" in the context of this project, use this skill.
argument-hint: <strategy-name|all|compare|realistic>
allowed-tools:
  - Read
  - Write
  - Edit
  - Bash
  - Grep
  - Glob
---

# Backtest: Cross-Validated Strategy Evaluation

Run leave-one-round-out cross-validation using `evaluation/backtest.py`. Two modes available:

- **Standard** (`backtest_strategy`): re-samples observation per query (faster, slightly optimistic)
- **Realistic** (`backtest_strategy_realistic`): fixed year-50 realization per seed (competition-faithful, use for final validation)

## Current Baselines (19 rounds, standard mock)

| Strategy | Mean | Worst | Notes |
|---|---|---|---|
| V3Plus | 77.39 | 61.85 | Binary regime |
| V9 | 76.77 | 60.53 | Continuous regime, 1D kernel |
| **V10** | **84.49** | **56.50** | Class-aware floors + cross-seed pooling |

## Step 1: Determine What to Backtest

| Argument | Action |
|---|---|
| `v10` or empty | Backtest V10Strategy (current best) |
| `v9` | Backtest V9Strategy |
| `v3_plus` or `v3+` | Backtest V3PlusStrategy |
| `all` or `compare` | Compare V10, V9, V3Plus |
| `realistic` | Run V10 with realistic backtest (5-10 realizations) |
| Other text | Treat as custom approach description |

## Step 2: Run the Backtest

### Standard backtest (fast, ~40s on GCP)

```python
import sys
sys.path.insert(0, '.')

from evaluation.backtest import backtest_strategy
from strategies.v10_validated import V10Strategy

result = backtest_strategy(V10Strategy)
print(f"Strategy: {result.strategy_name}")
print(f"Overall mean: {result.overall_mean:.2f}")
print(f"Worst fold: {result.worst_fold:.2f}")
print(f"Per-regime: {result.per_regime}")
for round_id, score in sorted(result.per_round.items()):
    print(f"  {round_id[:8]}: {score:.2f}")
```

### Realistic backtest (competition-faithful)

```python
from evaluation.backtest import backtest_strategy_realistic
from strategies.v10_validated import V10Strategy

result = backtest_strategy_realistic(V10Strategy, n_realizations=5)
print(f"Mean: {result.overall_mean:.2f} (worst: {result.worst_fold:.2f})")
for rid, score in sorted(result.per_round.items()):
    std = result.per_round_std.get(rid, 0)
    print(f"  {rid[:8]}: {score:.2f} ±{std:.2f}")
```

### GCP backtest (for slow configs with Markov/replays)

Use existing VM — **never create many small VMs**, parallelize on one large machine:

```bash
gcloud compute ssh astar-backtest --zone=europe-north1-b --project=ai-nm26osl-1799 --command="
cd ~/astar-island && source ~/venv/bin/activate
python3 -u gcp/backtest_v9_v10.py
"
```

**Preprocessed data**: If `data/preprocessed/` exists on the VM, MarkovPredictor and ParameterExtractor will auto-use it (~100x faster). Sync from GCS: `gsutil -m rsync -r gs://astar-island-data/preprocessed/ data/preprocessed/`

## Step 3: Report Results

Present results with context:

- Compare to V10 baseline (84.49 standard / ~82 realistic)
- Highlight strongest/weakest rounds
- Collapse vs survival performance
- Worst fold risk (high variance = risky in competition)

## Step 4: Custom Approaches

For quick evaluation of a described approach, use the `/evaluate` skill instead.

## Data Locations

- **GT cache**: `data/ground_truth_cache.json` (19 rounds, 95 seeds)
- **Preprocessed**: `data/preprocessed/{round_id}/` or `gs://astar-island-data/preprocessed/`
- **Replays**: `data/replays/` or `gs://astar-island-data/replays/`
- **Refresh GT**: `python cache_ground_truth.py` (requires AINM_TOKEN)

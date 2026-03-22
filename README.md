# Astar Island Solver

Competition solver for the [Astar Island](https://app.ainm.no/docs/astar-island/overview) challenge — predicting terrain probability distributions on a Norse civilization simulator.

## Quick Start

```bash
# Set token
export AINM_TOKEN="your_jwt_token"

# Run solver on active round
python solve_v6.py

# Run backtest (19-round LOO, ~20 min)
python backtest_v6_fast.py
```

## Architecture

**solve_v6.py** — Production solver. Pipeline:
1. Fetch active round, observe 50 viewports (10/seed)
2. Estimate survival/expansion rates from observations
3. Find 5 nearest historical rounds by regime similarity
4. Build feature lookup from nearest rounds (v2 features: terrain, adjacency, distance, cluster)
5. Key-level Bayesian update: pool observations by feature key for round-specific correction
6. Blend 20% near-1 + 80% near-5 predictions
7. Blended rescaling (50% rescaled + 50% unrescaled) to reduce tail risk
8. Cell-level Bayesian observation blending
9. Submit

**Current performance** (19-round LOO backtest):
- Mean: **82.3**, Median: ~84
- Best: 89, Worst: 63
- 89% of rounds ≥ 80

## Key Files

| File | Purpose |
|------|---------|
| `solve_v6.py` | Production solver |
| `solve_v5.py` | Previous solver (baseline) |
| `feature_predictor.py` | V1 feature extraction + scoring |
| `feature_predictor_v2.py` | V2 features (distance, cluster, adj_plains) |
| `build_replay_model_v2.py` | Build combined GT + replay model |
| `sim_v5.py` | Local simulator (calibrated from replays) |
| `fit_params.py` | Parameter fitting from observations |
| `backtest_v6_fast.py` | Fast LOO backtest via pre-computed accumulators |
| `harvest_replays.py` | Collect replays from `/replay` endpoint |
| `analyze_replay.py` | Compare local sim vs server replays |
| `regime_predictor.py` | Regime detection utilities |
| `build_replay_db.py` | Build replay database from JSON files |

## Data

Stored in GCS (`gs://astar-island-data/`):
- `replays/` — 12K+ server replays (14 GB), 17 rounds × 5 seeds × 88-250 replays
- `configs/replay_model_v2.json` — Pre-built feature + Markov model
- `ground_truth/` — GT cache for all 19 completed rounds
- `training/` — JAX/XGBoost trained models

Local (`data/`):
- `ground_truth_cache.json` — 19 rounds, 95 seeds of ground truth
- `replay_model_v2.json` — Combined GT + replay feature lookup + Markov transitions
- `runs/` — Saved predictions per round

## Archived

`archive/` contains superseded solvers (v1-v4), old simulators, experimental ML models, and one-off analysis scripts.

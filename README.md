# Astar Island Solver

Competition solver for the [Astar Island](https://app.ainm.no/docs/astar-island/overview) challenge — predicting terrain probability distributions on a Norse civilization simulator.

## Quick Start

```bash
# Install dependencies
pip install xgboost scikit-learn scipy numpy requests

# Set token
export AINM_TOKEN="your_jwt_token"

# Run solver on active round
python solve_v6.py

# Run backtest (22-round LOO, ~20 min)
python backtest_v6_fast.py
```

## Architecture

**solve_v6.py** — Production solver. Pipeline:
1. Fetch active round, observe 50 viewports (10/seed)
2. Estimate survival/expansion rates from observations
3. Find 5 nearest historical rounds by regime similarity
4. Build feature lookup from nearest rounds (near-1 20% + near-5 80% blend)
5. Key-level Bayesian update: pool observations by feature key (ps=80)
6. Blended rescaling on lookup only (50% rescaled + 50% unrescaled)
7. **Regime-conditioned XGBoost ensemble** (trained on ALL rounds with
   survival/expansion rates + interaction features as input — the key innovation)
8. Adaptive XGBoost blend weight by nearest-round distance (50-70%)
9. Light spatial smoothing (sigma=0.3) + cell-level Bayesian observation blend (ps=20)
10. Submit

**Current performance** (22-round LOO backtest):
- Mean: **~84**, Median: ~85
- Best: **~90**, Worst: ~66
- ~82% of rounds ≥ 80

## Key Files

| File | Purpose |
|------|---------|
| `solve_v6.py` | Production solver |
| `solve_v5.py` | Previous solver (baseline) |
| `feature_predictor.py` | V1 feature extraction + scoring utilities |
| `feature_predictor_v2.py` | V2 features (distance, cluster, adj_plains) |
| `build_replay_model_v2.py` | Build combined GT + replay model |
| `sim_v5.py` | Local simulator (calibrated from 1020 server replays) |
| `fit_params.py` | Parameter fitting from observations |
| `backtest_v6_fast.py` | Fast LOO backtest via pre-computed accumulators |
| `harvest_replays.py` | Collect replays from `/replay` endpoint |
| `analyze_replay.py` | Compare local sim vs server replays |
| `regime_predictor.py` | Regime detection utilities |
| `build_replay_db.py` | Build replay database from JSON files |

## Data

Stored in GCS (`gs://astar-island-data/`):
- `replays/` — 19K+ server replays (~15 GB), 22 rounds × 5 seeds
- `configs/replay_model_v2.json` — Pre-built feature + Markov model
- `ground_truth/` — GT cache for all completed rounds

Local (`data/`):
- `ground_truth_cache.json` — 22 rounds, 110 seeds of ground truth
- `replay_model_v2.json` — Combined GT + replay feature lookup + Markov transitions

## Key Insights

1. **Regime-conditioned XGBoost** was the biggest single improvement (+4 mean). By including survival/expansion rates as input features, the model learns how local cell features interact with different hidden game parameters — enabling interpolation to unseen regimes.

2. **Interaction features** (e.g., `adj_settlement × survival_rate`) capture non-linear regime-feature relationships that neither the lookup table nor basic XGBoost can express.

3. **Don't double-count regime adjustments.** If the model already has rates as features, applying explicit rate rescaling on top hurts (regression to mean). Rescale only the lookup component.

4. **Nearest-round matching** beats all-rounds averaging for feature lookups. The hidden parameters vary dramatically across rounds — using all rounds dilutes the signal.

5. **Key-level Bayesian update** pools observations across cells with the same feature key, giving 3-20+ samples per key instead of 1 per cell. Much stronger signal for round-specific correction.

## Archived

`archive/` contains superseded solvers (v1-v4), old simulators, experimental ML models (CNN, per-step XGBoost), and one-off analysis scripts.

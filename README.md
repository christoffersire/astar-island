# Astar Island Solver

Competition solver for the [Astar Island](https://app.ainm.no/docs/astar-island/overview) challenge — predicting terrain probability distributions on a 40×40 Norse civilization simulator observed through a limited viewport.

## Quick Start

```bash
# Install dependencies
pip install xgboost scikit-learn scipy numpy requests

# Set token
export AINM_TOKEN="your_jwt_token"

# Run solver on active round
python solve_v6.py

# Run backtest (22-round LOO)
python backtest_v6_fast.py
```

## The Challenge

Each round, a 40×40 Norse world is simulated for 50 years with hidden parameters. Settlements grow, factions clash, ruins form and get reclaimed. You get 50 API queries (each revealing a 15×15 viewport of one stochastic final outcome) across 5 seeds to predict the probability distribution of 6 terrain classes for every cell. Scored by entropy-weighted KL divergence.

## Architecture

**solve_v6.py** — Production solver pipeline:

1. **Observe**: 50 viewports (10/seed), placed by settlement density + model entropy
2. **Estimate regime**: Pool observations across seeds to compute survival/expansion rates
3. **Nearest-round matching**: Find 5 past rounds with most similar rates
4. **Feature lookup**: V2 features (terrain, adjacency, distance, cluster, adj_plains) → probability distribution. Near-1 (20%) + near-5 (80%) blend
5. **Key-level Bayesian update**: Pool observations by feature key (ps=80) for round-specific correction
6. **Blended rescaling**: 50% rescaled + 50% unrescaled on lookup only (XGBoost already has rates as features — rescaling it would double-count)
7. **Regime-conditioned XGBoost ensemble**: Trained on ALL rounds with survival/expansion rates + 7 interaction features as input. 250 trees, depth 5, lr 0.05
8. **Adaptive blend**: 50-70% XGBoost weight by nearest-round distance
9. **Post-processing**: Gaussian smoothing (sigma=0.3) + Bayesian observation blend (ps=20)

**Performance** (22-round LOO backtest):
- Mean: **~84**, Median: ~85
- Best: **~90** (blended), **~92** (XGBoost standalone)
- Worst: ~66
- ~82% of rounds ≥ 80

## Key Files

| File | Purpose |
|------|---------|
| `solve_v6.py` | Production solver |
| `solve_v5.py` | Previous solver (baseline, ~80 mean) |
| `feature_predictor.py` | V1 feature extraction + KL scoring utilities |
| `feature_predictor_v2.py` | V2 features (distance, cluster, adj_plains) |
| `build_replay_model_v2.py` | Build combined GT + replay feature/Markov model |
| `sim_v5.py` | Local simulator calibrated from 1020 server replays |
| `fit_params.py` | Parameter fitting from observations |
| `backtest_v6_fast.py` | Fast LOO backtest via pre-computed accumulators |
| `harvest_replays.py` | Collect replays from `/replay` endpoint |
| `analyze_replay.py` | Compare local sim vs server replays frame-by-frame |
| `regime_predictor.py` | Regime detection utilities |
| `build_replay_db.py` | Build replay database from JSON files |

## Data

**GCS** (`gs://astar-island-data/`):
- `replays/` — 19K+ server replays (~15 GB), 22 rounds × 5 seeds × 80-250 replays each
- `configs/replay_model_v2.json` — Pre-built feature + Markov model (1B+ transitions)
- `ground_truth/ground_truth_cache.json` — GT distributions for all completed rounds

**Local** (`data/`):
- `ground_truth_cache.json` — 22 rounds, 110 seeds of ground truth distributions
- `replay_model_v2.json` — Combined GT + replay feature lookup + Markov transitions

## Key Insights

1. **Regime-conditioned XGBoost** was the single biggest improvement (+4 mean over the v5 baseline). By including observed survival/expansion rates as input features, the model learns how local cell features interact with different hidden game parameters — enabling interpolation to unseen regimes rather than selecting from discrete nearest matches.

2. **Interaction features** (e.g., `adj_settlement × survival_rate`, `cluster_size × survival_rate`) capture non-linear regime-feature relationships. A settlement surrounded by 3 neighbors behaves very differently in a high-survival regime vs a collapse regime — interaction terms encode this directly.

3. **Don't double-count regime adjustments.** If the XGBoost already has regime rates as features, applying explicit rate rescaling on top causes regression to the mean. Only rescale the lookup component. (Credit: insight from Torbjorn's ensemble_blender.py)

4. **Nearest-round matching** beats all-rounds averaging for feature lookups. Hidden parameters vary dramatically — a single global lookup dilutes regime-specific signal. But the XGBoost benefits from ALL rounds because it conditions on regime rates explicitly.

5. **Key-level Bayesian update** pools observations across cells with the same feature key. With 10 viewports covering ~1400 cells mapped to ~170 keys, each key gets 3-20+ observations — much stronger signal than per-cell updates (1 sample each).

6. **More training rounds = higher ceiling.** Each new round adds ~0.1-0.2 to both mean and ceiling as the XGBoost gets better regime coverage. Going from 6 to 22 rounds improved mean by ~4 points.

7. **Replay empirical ceiling** with 100-250 same-map replays is 88-91. To score above 91, you need a simulator that closely matches the server's mechanics or a model that captures position-specific spatial dynamics beyond local features.

## What We Tried That Didn't Work

- **CNN (UNet) for grid-to-grid prediction**: 97 on training, 59 on LOO — massive overfitting with only 85 unique maps
- **Local simulator (sim_v5)**: Correct high-level mechanics (ruin rebuilding, food mean reversion) but 11-47 point spatial error — settlements expand in wrong places
- **ML death/expansion models (XGBoost per-step)**: 91.7% death accuracy, 86.1% expansion accuracy, but too slow for per-step simulation and don't capture multi-agent temporal dynamics
- **Settlement data from API**: Logged but unused — single stochastic observations are too noisy
- **Gaussian-weighted sample training**: Raises ceiling (+0.4) but hurts mean (-0.2) and floor (-0.3)
- **Stacking (lookup prediction as XGBoost feature)**: Data leakage between training/test lookup predictions

## Archived

`archive/` contains superseded solvers (v1-v4), old simulators (v2-v4), experimental ML models (CNN, per-step XGBoost), calibration scripts, and one-off analysis scripts.

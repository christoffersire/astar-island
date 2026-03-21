# Parallel Session: Regime Estimation & Strategy Diversification

## Context

We're competing in NM i AI 2026 (Astar Island challenge). We predict 6-class terrain probability distributions on a 40×40 Norse civilization simulator. Scored on entropy-weighted KL divergence: `score = 100 * exp(-3 * weighted_KL)`.

**Current state:** We have a modular strategy architecture with 4 strategies (v3, v3+, v5, v7) all scoring ~79.5 in backtest. A separate session is building a covariance-based ensemble blending framework that finds optimal blend weights per regime using portfolio theory (minimum worst-fold KL, continuous regime blending, Ledoit-Wolf shrinkage).

**The ensemble framework needs two things this session should investigate:**
1. Better regime estimation (the continuous α that drives weight selection)
2. More diverse strategies (more uncorrelated "assets" for the portfolio)

## Part 1: Better Regime Estimation

### Current approach
- Binary regime detection: 10 viewport queries → observe settlements → survival_rate → "survival" or "collapse"
- Cutoff at 10% survival rate
- `components/regime_detection.py` has the implementation

### What we want
A continuous regime estimator that predicts survival rate (0-1) from multiple signals:

**Map-only features (available before any queries):**
- Settlement count, port count, coastal settlement count
- Settlement clustering (all isolated vs clustered)
- Forest density, mountain barriers
- Quadrant balance
- Features from `feature_predictor_v2.py` (distance maps, cluster sizes, adjacency patterns)

**Historical correlation:**
- 14 completed rounds with known survival rates (see `data/ground_truth/cache.json`)
- Map features → survival rate mapping across these rounds
- Is there a predictive model? Even a simple regression?

**Observation-based refinement:**
- After 5-10 queries, refine the map-only estimate with observed survival evidence
- Bayesian update: prior from map features, likelihood from observations

### Tasks
1. Load all 14 rounds, extract map features, compute actual survival rates
2. Analyze correlation between map features and survival rate
3. Test simple regression models (even linear) for predicting survival rate from map features alone
4. Compare: how accurate is map-only prediction vs 10-query observation-based detection?
5. Prototype a `ContinuousRegimeEstimator` class with methods:
   - `estimate_from_map(initial_grid) -> (survival_rate_estimate, confidence)`
   - `refine_from_observations(observations, initial_grid) -> (updated_estimate, updated_confidence)`

### Key data points
```
Round     Settlements  Ports  Coastal  SurvRate
ae78003a  39           1      0        0.43
fd3c92ff  46           0      4        0.33
8e839974  52           3      4        0.23
f1dac9a9  33           4      3        0.02  (collapse)
76909e29  33           0      0        0.42
71451d74  30           1      1        0.44
7b4bda99  43           0      0        0.23
795bfb1f  45           1      3        0.60
324fde07  33           0      2        0.48
75e625c3  39           3      0        0.06  (collapse)
2a341ace  33           1      3        0.27
c5cdf100  60           4      3        0.07  (collapse)
36e581f1  44           1      4        0.47
d0a2c894  53           2      2        0.51
```

Note the pattern: **3-4 ports strongly predicts collapse** (all 3 collapse rounds have 3+ ports). This alone might be a better regime signal than 10 queries.

## Part 2: Strategy Diversification

### Current strategies and their foundations
- **v3_regime**: Regime detection + feature lookup tables (shared_types: terrain, adj_settlement, adj_forest, coastal)
- **v3_plus**: v3 + Bayesian Dirichlet observation updates (40 extra queries)
- **v5_bayesian**: Dual Beta-Binomial prior + Markov integration
- **v7**: Multi-scenario ensemble (replays + feature lookups + Markov + optional JAX)

### The problem
All strategies share the same feature lookup foundation. Their errors are likely correlated — they all fail the same way on collapse rounds. The portfolio needs uncorrelated assets.

### Strategy ideas to investigate
1. **Pure Markov predictor** — `components/markov_predictor.py` exists but is only used as a component. Test it standalone. It uses replay transition matrices which are a completely different signal from feature lookups.

2. **Distance-weighted feature lookup** — `feature_predictor_v2.py` has richer features (settlement distance, cluster size). Build a strategy around it. Different feature space = different errors.

3. **Replay-only strategy** — Use `simulation/replay_db.py` transition tables directly without blending with feature lookups. Pure replay signal.

4. **Neighborhood-context strategy** — Predict each cell based on its full local neighborhood (3×3 or 5×5 patch), using historical lookup. Different spatial encoding = different error patterns.

5. **Spatial smoothing strategy** — Take any base prediction and apply Gaussian smoothing of residuals (the MinXEnt analysis showed +3pt gain from this). Simple but potentially uncorrelated with unsmoothed strategies.

### Tasks
1. Backtest the existing 4 strategies and save per-cell predictions (not just scores) — needed for covariance analysis
2. Implement 2-3 new strategy candidates from the list above
3. Backtest them and check: are their error patterns different from existing strategies?
4. Compute cross-strategy correlation of prediction errors — which pairs are most uncorrelated?
5. Register promising new strategies in `strategies/registry.py`

### Success criteria
- At least 2 new strategies with backtest scores > 70 (they don't need to be individually great)
- Cross-strategy error correlation < 0.7 with existing strategies (uncorrelated errors)
- When blended with covariance weights, the ensemble worst-fold improves by > 2 points

## Files to read for context
- `strategies/base.py` — Strategy interface (must implement)
- `strategies/registry.py` — Registration system
- `components/feature_lookup.py` — Current feature lookup (v1 features)
- `feature_predictor_v2.py` — Enhanced features (root dir, pre-modular)
- `components/regime_detection.py` — Current binary regime detection
- `components/markov_predictor.py` — Markov transition predictor
- `simulation/replay_db.py` — Replay transition table builder
- `evaluation/backtest.py` — Leave-one-round-out framework
- `core/scoring.py` — Competition metric
- `data/ground_truth/cache.json` — All training data
- Memory files in `.claude/projects/*/memory/` — Competition context, scores, findings

## Constraints
- All new code must follow the modular architecture (strategies inherit from `Strategy`, components are reusable)
- Tests should be added in `tests/`
- Don't modify existing strategies — we need them as baselines
- The covariance ensemble framework (separate session) will consume whatever strategies and regime estimator this session produces

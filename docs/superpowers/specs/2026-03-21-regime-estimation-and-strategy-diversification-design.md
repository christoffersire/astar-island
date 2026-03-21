# Regime Estimation & Strategy Diversification

**Date:** 2026-03-21
**Status:** approved

## Overview

Two parallel worktrees that feed the covariance-based ensemble blending framework (developed in a separate session):

1. **Worktree 1 — Continuous Regime Estimation:** Replace binary survival/collapse detection with a continuous survival rate estimator using map features, cell-level replay models, and Bayesian observation refinement.
2. **Worktree 2 — Strategy Diversification:** Add 3 new prediction strategies with uncorrelated error patterns + a PCA-based diversity validation framework.

## Context

- **Competition:** NM i AI 2026, Astar Island. Predict 6-class terrain probability distributions on 40x40 grids. Score: `100 * exp(-3 * weighted_KL)`.
- **Current state:** 4 strategies (v3, v3+, v5, v7) all scoring ~79.5 in backtest. All share feature-lookup foundations — their errors are correlated.
- **Data:** 14 rounds of ground truth (5 seeds each), 4,527 replay simulations across 13 rounds (51 frames each, year 0-50), growing dataset. Replays are free but only available for completed rounds, not the active round.
- **Compute:** Unlimited GCP CPUs and GPUs available for parallel training and backtesting.
- **Ensemble framework** (separate session) needs: (a) continuous regime alpha for blend weight selection, (b) more uncorrelated strategies as portfolio assets.

## Constraints

- All new code follows modular architecture (strategies inherit from `Strategy`, components are reusable)
- Tests in `tests/`
- Do not modify existing strategies — they are baselines
- The covariance ensemble framework consumes whatever this work produces

---

## Worktree 1: Continuous Regime Estimation

### Architecture

Three-layer estimator with a clean interface:

```
ContinuousRegimeEstimator
├── MapPriorModel          — round-level: map features -> survival estimate
├── CellTransitionModel    — cell-level: XGBoost on replay transitions
└── BayesianRefiner        — live update: prior + observations -> posterior
```

**New files:**
- `components/regime_estimator.py` — `ContinuousRegimeEstimator` orchestrator + `MapPriorModel` + `BayesianRefiner`
- `components/cell_transition_model.py` — `CellTransitionModel` (XGBoost + SHAP)

### ContinuousRegimeEstimator Interface

```python
@dataclass
class RegimeEstimate:
    survival_rate: float           # Expected survival ratio (continuous)
    confidence: float              # 0-1, based on LOO calibration
    feature_contributions: dict[str, float]  # Per-feature contribution to estimate
    method: str                    # "map_prior", "observation_refined", etc.

class ContinuousRegimeEstimator:
    def estimate_from_map(initial_grid: np.ndarray) -> RegimeEstimate
        # All seeds share the same initial grid; pass any one seed's grid
    def refine_from_observations(estimate: RegimeEstimate,
                                  observations: list,
                                  initial_grid: np.ndarray) -> RegimeEstimate
    def cell_transition_probs(initial_grid: np.ndarray,
                               regime_estimate: float) -> np.ndarray  # (40, 40, 6)
```

### Layer 1: MapPriorModel

**Purpose:** Predict survival rate from the initial map alone, before any API queries.

**Training data:** 13+ rounds with known survival rates from ground truth cache.

**Features per round:**
- Settlement count, port count, coastal settlement count
- Forest density, mountain count (extracted from `terrain_distribution[5]` — not in `MapAnalysis`, computed directly)
- Settlement clustering metrics (from `analyze_map()`)
- Quadrant balance (settlement distribution across 4 quadrants)
- Port-to-settlement ratio

**Key correlations from data analysis:**
| Feature | Correlation with survival |
|---------|--------------------------|
| ports | r = -0.74 (strongest) |
| settlements | r = -0.39 |
| coastal | r = -0.36 |
| forests | r = +0.32 |
| mountains | r = +0.17 |

**Model:** Ridge regression with leave-one-round-out cross-validation. Regularized linear is more stable than trees at N=13. Auto-upgrade path: when N > 30, switch to gradient boosted tree with SHAP values replacing ridge coefficients for `feature_contributions`.

**Confidence:** LOO residual standard deviation -> confidence interval. Rounds with feature combinations far from training distribution (Mahalanobis distance) get lower confidence.

### Layer 2: CellTransitionModel

**Purpose:** Cell-level terrain transition predictions from replay data. Serves double duty as a predictor and research tool (SHAP insights feed Worktree 2).

**Training data:** ~7.3 million cell observations (13 rounds x ~350 replays x 1600 cells). Only dynamic cells (not ocean/mountain).

**Features per cell:**
- Terrain class (one-hot: settlement, port, ruin, forest, plains)
- Local neighborhood: adj_settlement, adj_forest, adj_plains, adj_mountain counts (8-directional)
- Coastal flag (adjacent to ocean)
- Distance to nearest port (BFS, capped at 10)
- Distance to nearest settlement (BFS, capped at 6)
- Settlement cluster size (binned: isolated, small, medium, large)
- Round-level context: port count, settlement count, coastal count (injected per cell so the model learns regime interactions)

**Target:** 6-class terrain outcome at year 50 (from replay frame 50).

**Model:** XGBoost `multi:softprob`, GPU-accelerated (`tree_method='gpu_hist'`). Round-based group splitting for LOO — prevents leakage at the round level.

**SHAP analysis:**
- TreeSHAP on trained model
- Export: feature importance rankings, interaction effects, per-class drivers
- Output consumed by Worktree 2 for strategy design validation

```python
class CellTransitionModel:
    def fit(replay_dir: str, exclude_rounds: list[str] = None)
    def predict(initial_grid: np.ndarray, round_features: dict) -> np.ndarray  # (40, 40, 6)
    def shap_analysis() -> dict  # importances, interactions, per-class drivers
```

### Layer 3: BayesianRefiner

**Purpose:** Update the map-prior estimate with live API observations during a round.

**Flow:**
1. `MapPriorModel.estimate_from_map()` -> e.g., survival_rate=0.35, confidence=0.7
2. Convert to Beta prior: alpha, beta parameterized so mean = survival_rate, concentration scaled by confidence
3. 5-10 viewport queries using existing `select_regime_detection_viewports()`
4. Each observation updates the Beta posterior (existing `BetaRegimeEstimator` math)
5. Output: refined `RegimeEstimate` with `method="observation_refined"`

**Key change:** Instead of hardcoded `mu_surv=0.40` / `mu_coll=0.04` and binary classification, the prior is continuous and data-driven. No binary regime — just a continuous survival rate that the ensemble framework consumes.

**Implementation:** `BayesianRefiner` wraps a `BetaRegimeEstimator` instance, initializing it from the MapPriorModel's output via `init_from_prior(survival_rate, confidence)` rather than the hardcoded `mu_surv`/`mu_coll` defaults. Lives in `components/regime_estimator.py` alongside the orchestrator.

```python
class BayesianRefiner:
    def __init__(self, prior: RegimeEstimate)
        # Creates internal BetaRegimeEstimator with prior-derived alpha/beta
    def update(observations: list, initial_grid: np.ndarray) -> RegimeEstimate
    def blend_weight() -> float  # Delegates to internal BetaRegimeEstimator.blend_weight()
```

---

## Worktree 2: Strategy Diversification

### Architecture

Three new strategies with fundamentally different prediction signals, plus a diversity validation framework.

```
New Strategies
├── MarkovStandaloneStrategy    — replay transition matrices only
├── V2FeatureStrategy           — v2 feature space (distance, clusters)
└── SpatialSmoothStrategy       — regime-adaptive Gaussian smoothing

Diversity Validation
└── StrategyDiversityAnalyzer   — PCA + correlation on per-cell errors
```

**New files:**
- `strategies/markov_standalone.py`
- `strategies/v2_feature.py`
- `strategies/spatial_smooth.py`
- `evaluation/diversity.py`

All register in `strategies/registry.py`. No existing strategies are modified.

### Strategy 1: MarkovStandaloneStrategy

**Signal:** Pure replay transition matrices from `MarkovPredictor`. Zero feature lookup.

**Why uncorrelated:** Existing strategies predict from terrain + neighbor counts (spatial features). Markov uses observed state-to-state transitions across 50 time steps (temporal signal). Different data source -> different error patterns.

**Implementation:**
```python
class MarkovStandaloneStrategy(Strategy):
    name = "markov_standalone"

    def predict(round_id, initial_states, query_fn, budget):
        # 1. Fit MarkovPredictor on training replays (filter replay_dir to
        #    only include rounds in self.train_round_ids — MarkovPredictor.fit()
        #    needs an include_rounds or exclude_rounds parameter added)
        # 2. 5-10 queries for regime detection
        # 3. predict_regime_blend() with detected regime + confidence
        # 4. Post-process: enforce_floor + normalize
```

- **Query budget:** (5, 10)
- **Expected backtest:** ~70-75. Value is in uncorrelated errors, not raw score.
- **Implementation note:** `MarkovPredictor.fit()` currently has no round-filtering parameter. Add `include_rounds: list[str] | None = None` to filter the replay directory listing. Required for LOO backtesting.

### Strategy 2: V2FeatureStrategy

**Signal:** Enhanced v2 feature space — settlement distance, cluster size, adjacent plains. Different feature encoding from v1.

**Why uncorrelated:** V1 features encode `(terrain, adj_settlement_bin, adj_forest_bin, coastal)`. V2 adds distance-based and cluster-based features capturing spatial structure. Two cells with identical v1 features can have very different v2 features (isolated settlement vs one in a large cluster).

**Implementation:**
```python
class V2FeatureStrategy(Strategy):
    name = "v2_feature"

    def predict(round_id, initial_states, query_fn, budget):
        # 1. Build v2 feature lookup tables from training data
        #    (terrain, adj_settlement, adj_forest, coastal,
        #     dist_settlement, cluster_size, adj_plains)
        # 2. 5-10 queries for regime detection
        # 3. Regime-specific v2 lookup (survival vs collapse tables)
        # 4. enforce_floor + normalize
```

- **Query budget:** (5, 10)
- **Expected backtest:** ~75-80. May beat v1 on rounds where spatial structure matters.

### Strategy 3: SpatialSmoothStrategy

**Signal:** Gaussian smoothing of base predictions. Introduces inter-cell spatial correlation.

**Why uncorrelated:** All existing strategies predict each cell independently. Smoothing assumes nearby cells have similar outcomes. Reduces per-cell noise (high variance) but doesn't help with systematic bias. Different failure mode -> different error pattern.

**Implementation:**
```python
class SpatialSmoothStrategy(Strategy):
    name = "spatial_smooth"

    def predict(round_id, initial_states, query_fn, budget):
        # 1. Generate base prediction via v1 feature lookup + regime detection
        # 2. Adaptive sigma based on regime estimate:
        #    - High survival: sigma=0.5 (more smoothing, cells interact more)
        #    - Low survival: sigma=0.2 (less smoothing, independent outcomes)
        # 3. Per-class Gaussian smoothing (existing spatial_smooth())
        # 4. Mask: only smooth dynamic cells, preserve ocean/mountain
        # 5. enforce_floor + normalize
```

- **Query budget:** (5, 10)
- **Expected backtest:** ~80-82. Strongest individually; portfolio value is in the spatial error pattern.
- **Integration with Worktree 1:** Regime estimate from `ContinuousRegimeEstimator` directly parameterizes sigma.

### Diversity Validation: StrategyDiversityAnalyzer

**Purpose:** Rigorously measure whether new strategies add value to the portfolio.

```python
# evaluation/diversity.py

class StrategyDiversityAnalyzer:
    def collect_predictions(strategy_classes: list, cache_path, replay_dir)
        # Backtest each strategy, save full (40, 40, 6) predictions
        # GPU-parallel: all strategies simultaneously

    def error_correlation_matrix() -> np.ndarray
        # Per-cell KL error, pairwise Pearson correlation
        # Returns (n_strategies, n_strategies) matrix

    def pca_analysis() -> dict
        # PCA on flattened per-cell error vectors
        # Returns: explained_variance_ratios, n_effective_dimensions

    def portfolio_value(weights: np.ndarray) -> dict
        # Ensemble score + worst-fold given blend weights

    def report() -> str
        # Correlation heatmap, PCA dimensions, per-strategy scores
        # Recommendations: keep vs drop
```

**Success criteria:**
- New strategies backtest > 70 individually
- Cross-strategy error correlation < 0.7 with existing strategies
- PCA: effective dimensions increase from ~2 (current) to 4-5
- Ensemble worst-fold improves > 2 points with new strategies added

**Abort/pivot criteria:**
- If a new strategy backtests below 65 or has error correlation > 0.85 with all existing strategies, drop it from the registry and do not include it in the ensemble.
- If no new strategy meets the portfolio value criterion, focus compute on improving Worktree 1's regime estimator and tuning existing strategy hyperparameters instead.

---

## Data Flow

```
Historical Data                    Live Round
─────────────                      ──────────
Ground truth cache (14 rounds) ─┐
Replays (4,500+ sims) ──────────┤
                                 ├─> MapPriorModel.fit()
                                 ├─> CellTransitionModel.fit()
                                 └─> All strategies train on LOO splits

                                    Initial map (5 seeds)
                                         │
                                         v
                                    MapPriorModel.estimate_from_map()
                                         │
                                         v
                                    RegimeEstimate (survival=0.35, conf=0.7)
                                         │
                                    5-10 API queries
                                         │
                                         v
                                    BayesianRefiner.update()
                                         │
                                         v
                                    Refined RegimeEstimate (survival=0.28, conf=0.9)
                                         │
                                    ┌────┴────┐
                                    v         v
                              7 strategies   CellTransitionModel.predict()
                              predict()      (regime-conditioned, internal to
                                    │        regime estimator — NOT a separate
                                    │        ensemble input. Used for SHAP
                                    │        research and as optional component
                                    │        within strategies that want it.)
                                    v
                              Covariance Ensemble Framework
                              (separate session, consumes strategy predictions + regime alpha)
```

---

## Testing Strategy

**Unit tests:**
- `tests/test_regime_estimator.py` — MapPriorModel LOO accuracy, BayesianRefiner convergence, interface contracts
- `tests/test_cell_transition_model.py` — feature extraction, prediction shape, SHAP output format
- `tests/test_markov_standalone.py` — prediction shape, no feature lookup dependency
- `tests/test_v2_feature.py` — v2 feature extraction, prediction shape
- `tests/test_spatial_smooth.py` — sigma adaptation, ocean/mountain masking
- `tests/test_diversity.py` — correlation matrix symmetry, PCA dimensions

**Integration tests (slow, marked with `@pytest.mark.slow`):**
- Full backtest of each new strategy across all 14 rounds
- Diversity analysis across all 7 strategies
- End-to-end: map -> regime estimate -> refined estimate -> predictions

---

## Dependencies

**Python packages (likely already installed, verify):**
- `xgboost` (with GPU support for `CellTransitionModel`)
- `shap` (for TreeSHAP analysis)
- `scikit-learn` (Ridge regression, PCA, Mahalanobis distance)
- `scipy` (Gaussian smoothing — already used)
- `numpy`, `json` (already used)

**Internal dependencies:**
- Worktree 2's `SpatialSmoothStrategy` can optionally consume Worktree 1's `ContinuousRegimeEstimator` for adaptive sigma. If developed in parallel, it falls back to the existing `BetaRegimeEstimator` and swaps in the new one once Worktree 1 merges.
- Both worktrees are independently testable and mergeable.

# Covariance-Based Ensemble Strategy

**Date:** 2026-03-21
**Status:** proposed

## Problem

We have 4 prediction strategies (v3, v3+, v5, v7) scoring ~79.5 mean in backtest with a worst fold of 69.0 on collapse rounds. The strategies share similar foundations (feature lookups, regime detection) and likely have correlated errors. Blending them naively (equal weights or likelihood-based) doesn't exploit the covariance structure of their errors.

Meanwhile, we waste the 160-minute round window — submitting in 60 seconds using a single strategy instead of using the time to optimize.

## Solution

A `CovarianceEnsemble` strategy that blends N registered strategies using portfolio-optimized weights. Inspired by minimum-variance portfolio theory, but adapted for KL divergence optimization.

### Core equation

```
pred_blend(y, x, c) = Σ_i  w_i(α, ctx) · pred_i(y, x, c)

where:
  i     = strategy index
  c     = terrain class (0-5)
  α     = continuous regime estimate ∈ [0, 1]  (0 = collapse, 1 = high survival)
  ctx   = cell context group (settlement / forest / other dynamic)
  w_i   = portfolio-optimized weight for strategy i
```

### Key design decisions

1. **KL-aware optimization** — minimize actual KL divergence of the blend, not squared error. KL penalizes errors on small probabilities exponentially harder, matching the competition metric.

2. **Worst-fold objective** — minimize `max(weighted_KL across folds)` rather than mean. Our ranking is killed by tail events (7.4 on collapse), not average performance.

3. **Continuous regime conditioning** — weights interpolate smoothly between collapse-optimal and survival-optimal profiles based on estimated survival rate α. No binary cutoff.

4. **Ledoit-Wolf shrinkage** — covariance matrix is shrunk toward equal-weight target to handle N=14 rounds. Prevents overfitting while preserving real signal.

5. **Per-context-group weights** — settlement cells, forest cells, and other dynamic cells may benefit from different blend weights. Validated empirically (if context-specific weights don't beat global weights by >1pt worst-fold, drop the grouping).

6. **Strategy-agnostic** — works with any number of strategies. Adding a new strategy means the covariance matrix grows from N×N to (N+1)×(N+1). No code changes needed.

7. **Single submission with full optimization** — 145 minutes of evidence accumulation, single submission at T+145min.

## Architecture

### New files

```
components/
  covariance_optimizer.py     # Offline weight optimization pipeline

strategies/
  covariance_ensemble.py      # CovarianceEnsemble(Strategy) — prediction-time blending

evaluation/
  collect_predictions.py      # Backtest strategies, save per-cell prediction tensors
```

### Data output

```
data/results/backtest/
  predictions/                # Per-strategy, per-fold, per-seed prediction tensors
    {strategy_name}/
      {round_id}_seed_{i}.npy
  weights/
    covariance_weights.json   # Optimized weight tables
```

### Dependency flow

```
collect_predictions.py   (run all strategies through backtest, save predictions)
         ↓
covariance_optimizer.py  (compute covariance, optimize weights, save tables)
         ↓
covariance_ensemble.py   (load weight tables, blend at prediction time)
```

## Component: `evaluation/collect_predictions.py`

Runs all registered strategies through leave-one-round-out backtest and saves the raw prediction tensors.

```python
def collect_all_predictions(
    strategy_classes: list[type[Strategy]],
    cache_path: str,
    replay_dir: str,
    output_dir: str,
    budget: int = 50,
    n_runs: int = 3,
) -> dict:
    """
    For each strategy, for each fold (held-out round), for each seed:
      - Run strategy.predict() with mock query function
      - Save prediction tensor (H, W, NUM_CLASSES) as .npy
      - Record ground truth for comparison

    Returns metadata dict mapping strategy_name -> round_id -> seed -> {
        "prediction_path": str,
        "ground_truth_path": str,
        "regime": str,
        "survival_rate": float,
    }
    """
```

Multiple stochastic runs (n_runs) per fold to capture prediction variance. Results are averaged before saving.

## Component: `components/covariance_optimizer.py`

### Step 1: Load prediction tensors

```python
def load_prediction_tensors(
    predictions_dir: str,
    cache_path: str,
) -> dict:
    """
    Load raw per-strategy, per-fold prediction tensors and ground truths.

    Returns:
      data[round_id] = {
          "ground_truths": list of (H, W, NUM_CLASSES) per seed,
          "initial_grids": list of (H, W) per seed,
          "predictions": {
              strategy_name: list of (H, W, NUM_CLASSES) per seed,
          },
          "regime": str,
          "survival_rate": float,
      }

    These raw tensors are needed because the optimization objective —
    KL(gt || Σ w_i · pred_i) — requires computing the blend at the
    per-cell probability level. KL of a blend is NOT a linear function
    of individual strategy KLs, so we cannot work with pre-aggregated
    scalar errors.
    """
```

### Step 2: Compute per-context-group strategy errors (for covariance)

```python
def compute_strategy_errors(
    data: dict,
    context_groups: bool = True,
) -> dict:
    """
    For each strategy, each fold, each context group:
      Compute mean weighted KL contribution.

      Used to build the covariance matrix for initial weight estimates
      (Ledoit-Wolf shrinkage). NOT used as the optimization objective
      directly — the optimizer works with raw tensors from Step 1.

    Returns:
      errors[context_group][round_id] = np.array of shape (N_strategies,)
    """
```

Context groups are determined by the initial grid:
- **settlement**: cells where `initial_grid[y,x] in (SETTLEMENT, PORT)`
- **forest**: cells where `initial_grid[y,x] == FOREST`
- **other**: remaining dynamic cells (PLAINS, EMPTY, RUIN)

### Step 3: Compute shrunk covariance

```python
def compute_shrunk_covariance(
    errors: np.ndarray,
    shrinkage_target: str = "equal_weight",
) -> np.ndarray:
    """
    Ledoit-Wolf shrinkage of the N×N strategy error covariance matrix.

    Args:
      errors: shape (n_rounds, n_strategies) — per-round mean errors
      shrinkage_target: "equal_weight" shrinks toward identity-scaled matrix

    Returns:
      Shrunk covariance matrix, shape (n_strategies, n_strategies)
    """
```

### Step 4: Optimize weights

```python
def optimize_weights(
    data: dict,
    covariances: dict,
    objective: str = "worst_fold_kl",
) -> dict:
    """
    Find optimal blend weights per context group.

    Uses raw prediction tensors from Step 1 (not aggregated errors)
    to compute the actual KL of the blended prediction:

      blend(y, x, c) = Σ w_i · pred_i(y, x, c)
      objective = max over folds: weighted_kl_score(gt, blend)

    KL of a blend is NOT a linear function of individual KLs,
    so we must compute the blend at the per-cell probability level.

    For each context group:
      1. Analytical initial weights from shrunk covariance (Step 3)
      2. Numerical optimization with scipy.optimize.minimize (SLSQP):
         - Evaluates KL(gt || blend) using raw per-cell tensors
         - Objective: minimize worst-fold weighted KL
      3. Constraints: w_i >= 0, Σ w_i = 1
      4. Compute weights for two regime extremes:
         - collapse_weights: optimized on collapse/harsh-survival folds
         - survival_weights: optimized on survival folds

    Returns:
      weights[context_group] = {
          "collapse_weights": [...],
          "survival_weights": [...],
      }
    """
```

The optimizer uses `scipy.optimize.minimize` with the SLSQP method (supports equality and inequality constraints). The initial point comes from the analytical minimum-variance solution using the shrunk covariance.

### Step 5: Save weight tables

```python
def save_weights(weights: dict, path: str):
    """Save optimized weights as JSON for prediction-time loading."""

def load_weights(path: str) -> dict:
    """Load pre-computed weight tables."""
```

### Future enhancement: Replay-enhanced covariance estimation

Not in scope for initial implementation. When replay data is available, this enhancement computes richer error statistics:

```python
def compute_errors_from_replays(
    predictions_dir: str,
    replay_dir: str,
    n_replay_samples: int = 50,
) -> dict:
    """
    Instead of comparing predictions to a single ground truth,
    compare to multiple replay-derived distributions.

    For each round with replays:
      1. Split replays into K subsets
      2. Build ground truth distribution from each subset
      3. Compute strategy errors against each subset
      4. More error samples → better covariance estimates

    This transforms N=14 covariance data points into N=14*K,
    reducing dependence on shrinkage.
    """
```

## Component: `strategies/covariance_ensemble.py`

```python
class CovarianceEnsemble(Strategy):
    name = "covariance_ensemble"
    description = "Portfolio-optimized blend of all strategies"

    def __init__(self, cache_path, replay_dir, train_round_ids=None,
                 weights_path="data/results/backtest/weights/covariance_weights.json",
                 sub_strategies=None):
        super().__init__(cache_path, replay_dir, train_round_ids)
        self.weights = load_weights(weights_path)
        self.sub_strategies = sub_strategies or self._init_default_strategies()

    def _init_default_strategies(self):
        """Initialize all registered strategies except self."""
        from strategies.registry import list_strategies
        return [s for s in list_strategies(
            cache_path=self.cache_path,
            replay_dir=self.replay_dir,
            train_round_ids=self.train_round_ids,
        ) if s.name != self.name]

    def recommended_for(self, map_analysis):
        return 0.95  # highest confidence — this IS the meta-strategy

    def query_budget(self):
        return (10, 50)

    def predict(self, round_id, initial_states, query_fn, budget=50):
        """
        1. Run shared viewport queries (regime detection + targeted)
        2. Run all sub-strategies with shared observations
        3. Estimate regime α
        4. Blend predictions with regime-conditioned weights
        """

    def reoptimize_weights(self, similar_round_ids):
        """Re-run weight optimization on a subset of similar rounds.
        Used during round-time optimization."""

    def refine_with_observations(self, prediction, observations, initial_grid):
        """Bayesian update of blended prediction with query evidence."""

    def confidence_check(self, prediction, similar_round_ids):
        """Backtest current prediction against similar rounds.
        Returns estimated score range."""
```

### Shared query pool via caching proxy

Sub-strategies expect a `query_fn` callable. The ensemble wraps the real `query_fn` in a **caching proxy** that deduplicates queries and shares results:

```python
class CachingQueryProxy:
    """Wraps the real query_fn. Caches all responses. Multiple strategies
    calling query_fn for the same (round_id, seed, vx, vy, vw, vh) get
    the cached result without consuming budget.

    The ensemble runs in two phases:
    1. Pre-query phase: ensemble selects viewports based on inter-strategy
       disagreement, runs them through the real query_fn, populates cache.
    2. Strategy phase: each sub-strategy receives this proxy as its query_fn.
       Strategies call it freely — cached viewports return instantly,
       new viewports go to the real API (if budget remains).
    """

    def __init__(self, real_query_fn, budget):
        self.real_fn = real_query_fn
        self.cache = {}
        self.budget = budget
        self.used = 0

    def __call__(self, round_id, seed_index, vx, vy, vw, vh):
        key = (round_id, seed_index, vx, vy, vw, vh)
        if key in self.cache:
            return self.cache[key]
        if self.used >= self.budget:
            return None  # budget exhausted
        result = self.real_fn(round_id, seed_index, vx, vy, vw, vh)
        self.cache[key] = result
        self.used += 1
        return result
```

**Budget allocation:** The ensemble owns the full 50-query budget. In the pre-query phase, it spends queries on high-disagreement viewports. Sub-strategies then receive the caching proxy — they can query freely, but most viewports are already cached. If a sub-strategy requests a novel viewport and budget remains, it goes through. If budget is exhausted, the proxy returns None and the strategy falls back to its prior.

**Viewport planning** selects queries that maximize information for the ensemble:

```python
def plan_shared_viewports(self, initial_grid, sub_predictions, n_queries):
    """
    Select viewports that target maximum inter-strategy disagreement.

    For each candidate viewport position:
      Compute mean pairwise KL between strategy predictions in that region.
    Pick the viewport with highest mean disagreement.
    """
```

This is more valuable than entropy-based planning because it targets cells where strategies disagree — exactly where blending quality depends on getting evidence.

## Round-Time Optimization Pipeline

Single submission. 145 minutes of optimization, submit at T+145.

**Scope note:** The core deliverable is the offline weight optimization + CovarianceEnsemble.predict(). The round-time pipeline below describes how the ensemble is used in practice. Steps marked (future) depend on infrastructure not yet built.

```
T+0 min     Map available
            ├─ analyze_map() → map features, similar historical rounds
            ├─ Estimate α_prior from map features
            └─ Dispatch GCP jobs:
                ├─ Backtest all strategies against K similar rounds
                ├─ Farm replays from similar past rounds
                └─ (future) JAX sims with estimated parameters

T+2 min     Regime detection
            ├─ Run 10 shared viewport queries → observe settlements
            ├─ Refine α from observations
            └─ Select regime-interpolated weights

T+5 min     Run all sub-strategies
            ├─ Each strategy interprets shared observations differently
            └─ Produces N prediction tensors

T+10 min    Map-specific weight optimization (GCP CPU VM)
            ├─ Re-run covariance optimizer on K similar rounds only
            ├─ Compare map-specific vs global weights
            └─ Pick whichever has better worst-fold on similar rounds

T+20 min    Strategy tournament
            ├─ Run each strategy M times (different RNG seeds)
            ├─ Measure per-strategy variance on this map type
            └─ Downweight volatile strategies

T+40 min    Targeted observation queries
            ├─ Identify highest inter-strategy disagreement cells
            ├─ Spend remaining queries on those cells
            └─ Bayesian-update the blend

T+60 min    Incorporate GCP results
            ├─ Pull enriched replay transition tables
            ├─ Re-run strategies with improved priors
            └─ Re-blend with updated predictions

T+120 min   Convergence check
            ├─ Backtest final blend against similar rounds
            └─ Estimate expected score range

T+145 min   SUBMIT final optimized prediction
```

## Testing and Validation

### Backtest

Leave-one-round-out, identical to other strategies. The ensemble is registered as a Strategy and uses the existing backtest framework.

### Success criteria

| Metric | Current best | Target |
|--------|-------------|--------|
| Overall mean | 79.5 | ≥ 80.0 |
| Worst fold | 69.0 | ≥ 72.0 |
| Max regression on any round | — | ≤ 2.0 pts |

The worst-fold improvement is the primary target. Going from 69→72+ on collapse rounds while maintaining survival performance would significantly improve our competition ranking.

### Ablation tests

Run each variant and compare worst-fold KL:

1. **Equal weights** vs optimized weights — does optimization help?
2. **Global weights** vs regime-conditioned weights — does regime conditioning help?
3. **Global weights** vs per-context-group weights — does grouping help?
4. **Mean-KL objective** vs worst-fold-KL objective — does worst-fold targeting help?
5. **Raw covariance** vs shrunk covariance — does shrinkage help?

Each ablation isolates one design decision. If any decision doesn't improve worst-fold by ≥1pt, drop it (YAGNI).

### Replay-enhanced validation

With 4,527 replays across 13 rounds:

1. **Score ceiling estimation** — compare ensemble predictions to replay-derived distributions (87-89 score ceiling). Measures how close we are to theoretical maximum.

2. **Bootstrap confidence intervals** — split replays into subsets, evaluate against each, compute error bars on scores. With 80+ replays per seed, confidence intervals are tight.

3. **Enriched covariance estimation** — use replay subsets as multiple ground truth samples to compute more reliable error covariance matrices. Reduces dependence on Ledoit-Wolf shrinkage.

## Future extensions

These are out of scope for this spec but the framework supports them:

1. **Better regime estimation** — replace binary detection with a continuous estimator using map features, historical regression, and Bayesian refinement. Improves α quality → better weight selection. (See `docs/prompts/parallel-session-regime-estimation-and-strategies.md`)

2. **More strategies** — new strategies with uncorrelated errors (Markov-only, replay-only, spatial smoothing, v2 features) slot into the N×N covariance framework. More diversification → lower portfolio variance.

3. **JAX simulation integration** — once the JAX simulator is calibrated (forest mechanics fixed, parameters estimated), sim-derived predictions become another strategy in the portfolio.

4. **Online weight adaptation** — instead of pre-computed weights, adapt weights in real-time during the 160-minute window using observation evidence. The round-time pipeline already includes re-optimization against similar rounds.

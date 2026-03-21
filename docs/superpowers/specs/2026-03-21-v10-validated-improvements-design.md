# V10 Validated Improvements — Design Spec

**Date:** 2026-03-21
**Status:** proposed
**Predecessor:** V9 Continuous Regime Pipeline (`strategies/v9_continuous.py`)
**Evidence base:** 23 resolved design branches (grill session) + 3 parallel research workstreams

## Context

V9 scores ~79.5 in LOO cross-validation (64.03 prior-only baseline). Three parallel research workstreams validated specific improvements:
- Class-aware floors: +3.57 pts (all 14 rounds positive)
- Augmented cross-seed pooling: +0.96 pts (13/14 rounds positive)
- 2D regime kernel: 3 independent hidden parameter dimensions discovered (PC1=48.9%, PC2=18.3%, PC3=15.1%)

Additionally, several hypotheses were empirically disproven:
- Enriched features (8 vs 4): +0.03 (negligible)
- Replay-augmented lookup: -0.13 (hurts)
- Spatial smoothing: -0.06 (doesn't help)
- Unified query loop: -3.70 vs two-phase (worse)
- Owner/faction features: dead end (no spatial clustering)

## Decision

Build V10 as a clean strategy incorporating all validated improvements. V10 is a clean rewrite (not a patch on V9) with the same pipeline structure but better calibrated components.

## Architecture

```
V10Strategy.predict(round_id, initial_states, query_fn, budget)
│
├── Phase 1: Parameter-Based Regime Estimation
│   ├── MapPriorModel (existing Ridge regression → RegimeEstimate with survival_rate + confidence)
│   ├── ParameterExtractor (replay settlement trajectories → wealth_port)
│   └── Output: survival_rate (float), wealth_port (float), confidence (float from MapPriorModel)
│
├── Phase 2: Regime Detection Queries (6-8 queries on seed 0)
│   ├── Settlement-targeting viewport selection (validated best approach)
│   ├── BayesianRefiner updates survival_rate
│   └── Obs accumulated into seed_obs_counts[0] + seed_observed[0] for Phase 4
│
├── Phase 3: 2D-Kernel-Weighted Feature Lookup + Markov Blend
│   ├── Anisotropic Gaussian kernel in (survival_rate, wealth_port) space
│   ├── Per-seed weighted feature lookup priors
│   └── Confidence-dependent Markov blend weight
│
├── Phase 4: Observation Queries + Augmented Cross-Seed Pooling
│   ├── Settlement-targeting viewports (two-phase validated winner)
│   ├── Feature-key-level observation pooling across seeds (50% weight)
│   └── Adaptive Dirichlet update with pooled observations
│
├── Phase 4.5: Optional Within-Round Hyperparameter Tuning
│   └── Leave-one-query-out CV on bandwidth + Markov weight (toggled off by default)
│
└── Phase 5: Class-Aware Floor + Normalize
    ├── Per-class floors: [0.01, 0.005, 0.005, 0.005, 0.005, 0.0]
    ├── Context-aware: no ports on non-coastal, no mountains on non-mountain cells
    └── Normalize
```

## Component Specifications

### 1. ParameterExtractor

**File:** `components/parameter_extractor.py`

Extracts per-round hidden simulator parameters from replay settlement trajectories. Imports `extract_settlement_trajectories()` from `fetch_replays.py` (project root — use `sys.path.insert` or move the function into `components/` package).

```python
class ParameterExtractor:
    def __init__(self, replay_dir="data/replays")
    def fit(self, exclude_rounds=None) -> None
    def get_regime_vector(self, round_id) -> tuple[float, float]
    def get_all_vectors(self) -> dict[str, tuple[float, float]]
    def default_wealth_port(self) -> float  # mean across all rounds, for fallback
```

**Parameters extracted per round:**
- `survival_rate`: fraction of initial settlements where `alive[-1] == True` out of total initial settlements, averaged across all replays and seeds for that round.
- `wealth_port`: mean per-year wealth change at port settlements, computed as:
  1. For each replay, for each settlement where `has_port[0] == True` (initially a port):
     - Compute `(wealth[50] - wealth[0]) / 50` (total wealth change / years)
  2. Average across all port settlements within a replay → per-replay wealth_port
  3. Average across all replays within a seed → per-seed wealth_port
  4. Average across all 5 seeds → per-round wealth_port
  5. If a round has zero initial port settlements, use `default_wealth_port()` (mean across all other rounds)

**Fallback for active rounds (no replays):** Use map-prior survival_rate estimate from `MapPriorModel` + `default_wealth_port()` (mean across historical rounds). The 2D kernel effectively becomes 1D because all rounds are equidistant in the wealth_port dimension from the default value.

Note: this is distinct from `regime_dims=1` (a strategy-level toggle that disables the 2D kernel entirely by setting wealth_port bandwidth to infinity). The fallback uses the 2D kernel but with an uninformative wealth_port estimate.

**Data requirements:** Minimum 10 replays per seed. Rounds with fewer replays are included but with a warning logged. Local data has 40-90+ replays/seed across 14 rounds. GCS has 80-200 replays/seed across 16 rounds.

### 2. 2D Anisotropic Gaussian Kernel

**Replaces:** V9's 1D kernel `exp(-((est_surv - train_surv) / bandwidth)²)`

```python
def compute_2d_regime_weights(
    est_vector: tuple[float, float],
    train_vectors: dict[str, tuple[float, float]],
    bandwidths: tuple[float, float] = (0.10, 0.05),
) -> dict[str, float]:
    """Per-round weights from Gaussian kernel in 2D regime space."""
```

**Bandwidths:** Two parameters optimized via LOO backtest. `wealth_port` has smaller range (std=0.047 vs survival std=0.167) so default bandwidth is tighter.

**Toggling:** `regime_dims=1` sets wealth_port bandwidth to infinity, reducing to V9's 1D kernel.

**Nonlinearity check (from grilling session mitigation):** After initial backtest, inspect whether the 2D kernel weights make sense (e.g., a round with similar survival but very different wealth_port should get lower weight). If the kernel produces counterintuitive weights, fall back to the two most interpretable raw dimensions instead of PCA.

### 3. Confidence-Dependent Markov Blend

**Replaces:** V9's fixed `markov_weight=0.25` and binary `collapse if est_surv < 0.15`

```python
markov_weight = markov_base + markov_uncertainty_bonus * (1 - confidence)
```

**Defaults:** `markov_base=0.15, markov_uncertainty_bonus=0.20`
- confidence=1.0 → weight=0.15 (strong regime estimate, trust lookup)
- confidence=0.3 → weight=0.29 (weak estimate, lean on Markov's regime-invariant dynamics)

**Markov regime weighting:** The current `MarkovPredictor.fit()` aggregates all transitions into a single set of matrices. To support continuous regime weighting, the predictor needs a new method:

```python
class MarkovPredictor:
    def fit_per_round(self, replay_dir, include_rounds=None):
        """Build per-round transition matrices instead of a single aggregate.

        Stores: self.round_transitions[round_id][context_key] = (6, 6) count matrix
        """

    def predict_weighted(self, initial_grid, round_weights: dict[str, float]):
        """Predict using weighted combination of per-round transitions.

        For each context key:
            weighted_matrix = sum(w_r * round_transitions[r][key]) / sum(w_r)
            P_50 = matrix_power(weighted_matrix, 50)
        """
```

This is a new method, not a change to the existing `fit()`/`predict()` interface. The existing binary regime interface remains available as fallback.

**Optimization:** `markov_base` and `markov_uncertainty_bonus` tuned via LOO (2 parameters on 16 rounds = 8:1 ratio).

### 4. Augmented Cross-Seed Pooling

**Added to:** Dirichlet update in Phase 4.

**Empirical constraints (from Workstream C):**
- Only augment directly observed cells
- Never apply pooled data to unobserved cells (naive pooling hurts -1.9 pts)
- Cross-seed weight: 0.5 (validated)

**Mechanism:**
1. After all observation queries, build cross-seed pool: `feature_key → aggregated obs_counts` across all seeds
2. For each directly observed cell in each seed:
   - Get its feature key
   - Add 50%-weighted cross-seed observations (from other seeds with same key) to its obs_counts
   - Apply adaptive Dirichlet update with augmented counts

**Data flow:** Requires `all_seed_obs_counts` and `all_seed_observed` arrays to be available during the update. V9 already tracks `seed_obs_counts[seed_idx]` — just need to pass the full list to the update function.

### 5. Class-Aware Floors

**Replaces:** `enforce_floor(pred, min_floor=0.005, max_floor=0.01)`

**Per-class floors (empirically derived):**
```python
CLASS_FLOORS = [0.01, 0.005, 0.005, 0.005, 0.005, 0.0]
# class 0: terrain base (ocean/plains/empty) — always possible
# class 1: settlement — always possible on dynamic cells
# class 2: port — possible on dynamic cells (further restricted below)
# class 3: ruin — always possible on dynamic cells
# class 4: forest — always possible on dynamic cells
# class 5: mountain — NEVER appears where not initially present
```

**Context-aware restrictions (based on initial grid, using 8-directional adjacency):**
- Mountain cells (class 5): floor=0 for all cells where `initial_grid[y,x] != MOUNTAIN`
- Port cells (class 2): floor=0 for cells with no OCEAN in their 8-directional neighbors on the initial grid
- Class 0 floor (0.01) applies practically only to plains/empty cells — ocean and mountain cells are static and their predictions are always [1,0,0,0,0,0] or [0,0,0,0,0,1] respectively, so the floor doesn't matter for them

**Impact:** +3.57 pts validated. Most gain (+3.20) comes from lowering the uniform floor; class-awareness adds +0.37 on top.

### 6. Within-Round Hyperparameter Tuning (Optional)

**Toggled by:** `tune_hyperparams=True` (default False)

After Phase 4 observations are complete, run leave-one-query-out cross-validation:
- For each query q, predict q's viewport using only the other queries
- Score prediction against q's observed grid
- Grid search over bandwidth and markov_base
- Use best parameters for final prediction

**Compute time:** ~5 minutes with pre-computed lookup tables.

**Parameter grid (only most impactful parameters):**
- bandwidth[0] (survival): [0.07, 0.10, 0.15]
- markov_base: [0.10, 0.15, 0.20]
- 9 combinations × 50 held-out queries = 450 evaluations

bandwidth[1] (wealth_port) and markov_uncertainty_bonus are NOT tuned within-round — they are less impactful and their LOO-optimal values are more stable across rounds.

**Status:** Conceptually validated but not empirically tested. Keep off by default.

## Method Signature

```python
def predict(
    self,
    round_id: str,
    initial_states: list[dict],  # [{"grid": list[list[int]]}, ...] per seed
    query_fn,                     # callable(round_id, seed_index, vx, vy, vw, vh) -> {"grid": ...}
    budget: int,                  # total query budget across all seeds
) -> PredictionResult:
    """Run V10 pipeline. Returns PredictionResult with:
    - predictions: list of (40, 40, 6) arrays per seed
    - regime_detected: str (e.g. "2d_continuous_0.35_-0.27")
    - survival_rate_observed: float
    - queries_used: int
    - metadata: dict with confidence, wealth_port, markov_weight, bandwidths
    """
```

### Phase 2 Detection Observation Reuse

Phase 2 queries seed 0 for regime detection. These observations are accumulated into `seed_obs_counts[0]` and `seed_observed[0]` using the same `_accumulate_observations()` method as Phase 4 queries. This means:
- Seed 0 gets ~6-8 extra observations "for free" compared to V9 (which discards detection obs)
- These observations participate in cross-seed pooling during Phase 4 (they contribute to the feature-key pool for all seeds)
- In the Dirichlet update for seed 0, these cells are treated as directly observed (augmented with cross-seed data from other seeds)

## Constructor Parameters

```python
class V10Strategy(Strategy):
    def __init__(
        self,
        bandwidth=(0.10, 0.05),        # 2D kernel bandwidths (survival, wealth_port)
        markov_base=0.15,               # base Markov blend weight
        markov_uncertainty_bonus=0.20,   # added when confidence is low
        regime_dims=2,                   # 1 = V9 fallback, 2 = 2D kernel
        cross_seed_weight=0.5,           # weight for cross-seed augmentation
        tune_hyperparams=False,          # within-round CV
        **kwargs,
    ):
```

**Backwards compatibility:** With `regime_dims=1, markov_base=0.25, markov_uncertainty_bonus=0.0, cross_seed_weight=0.0`, V10 reduces to V9 + class-aware floors.

## File Structure

### New files
- `strategies/v10_validated.py` — V10Strategy
- `components/parameter_extractor.py` — ParameterExtractor
- `components/class_aware_floor.py` — enforce_class_aware_floor()
- `tests/test_strategy_v10.py` — V10 integration tests
- `tests/test_parameter_extractor.py` — parameter extraction tests
- `tests/test_class_aware_floor.py` — floor tests

### Modified files
- `strategies/registry.py` — register V10Strategy

### Unchanged files
- `strategies/v9_continuous.py` — preserved as baseline
- `components/feature_lookup.py` — V10 uses same 4-feature key (enrichment was +0.03)
- `components/regime_estimator.py` — V10 reuses MapPriorModel and BayesianRefiner

## Expected Impact

| Component | Validated Impact | Source |
|---|---|---|
| Class-aware floors | +3.57 pts | Workstream B, 14/14 rounds |
| Augmented cross-seed pooling | +0.96 pts | Workstream C, 13/14 rounds |
| 2D regime kernel | TBD (est +2-5 pts) | Workstream A (dimensions validated, kernel untested) |
| Confidence-dependent Markov | TBD | Grilling session (well-reasoned, needs backtest) |
| Feed regime obs into Dirichlet | Free | Currently wasted in V9 |
| Within-round CV | TBD | Optional, off by default |

**Conservative validated baseline:** +4.53 pts (floors + pooling)
**Optimistic with 2D kernel + Markov:** +7-10 pts

## Risks

1. **2D kernel overfitting:** 16 rounds × 2 bandwidth parameters. Mitigated by `regime_dims=1` fallback.
2. **wealth_port measurement noise:** 10 replays/seed locally. Mitigated by GCP extraction with full dataset.
3. **Markov weight tuning:** 2 parameters on 16 points. Conservative 8:1 ratio is acceptable.
4. **Cross-seed pooling on unusual maps:** If seeds have very different settlement layouts, pooling could blur signal. Mitigated by 50% weight (not 100%) and only augmenting observed cells.

## Empirically Disproven Approaches (DO NOT IMPLEMENT)

These were tested and shown to hurt or provide negligible benefit:
- Enriched feature keys (8 vs 4): +0.03 pts — not worth the complexity
- Replay-augmented feature lookup: -0.13 pts — hurts
- Spatial smoothing: -0.06 pts — doesn't help on prior-only predictions
- Unified query loop: -3.70 pts vs two-phase — settlement targeting is better
- Owner/faction features: no spatial clustering in data
- Birth-death simulator integration: 51.5 standalone score, not competitive

## Consequences

**What becomes easier:**
- Better prediction on rounds where survival rate alone doesn't distinguish parameter settings
- More effective use of observation queries via cross-seed pooling
- Eliminated wasted probability mass on impossible terrain transitions
- Clean A/B comparison against V9 via parameter flags

**What becomes harder:**
- ParameterExtractor adds a dependency on replay data availability
- Two bandwidth parameters need tuning (but LOO is tractable)
- MarkovPredictor needs new `fit_per_round` / `predict_weighted` methods for continuous regime weighting

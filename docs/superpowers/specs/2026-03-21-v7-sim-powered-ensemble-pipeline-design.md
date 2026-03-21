# v7 Sim-Powered Multi-Scenario Adaptive Ensemble Pipeline — Design Spec

**Date:** 2026-03-21
**Status:** proposed
**Supersedes:** v5 pipeline (pipeline.py), builds on v3 philosophy (solve_v2.py on main)

## Problem Statement

We have two predictors with complementary strengths:

- **v3 (main branch):** Regime-specific feature lookup + global regime adjustment. Scores ~79.5 avg cross-validated. Better on most regimes because prior quality > observation quantity. Uses only 5 of 50 queries.
- **v5 (test branch):** Dual Bayesian predictor + Beta-Binomial continuous blend + Markov transitions. Scores ~77.7 avg. Better when regime is uncertain, hedges against misclassification.

Both share the same weakness: **priors come from historical feature lookups** — averages across all past grids, not specific to the current grid. And both use a binary regime model (survival/collapse) when the true regime space is a continuum:

| Round | Survival Rate | Character | Gap |
|---|---|---|---|
| f1dac9a9 | 1.8% | Deep collapse | |
| c5cdf100 | 6.6% | Mild collapse | |
| | 7-23% | **Unobserved zone** | Danger zone for misclassification |
| 8e839974 | 23.6% | Harsh survival | |
| fd3c92ff | 33.3% | Moderate survival | |
| 76909e29, ae78, 36e5, 7145 | 41-43% | Standard survival | |

Additionally, we have ~150 minutes per round and unlimited GCP compute, but currently submit within the first few minutes — leaving enormous compute budget unused.

## Solution: Multi-Scenario Adaptive Ensemble (v7)

**Core philosophy:** v3 is right that prior quality beats observation quantity. v7 upgrades v3's approach with:

1. **Replay-derived per-round scenarios** instead of per-regime feature lookups (real competition server data, per-round granularity)
2. **JAX sim scenarios** to fill gaps in the observed regime space (6.6-23.6% zone)
3. **Observation-driven scenario scoring** to identify which scenario matches reality (ABC-style)
4. **Targeted stochastic correction** only on high-entropy cells that matter for scoring (not noisy per-cell updates everywhere)
5. **v3 fallback** — the system can only improve on v3, never do worse

### Why This Should Win

- **Replay scenarios use real server data** — bypasses JAX calibration error for known regimes
- **Per-round granularity** — 8 distinct anchor points vs 2 regime buckets
- **Gap-filling with JAX** — covers the dangerous 7-23% zone that has caused misclassification
- **v3-favored ensemble** — in clear-regime cases, the system converges to v3-style behavior (one dominant scenario, no noisy updates)
- **150-minute window exploited** — pre-round simulation creates grid-specific predictions impossible to compute in real time

## Architecture

```
OFFLINE (when new replays arrive)     PRE-ROUND (GPU, 2-10 min)
┌──────────────────────────┐    ┌──────────────────────────────┐
│  Replay Scenario Library │    │  JAX Gap-Fill Generator       │
│                          │    │                               │
│  For each of 8 rounds:   │    │  Interpolate params for       │
│    Per-context transition │    │  unobserved regime zones      │
│    tables from replays   │    │  (6.6-23.6% gap, etc.)       │
│    → 8 anchor scenarios  │    │  Run 1K sims per param set   │
│                          │    │  → 10-15 gap-fill scenarios  │
│  v3 feature lookups:     │    │                               │
│    survival/collapse/mix │    │  Apply all scenarios to       │
│    → 3 v3 scenarios      │    │  THIS round's initial grid   │
│                          │    │  → 25 predictions [40,40,6]  │
│  Markov transition pred  │    │  → per-scenario uncertainty  │
│    → 1 Markov scenario   │    │  → cross-scenario disagree.  │
└──────────────────────────┘    └──────────────────────────────┘
            │                                │
            └───────────┬────────────────────┘
                        ▼
        QUERY PHASE (all 5 seeds, ~5-15 min)
        ┌──────────────────────────────────────┐
        │  Phase 1: Calibration (2q × 5 seeds) │
        │    Viewports at max-disagreement      │
        │    Score scenarios → posterior w_k     │
        │    Shared regime posterior across seeds│
        │              ↓                        │
        │  Decision Gate                        │
        │    effective_scenarios < 3 → dominant  │
        │    effective_scenarios > 5 → ambiguous │
        │              ↓                        │
        │  Phase 2: Targeted Correction         │
        │    Query high-entropy cells only       │
        │    Hard-constrain observed cells       │
        │    ~48 remaining queries per seed      │
        └──────────────────────────────────────┘
                        │
                        ▼
                SUBMIT (per seed)
        ┌──────────────────────────────────────┐
        │  Posterior-weighted scenario ensemble  │
        │  + observed cell hard constraints      │
        │  + regime_adjust post-processing       │
        │  + floor enforcement + normalize       │
        └──────────────────────────────────────┘
```

## Component 1: Replay Scenario Library

### Purpose

Convert replay data from GCS (`gs://astar-island-data/replays/`) into per-round context-based transition tables. Each past round becomes an anchor scenario that can be applied to any new grid.

### Data Available

8 completed rounds × 5 seeds × ~88 replays/seed ≈ 3,500 replays (3.6 GB locally, also in GCS).

Each replay provides 51 frames (year 0-50) of the full 40×40 grid.

### Context Features

For each cell, extract a context tuple from the initial grid:

```python
CellContext = (
    terrain_class: int,           # initial terrain (0-5)
    n_settlement_neighbors: int,  # Moore neighborhood count
    n_forest_neighbors: int,
    is_coastal: bool,
)
```

This matches the existing 4-feature binning in `feature_predictor.py` for consistency and proven effectiveness. Richer context features (distance to nearest settlement, local density) are future improvements but NOT in v7 scope.

### Transition Table Extraction

For each past round R:

```
For each replay in round R:
    For each cell (x, y):
        context = extract_context(initial_grid, x, y)
        outcome_class = TERRAIN_TO_CLASS[final_frame[y][x]]
        counts[R][context][outcome_class] += 1

transition_table[R][context] = normalize(counts[R][context])
```

This produces 8 lookup tables, one per past round. Each maps `CellContext → float[6]` (probability distribution over 6 outcome classes).

### Scenario Generation for a New Grid

Given a new round's initial grid:

```python
def predict_from_round_scenario(initial_grid, transition_table) -> np.ndarray:
    """Apply one round's transition table to a new grid. Returns [40, 40, 6]."""
    pred = np.zeros((H, W, 6))
    for y in range(H):
        for x in range(W):
            context = extract_context(initial_grid, x, y)
            if context in transition_table:
                pred[y, x] = transition_table[context]
            else:
                pred[y, x] = terrain_baseline[context.terrain_class]  # fallback
    return normalize(pred)
```

### Scenario Metadata

Each anchor scenario stores:

```python
@dataclass
class Scenario:
    name: str                        # e.g., "round_fd3c92ff" or "v3_survival"
    source: str                      # "replay", "jax", "v3_lookup", "markov"
    prediction: np.ndarray           # shape (40, 40, 6)
    uncertainty: np.ndarray          # shape (40, 40) — per-cell entropy of prediction
    fingerprint: dict                # regime stats: survival_rate, expansion_rate, etc.
    prior_weight: float              # prior probability in ensemble (default 1.0)
```

### Additional Scenarios from Existing Predictors

Include v3's proven predictors as scenarios:

```python
# v3 feature lookups (from feature_predictor.py)
scenarios.append(Scenario(
    name="v3_survival",
    source="v3_lookup",
    prediction=predict_feature_lookup(grid, survival_lookup, survival_baseline),
    prior_weight=2.0,  # v3 gets 2x prior weight (proven performer)
))
scenarios.append(Scenario(
    name="v3_collapse",
    source="v3_lookup",
    prediction=predict_feature_lookup(grid, collapse_lookup, collapse_baseline),
    prior_weight=2.0,
))
scenarios.append(Scenario(
    name="v3_mixed",
    source="v3_lookup",
    prediction=predict_feature_lookup(grid, mixed_lookup, mixed_baseline),
    prior_weight=1.0,
))

# Markov transition matrix prediction (from markov_predictor.py)
scenarios.append(Scenario(
    name="markov",
    source="markov",
    prediction=markov_predictor.predict(grid),
    prior_weight=1.0,
))
```

### v3 Prior Weighting

v3 scenarios get `prior_weight=2.0` (2x base). This means in ambiguous scoring situations, the ensemble tilts toward v3's prediction — reflecting that v3 scores higher in the best cases. The scorer can still override this with strong observational evidence.

### File

`replay_scenarios.py` — offline build of transition tables + scenario generation for new grids.

**Interface:**
```python
def build_replay_scenario_library(replay_dir: str) -> dict[str, dict]:
    """Build per-round transition tables from replay data."""

def generate_all_scenarios(
    initial_grid: list[list[int]],
    replay_library: dict,
    include_v3: bool = True,
    include_markov: bool = True,
) -> list[Scenario]:
    """Generate all scenarios for a given initial grid."""
```

## Component 2: JAX Gap-Fill Scenario Generator

### Purpose

Generate predictions for regime zones not covered by the 8 observed rounds, particularly the 6.6-23.6% survival gap.

### Parameter Space

The JAX simulator (`local_sim_jax.py`) has ~34 parameters. We sweep the 3-5 parameters most correlated with regime character, identified from `calibrate_from_replays.py`:

```python
REGIME_PARAMS = {
    "raid_prob_base":           (0.01, 0.20),    # settlement destruction rate
    "global_stress_prob":       (0.0, 0.15),     # global stress events
    "winter_food_loss_base":    (0.3, 2.0),      # population pressure
    "expansion_prob":           (0.005, 0.15),   # settlement growth
    "collapse_threshold":       (0.0, 3.0),      # population collapse trigger
}
```

### Anchor-Guided Interpolation

Rather than blind grid search, use calibrated params from past rounds as anchors:

1. For each past round, load its best-fit JAX params (from `calibrate_from_replays.py`)
2. Identify the gap regions in parameter space
3. Generate interpolated param sets at intermediate points
4. Also extrapolate slightly beyond observed range

```python
def build_gap_fill_params(
    round_params: dict[str, dict],      # per-round calibrated params
    n_interpolation: int = 10,
    n_extrapolation: int = 5,
) -> list[dict]:
    """Generate param sets filling gaps between observed rounds."""
```

### Simulation Pipeline

For each gap-fill param set:

1. Run 1,000+ JAX sims on the current grid (`local_sim_jax.py` vmap)
2. Compute per-cell empirical distribution → `prediction[40, 40, 6]`
3. Compute per-cell variance across sims → `uncertainty[40, 40]`
4. Extract fingerprint (survival rate, expansion rate, etc.)

On an L4 GPU, 1,000 sims takes ~3s. 15 param sets × 1,000 sims = ~45s total.

### File

`jax_scenarios.py` — GPU-accelerated scenario generation for gap-filling.

**Interface:**
```python
def generate_jax_scenarios(
    initial_grid: list[list[int]],
    base_params: dict,
    gap_fill_params: list[dict],
    n_sims_per: int = 1000,
) -> list[Scenario]:
    """Run JAX sims under multiple param sets, return Scenario objects."""
```

## Component 3: Scenario Scorer

### Purpose

Compare observations from API queries against scenario predictions. Compute posterior weights for each scenario using Bayesian scoring.

### Scoring Math

For a single observed cell at position (x, y) with observed class c:

```
log_likelihood[k] += log(scenario_k.prediction[y, x, c] + epsilon)
```

where `epsilon = 1e-8` prevents log(0).

For a full viewport observation (vx, vy, vw, vh) with observed grid:

```
For each cell (x, y) in viewport:
    if cell is dynamic (not ocean/mountain):
        c = TERRAIN_TO_CLASS[observed_grid[y-vy][x-vx]]
        log_likelihood[k] += log(scenario_k.prediction[y, x, c] + epsilon)
```

### Posterior Computation

After all calibration observations:

```python
log_posterior[k] = log(scenario_k.prior_weight) + log_likelihood[k]
weights = softmax(log_posterior)  # normalized to sum to 1
effective_count = 1.0 / sum(w_k**2 for w_k in weights)
```

`effective_count` measures how many scenarios are "plausible":
- effective_count ≈ 1: one scenario dominates (high confidence)
- effective_count > 5: many plausible scenarios (uncertain)

### Cross-Seed Shared Posterior

All 5 seeds share one `log_likelihood` accumulator per scenario. Observations from any seed update the shared posterior. This is valid because regime is a round-level property, not per-seed.

### Temperature Scaling

Optional temperature parameter τ controls sharpness:

```python
log_posterior[k] = log(prior_weight[k]) + log_likelihood[k] / tau
```

- τ = 1.0: standard Bayesian (default)
- τ > 1.0: softer (more hedging, more like v5's approach)
- τ < 1.0: sharper (more decisive, more like v3's approach)

Start with τ = 1.0, tune via backtest.

### File

`scenario_scorer.py` — pure math, no API calls, no file I/O.

**Interface:**
```python
class ScenarioScorer:
    def __init__(self, scenarios: list[Scenario], tau: float = 1.0): ...
    def update(self, observation: Observation, initial_grid: list[list[int]]): ...
    def get_weights(self) -> np.ndarray: ...
    def effective_count(self) -> float: ...
    def best_scenario(self) -> tuple[int, float]: ...  # index, weight
```

## Component 4: Adaptive Viewport Planner

### Purpose

Select viewports that maximize information gain. Two modes:

1. **Calibration mode (Phase 1):** Maximize scenario discrimination — pick viewports where scenarios disagree most.
2. **Correction mode (Phase 2):** Maximize stochastic correction — pick viewports covering high-entropy cells that matter for scoring.

### Phase 1: Scenario Disagreement Score

For each candidate viewport, compute the weighted variance of predictions across scenarios:

```python
def disagreement_score(scenarios, weights, vx, vy, vw, vh):
    """How much do plausible scenarios disagree in this viewport?"""
    score = 0.0
    for y in range(vy, vy + vh):
        for x in range(vx, vx + vw):
            if is_dynamic(x, y):
                # Weighted mean prediction across scenarios
                mean_pred = sum(w_k * s_k.prediction[y, x] for k, s_k, w_k in ...)
                # Weighted variance
                var = sum(w_k * (s_k.prediction[y, x] - mean_pred)**2 for k, ...)
                score += var.sum()  # sum across 6 classes
    return score
```

This naturally targets cells where observing the outcome will most shift the posterior weights.

### Phase 2: Entropy-Weighted Correction Score

After regime is identified, switch to scoring based on how much an observation would improve the prediction at high-entropy cells:

```python
def correction_score(ensemble_pred, observed_mask, vx, vy, vw, vh):
    """How much scoring-relevant uncertainty can this viewport resolve?"""
    score = 0.0
    for y in range(vy, vy + vh):
        for x in range(vx, vx + vw):
            if is_dynamic(x, y) and not observed_mask[y, x]:
                cell_entropy = -sum(p * log(p) for p in ensemble_pred[y, x] if p > 0)
                score += cell_entropy
    return score
```

High-entropy cells dominate the competition score (entropy-weighted KL divergence), so directly observing them is the highest-value use of queries.

### Viewport Generation

15×15 fixed size. Valid positions: `(vx, vy)` where `0 <= vx <= 25, 0 <= vy <= 25` → 676 candidates.

1. Compute per-cell score (disagreement or correction depending on phase)
2. Convolve with 15×15 kernel for viewport-level scores
3. Discount viewports with >80% already-observed cells
4. Return top viewport

### Cross-Seed Coordination

In Phase 1 (calibration), spread viewports across different grid regions across seeds. In Phase 2 (correction), each seed independently targets its own unobserved high-entropy cells.

### File

`adaptive_planner.py` — pure math, no dependencies.

**Interface:**
```python
class AdaptiveViewportPlanner:
    def __init__(self, initial_grid: list[list[int]], vp_size: int = 15): ...

    def plan_calibration_viewport(
        self, scenarios: list[Scenario], weights: np.ndarray,
        observed_mask: np.ndarray,
    ) -> tuple[int, int, int, int]:  # vx, vy, vw, vh
        ...

    def plan_correction_viewport(
        self, ensemble_pred: np.ndarray, observed_mask: np.ndarray,
    ) -> tuple[int, int, int, int]:
        ...
```

## Component 5: Ensemble Blender

### Purpose

Combine scenario predictions into a final per-seed prediction, incorporating observations and post-processing.

### Blending

```python
def blend_scenarios(scenarios, weights):
    """Posterior-weighted ensemble. Returns [40, 40, 6]."""
    prediction = np.zeros((H, W, 6))
    for k, scenario in enumerate(scenarios):
        prediction += weights[k] * scenario.prediction
    return prediction
```

### Hard Observation Constraints

For cells directly observed via API queries, override the ensemble prediction:

```python
def apply_observations(prediction, observations):
    """Hard-constrain observed cells to one-hot."""
    for obs in observations:
        for dy in range(obs.vh):
            for dx in range(obs.vw):
                y, x = obs.vy + dy, obs.vx + dx
                if in_bounds(x, y):
                    c = TERRAIN_TO_CLASS[obs.grid[dy][dx]]
                    prediction[y, x] = one_hot(c, 6)
    return prediction
```

### Regime Adjustment Post-Processing

Apply v3's `regime_adjust.py` logic to the blended prediction:

```python
def apply_regime_adjustment(prediction, initial_grid, observed_stats):
    """Global probability rescaling based on observed regime stats.
    Reuses regime_adjust.adjust_prior_to_regime from main branch."""
    return adjust_prior_to_regime(prediction, initial_grid, observed_stats)
```

This is applied AFTER ensemble blending, using the regime statistics inferred from the scoring phase. Only applied when the dominant scenario's fingerprint differs significantly from the raw ensemble's implied statistics.

### Floor Enforcement and Normalization

```python
MIN_FLOOR = 0.005  # lower than v5's 0.035 — ensemble predictions are higher quality
MAX_FLOOR = 0.01

for y in range(H):
    for x in range(W):
        cell_entropy = entropy(prediction[y, x])
        floor = MIN_FLOOR + (MAX_FLOOR - MIN_FLOOR) * min(cell_entropy / 1.5, 1.0)
        prediction[y, x] = np.maximum(prediction[y, x], floor)
        prediction[y, x] /= prediction[y, x].sum()
```

### File

`ensemble_blender.py` — pure math + normalization.

**Interface:**
```python
def blend_and_finalize(
    scenarios: list[Scenario],
    weights: np.ndarray,
    observations: list[Observation],
    initial_grid: list[list[int]],
    observed_stats: dict | None = None,
) -> np.ndarray:  # [40, 40, 6]
```

## Component 6: Pipeline Orchestrator

### Purpose

Wire all components together. Manage the round lifecycle, API calls, timing, and fallback logic.

### End-to-End Flow

```python
def solve():
    # ── Phase 0: Setup ────────────────────────────────────────
    round_info = get_active_round()
    initial_grids = [s["grid"] for s in round_info["initial_states"]]
    grid = initial_grids[0]  # all seeds share same initial grid

    # ── Phase 1: Build Scenarios (2-10 min) ───────────────────
    # 1a. Replay-derived anchors (offline, pre-built)
    replay_library = load_replay_scenario_library()
    scenarios = generate_all_scenarios(grid, replay_library,
                                       include_v3=True, include_markov=True)
    # scenarios now has ~12 (8 replay + 3 v3 + 1 markov)

    # 1b. JAX gap-fill (GPU, ~45s for 15 param sets × 1K sims)
    jax_scenarios = generate_jax_scenarios(grid, base_params, gap_fill_params)
    scenarios.extend(jax_scenarios)
    # scenarios now has ~25

    # ── Phase 2: Calibration Queries (10 queries total) ───────
    scorer = ScenarioScorer(scenarios, tau=1.0)
    planner = AdaptiveViewportPlanner(grid)

    per_seed_observations = {i: [] for i in range(n_seeds)}
    per_seed_observed_mask = {i: np.zeros((H, W), dtype=bool) for i in range(n_seeds)}

    # 2 calibration queries per seed, round-robin
    for query_round in range(2):
        for seed_idx in range(n_seeds):
            vx, vy, vw, vh = planner.plan_calibration_viewport(
                scenarios, scorer.get_weights(),
                per_seed_observed_mask[seed_idx],
            )
            result = api_simulate(round_id, seed_idx, vx, vy, vw, vh)
            obs = Observation(vx=vx, vy=vy, vw=vw, vh=vh, grid=result["grid"])

            scorer.update(obs, grid)
            per_seed_observations[seed_idx].append(obs)
            update_observed_mask(per_seed_observed_mask[seed_idx], obs)

    # ── Phase 3: Decision Gate ────────────────────────────────
    weights = scorer.get_weights()
    eff_count = scorer.effective_count()
    best_idx, best_weight = scorer.best_scenario()

    if eff_count < 3:
        print(f"Dominant scenario: {scenarios[best_idx].name} "
              f"(weight={best_weight:.3f}, eff={eff_count:.1f})")
        # High confidence — proceed to targeted correction
    else:
        print(f"Ambiguous regime (eff={eff_count:.1f}) — "
              f"spending more queries on calibration")
        # Additional calibration queries (up to 5 more per seed)
        for query_round in range(3):
            for seed_idx in range(n_seeds):
                vx, vy, vw, vh = planner.plan_calibration_viewport(
                    scenarios, scorer.get_weights(),
                    per_seed_observed_mask[seed_idx],
                )
                result = api_simulate(round_id, seed_idx, vx, vy, vw, vh)
                obs = Observation(vx=vx, vy=vy, vw=vw, vh=vh, grid=result["grid"])
                scorer.update(obs, grid)
                per_seed_observations[seed_idx].append(obs)
                update_observed_mask(per_seed_observed_mask[seed_idx], obs)

        weights = scorer.get_weights()

    # ── Phase 4: Targeted Stochastic Correction ───────────────
    # Compute current ensemble prediction for viewport planning
    ensemble_pred = blend_scenarios(scenarios, weights)

    for seed_idx in range(n_seeds):
        queries_used = len(per_seed_observations[seed_idx])
        queries_remaining = 50 - queries_used

        for q in range(queries_remaining):
            vx, vy, vw, vh = planner.plan_correction_viewport(
                ensemble_pred, per_seed_observed_mask[seed_idx],
            )
            result = api_simulate(round_id, seed_idx, vx, vy, vw, vh)
            obs = Observation(vx=vx, vy=vy, vw=vw, vh=vh, grid=result["grid"])

            per_seed_observations[seed_idx].append(obs)
            update_observed_mask(per_seed_observed_mask[seed_idx], obs)

            # Also update scorer (more evidence never hurts)
            scorer.update(obs, grid)

        # Update weights after all queries
        weights = scorer.get_weights()

    # ── Phase 5: Submit ───────────────────────────────────────
    # Compute observed regime stats from all observations
    observed_stats = compute_observed_regime_stats(per_seed_observations, grid)

    for seed_idx in range(n_seeds):
        prediction = blend_and_finalize(
            scenarios, weights,
            per_seed_observations[seed_idx],
            grid,
            observed_stats=observed_stats,
        )
        api_submit(round_id, seed_idx, prediction)
```

### v3 Fallback

If any component fails (JAX unavailable, scorer error, timeout):

```python
try:
    solve_v7()
except Exception as e:
    print(f"v7 failed: {e}, falling back to v3")
    solve_v3()  # import from main branch's solve_v2.py
```

v7 can only improve on v3, never do worse.

### Timing Budget

| Step | Time |
|---|---|
| Load replay library (pre-built, from disk) | ~2s |
| Generate replay + v3 + Markov scenarios | ~5s |
| JAX gap-fill (15 sets × 1K sims on L4 GPU) | ~45s |
| Calibration queries (10 queries, ~0.5s each) | ~5s |
| Decision gate + optional extra calibration | ~0-8s |
| Targeted correction (~40-48 queries × 5 seeds) | ~2-4 min |
| Blend + submit | ~2s |
| **Total** | **~4-6 min** |
| **Time remaining (of 150 min)** | **~145 min buffer** |

The 145-minute buffer allows for: iterative refinement, running alternative strategies for comparison, or re-submitting improved predictions.

## Cross-Seed Protocol

### Shared Regime Posterior

All 5 seeds contribute to a single `ScenarioScorer` instance. Every observation from any seed updates the shared log-likelihood. This is valid because the regime (hidden simulation parameters) is the same for all 5 seeds.

### Query Distribution

- **Phase 1 (calibration):** Round-robin across seeds, 2 queries each. Each seed gets observations at high-disagreement viewports. After 10 queries (10 independent stochastic realizations from 5 different random seeds), regime identification is robust.
- **Phase 2 (correction):** Each seed independently queries its own high-entropy unobserved cells. No coordination needed — each seed's realization is independent.

### Why Distribute, Not Concentrate

Distributing calibration queries across 5 seeds provides:
- 5 independent stochastic samples (more robust than 10 from 1 seed)
- Every seed gets early observations for its own stochastic correction
- Protection against outlier seed behavior skewing regime estimation

## Data Structures

```python
from dataclasses import dataclass, field

@dataclass
class Scenario:
    name: str
    source: str                     # "replay", "jax", "v3_lookup", "markov"
    prediction: np.ndarray          # (40, 40, 6)
    uncertainty: np.ndarray         # (40, 40) — per-cell entropy
    fingerprint: dict               # {survival_rate, expansion_rate, ...}
    prior_weight: float = 1.0       # 2.0 for v3 scenarios

@dataclass
class Observation:
    vx: int
    vy: int
    vw: int
    vh: int
    grid: list[list[int]]           # raw terrain codes
    seed_index: int = 0

@dataclass
class ScoredEnsemble:
    scenarios: list[Scenario]
    weights: np.ndarray             # posterior weights, shape (n_scenarios,)
    effective_count: float          # 1/sum(w_k^2) — how many scenarios are plausible
    best_idx: int                   # index of highest-weight scenario
    best_weight: float              # weight of dominant scenario
```

## Parallel Coding Architecture

Six new modules with zero cross-module code dependencies (they depend on existing modules like `feature_predictor.py` and `local_sim_jax.py`, but not on each other). They communicate through the `Scenario`, `Observation`, and `ScoredEnsemble` data structures.

### Module Dependency Graph

```
replay_scenarios.py ──┐
                      ├──→ pipeline_v7.py (orchestrator)
jax_scenarios.py ─────┤
                      │
scenario_scorer.py ───┤
                      │
adaptive_planner.py ──┤
                      │
ensemble_blender.py ──┘
```

All 5 non-orchestrator modules can be developed simultaneously by parallel agents. The orchestrator can also be developed in parallel using stub imports.

### Module Specifications

| Module | Input | Output | Dependencies |
|---|---|---|---|
| `replay_scenarios.py` | Replay files from GCS, initial grid | `list[Scenario]` | `feature_predictor.py` (for v3 lookups), `markov_predictor.py` |
| `jax_scenarios.py` | Initial grid, param sets | `list[Scenario]` | `local_sim_jax.py` |
| `scenario_scorer.py` | Scenarios, observations | Posterior weights, effective count | None (pure math) |
| `adaptive_planner.py` | Scenarios, weights, observed mask | Viewport coordinates | None (pure math) |
| `ensemble_blender.py` | Scenarios, weights, observations | Final prediction `[40,40,6]` | `regime_adjust.py` (from main branch). Also owns `compute_observed_regime_stats()` |
| `pipeline_v7.py` | Round info from API | Submitted predictions | All above + API client |

### Shared Constants

```python
# shared_types.py — data structures + constants used by all modules
NUM_CLASSES = 6
W, H = 40, 40
VP_SIZE = 15

TERRAIN_TO_CLASS = {0: 0, 10: 0, 11: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}

OCEAN = 10
PLAINS = 11
EMPTY = 0
SETTLEMENT = 1
PORT = 2
RUIN = 3
FOREST = 4
MOUNTAIN = 5
```

## Validation Plan

### Backtest Methodology

Use existing viewport-masked, leave-one-round-out framework:

1. Hold out one round
2. Build replay scenario library from remaining 7 rounds
3. Generate scenarios for held-out round's grid
4. Simulate 50 queries per seed with stochastic viewport sampling
5. Run full v7 pipeline (scoring, decision gate, targeted correction)
6. Score against ground truth
7. 15 stochastic runs per fold for stability

### Minimum Acceptance Criteria

| Metric | v3 Baseline (4-round CV) | v5 Baseline (8-round CV) | v7 Minimum |
|---|---|---|---|
| Mean score (all rounds) | 79.5 | 77.7 | >= 79.5 (match v3) |
| Worst fold | 77.4 (R1, standard survival) | 69.2 (collapse) | >= 69.0 |
| Collapse round (f1dac9a9) | 79.0 | 69.2 | >= 69.0 |
| Harsh survival (8e839974) | 83.0 | ~79.8 (survival mean) | >= 80.0 |

Note: v3 numbers are from commit `faebc03` 4-round cross-validation. v5 numbers are from 8-round viewport-masked backtest. First step of validation is running all three (v3, v5, v7) on the same 8-round framework for a fair comparison.

### Key Comparisons

The backtest should report v7 vs v3 vs v5 per round, showing that v7 matches or exceeds the better of v3/v5 on every regime.

### Rollout Strategy

1. **Backtest:** v7 vs v3 vs v5 on all 8 rounds. Must meet acceptance criteria.
2. **Shadow run:** On next active round, compute v7 predictions but submit v3. Compare post-round.
3. **Deploy:** If shadow scores match or exceed v3, switch to v7 for live submission.
4. **Fallback:** v3 remains deployable. If v7 regresses, revert.

## Files to Create

| File | Purpose | Parallel Stream |
|---|---|---|
| `shared_types.py` | Data structures, constants, type definitions | First (all modules import) |
| `replay_scenarios.py` | Replay transition tables + scenario generation | Stream 1 |
| `jax_scenarios.py` | JAX gap-fill scenario generation | Stream 2 |
| `scenario_scorer.py` | Bayesian scenario scoring | Stream 3 |
| `adaptive_planner.py` | Viewport selection (calibration + correction) | Stream 4 |
| `ensemble_blender.py` | Weighted blend + post-processing | Stream 5 |
| `pipeline_v7.py` | End-to-end orchestrator | Stream 6 (after stubs) |
| `backtest_v7.py` | Validation against v3 and v5 | After all modules |

## Files to Reuse (No Modification)

| File | Used By |
|---|---|
| `local_sim_jax.py` | `jax_scenarios.py` |
| `feature_predictor.py` | `replay_scenarios.py` (v3 lookups, baseline, scoring) |
| `markov_predictor.py` | `replay_scenarios.py` (Markov scenario) |
| `regime_adjust.py` (from main) | `ensemble_blender.py` (post-processing) |
| `gcs_data.py` | `replay_scenarios.py` (pull replay data) |
| `viewport_masked_eval.py` | `backtest_v7.py` |

## Key References

- Sisson, S.A., Fan, Y., & Beaumont, M.A. (2018). "Handbook of Approximate Bayesian Computation" — ABC framework for scenario matching
- v3 commit `faebc03`: regime-specific feature lookup scoring 79.5 avg
- v5 `pipeline.py`: Beta-Binomial continuous regime detection
- MinXEnt design spec (2026-03-21): constraint library and viewport selector concepts

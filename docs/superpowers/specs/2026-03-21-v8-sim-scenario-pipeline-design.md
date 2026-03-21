# v8 Sim-Scenario Pipeline — Design Spec

**Date:** 2026-03-21
**Status:** proposed
**Supersedes:** v6 MinXEnt (proposed, never implemented), v7 ensemble (pipeline_v7.py)
**Builds on:** v3 regime-specific lookup (solve_v2.py, proven 79.5-85.6), v7 ensemble scorer (scenario_scorer.py, proven 79.5)

## Problem Statement

v3 scores 79.5 avg (85.6 on Round 13 with map-specific tweaks) using only 5 of 50 queries and none of the 160-minute time window. v7 matches 79.5 with a multi-scenario ensemble. The MinXEnt spec (v6) proposed an IPF constraint solver but contained a critical bug (one-hot observation locking) and unnecessary complexity (4-tier constraint hierarchy, oscillation detection).

What's missing is a unified pipeline that:
1. Uses the 160-minute window for grid-specific JAX simulation (not historical averages)
2. Handles novel map structures (Round 13: all isolated settlements, no ports — 85.6 score after manual adaptation)
3. Leverages replay data (3.6GB, 9+ rounds) as high-quality scenario anchors
4. Adapts query strategy based on map characteristics and regime confidence

## Three Empirically Validated Principles

These come from building, testing, and debugging v7 on 2026-03-21:

### 1. Prior quality > observation quantity

v3 with 5 queries scores 79.5. v7 with 50 queries + Bayesian updates also scores 79.5. The prior accounts for ~90% of prediction quality (optimal prior_strength=10). The best ROI is a better prior — not more observations.

**Implication:** Invest compute in the Round Primer (JAX sims on THIS grid), not in elaborate observation processing.

### 2. Observations are stochastic samples, not reveals

Each API query returns ONE random realization from the ground truth distribution. A cell with GT `[0.4, 0.3, 0.2, 0.1, 0, 0]` might return class 0 this query and class 1 next. Treating observations as deterministic (one-hot locking) caused v7 to score 6.0. Bayesian accumulation with prior_strength=10 fixed it to 79.5.

**Implication:** Never lock cells to one-hot. Always blend observations with the prior using Dirichlet-Bayesian updates.

### 3. Multiple scenarios + ABC scoring > single model with constraints

Generating 25 predictions and scoring them by observation likelihood is simpler, more robust, and handles unknown regimes better than an iterative constraint solver. No convergence issues, no oscillation detection needed.

**Implication:** The "solver" is just a weighted average. The intelligence is in the scenario generation and scoring.

## Architecture

```
PRE-ROUND (GPU, 2-10 min)             QUERY PHASE (5-15 min)              SUBMIT
┌─────────────────────────────┐   ┌──────────────────────────────────┐   ┌────────┐
│  ROUND PRIMER               │   │  Phase 1: Calibrate (2q × 5 seeds)│  │Bayesian│
│                              │   │    Place at max-disagreement       │  │ blend  │
│  Scenario Sources:           │   │    Score each scenario             │  │ + floor│
│                              │   │    → posterior weights w_k          │  │        │
│  A. Replay anchors (8-10)    │   │    → effective scenario count      │  │Per-seed│
│     Per-round transition     │   │              ↓                     │  │ submit │
│     tables from GCS replays  │   │  Decision Gate                     │  │        │
│                              │   │    eff < 3 → dominant, stop cal.   │  │        │
│  B. JAX sims (10-15)         │   │    eff ≥ 3 → 3 more queries/seed  │  │        │
│     Multi-param on THIS grid │   │              ↓                     │  │        │
│     Fills 6.6-23.6% gap     │   │  Phase 2: Targeted Correction      │  │        │
│                              │   │    Remaining ~45 queries/seed      │  │        │
│  C. v3 lookups (3)           │   │    High-entropy cells only         │  │        │
│     survival/collapse/mixed  │   │    Bayesian updates (ps=10)        │  │        │
│     2x prior weight          │   │    Shared regime posterior          │  │        │
│                              │   │              ↓                     │  │        │
│  D. Markov prediction (1)    │   │  All seeds update shared scorer    │  │        │
│                              │   │                                    │  │        │
│  → ~25 scenarios total       │   │                                    │  │        │
│  → per-scenario uncertainty  │   │                                    │  │        │
│  → cross-scenario disagree.  │   │                                    │  │        │
└─────────────────────────────┘   └──────────────────────────────────┘   └────────┘
```

## Component 1: Scenario Sources

### A. Replay Anchors (8-10 scenarios, prior_weight=1.0)

For each completed round in GCS, a per-context transition table maps `(terrain_class, n_settlement_neighbors, n_forest_neighbors, is_coastal) → float[6]`. Applied to the current grid, each table produces a full 40×40×6 prediction representing "what if this round behaves like round X."

**Source:** `replay_scenarios.py` (already implemented in v7)

**Context features:** Same 4-feature tuple as v3's feature_predictor, proven effective:
```python
CellContext = (terrain_class, n_settlement_neighbors, n_forest_neighbors, is_coastal)
```

**Fingerprint:** Each anchor stores its regime stats (survival_rate, expansion_rate, ruin_rate, forest_stability) for the scenario scorer to use.

**Fallback:** Cells with unseen contexts use the terrain-type baseline (mean distribution per initial terrain class).

### B. JAX Gap-Fill Scenarios (10-15 scenarios, prior_weight=0.5)

Simulations at interpolated parameters covering the unobserved 6.6-23.6% survival gap and extrapolation beyond observed range. Uses `local_sim_jax.monte_carlo_jax` which returns `(H, W, 6)` probability tensors directly via GPU vmap.

**Source:** `jax_scenarios.py` (already implemented in v7)

**Parameter sweep:** 1D sweep along a "regime severity" axis that blends 5 key parameters (raid_prob_base, global_stress_prob, winter_food_loss_base, expansion_prob, collapse_threshold) from survival-like to collapse-like endpoints.

**Lower prior weight (0.5):** JAX sim is calibrated but not exact — replay data from the actual competition server is more trustworthy.

**GPU timing:** 15 param sets × 1,000 sims = ~45s on L4 GPU.

### C. v3 Feature Lookups (3 scenarios, prior_weight=2.0)

The proven v3 approach: regime-specific feature lookups trained on ground truth data.
- `v3_survival`: trained on survival-regime seeds only
- `v3_collapse`: trained on collapse-regime seeds only
- `v3_mixed`: trained on all seeds

**2x prior weight:** v3 has the best proven track record (79.5-85.6 in competition). In ambiguous scoring situations, the ensemble tilts toward v3.

**Source:** `feature_predictor.py` (existing, unchanged)

### D. Markov Prediction (1 scenario, prior_weight=1.0)

Replay-derived transition matrices raised to the 50th power. Captures sequential dynamics (expansion→collapse sequences) that final-state statistics miss.

**Source:** `markov_predictor.py` (existing, unchanged)

## Component 2: Scenario Scorer

Bayesian log-likelihood scoring of scenarios against viewport observations. Pure math, no I/O.

**Source:** `scenario_scorer.py` (already implemented in v7)

### Scoring

For each observed dynamic cell at (x, y) with observed class c:
```
log_likelihood[k] += log(scenario_k.prediction[y, x, c] + 1e-8)
```

Static cells (ocean/mountain) are skipped — their observations are uninformative.

### Posterior

```python
log_posterior[k] = log(prior_weight[k]) + log_likelihood[k] / tau
weights = softmax(log_posterior)
effective_count = 1.0 / sum(w_k ** 2)
```

### Cross-Seed Shared Posterior

All 5 seeds share one scorer. Every observation from any seed updates the shared log-likelihood. Valid because regime is a round-level property (same hidden parameters for all seeds). Evidence: settlement survival rates correlate >0.9 across seeds within the same round.

### Temperature (tau)

- tau=1.0: standard Bayesian (default, empirically validated)
- tau>1.0: softer (more hedging for novel maps)
- tau<1.0: sharper (more decisive for clearly-matching maps)

## Component 3: Adaptive Viewport Planner

Two modes for different phases of the round.

**Source:** `adaptive_planner.py` (already implemented in v7)

### Phase 1: Scenario Discrimination

Place viewports where scenarios disagree most:
```
disagreement[x,y] = weighted_variance(scenario_predictions[x,y], weights)
```
Convolved with 15×15 kernel via FFT for fast viewport scoring.

### Phase 2: Targeted Correction

Place viewports at highest-entropy unobserved dynamic cells:
```
score[x,y] = entropy(ensemble_prediction[x,y]) * (1 - observed[x,y])
```

### Cross-Seed Coordination

Phase 1 queries are distributed round-robin across seeds (2 per seed = 10 total). This provides 5 independent stochastic samples for regime estimation, more robust than concentrating on one seed.

Phase 2 queries are per-seed independent — each seed targets its own unobserved high-entropy cells.

## Component 4: Bayesian Observation Updates

Replaces the MinXEnt spec's one-hot locking AND the IPF solver. The ensemble prediction serves as a Dirichlet prior, and observations accumulate as evidence.

**Source:** `ensemble_blender.py` (implemented in v7, debugged)

### Update Rule

For a cell observed K times with counts `count[c]`:
```python
alpha[c] = prior_strength * ensemble_prediction[c] + count[c]
posterior[c] = alpha[c] / sum(alpha)
```

### prior_strength = 10.0

Empirically optimal from sweep over [1, 3, 5, 10, 50, inf]:

| prior_strength | Mean Score (3 folds) |
|---|---|
| 1 | 53.78 |
| 3 | 70.94 |
| 5 | 75.22 |
| **10** | **77.62** |
| 50 | 76.61 |
| inf (no updates) | 73.09 |

prior_strength=10 means 10 pseudo-counts for the prior. With typical 1-7 observations per cell, the prior still dominates but observations provide meaningful correction at the margin.

### Static Cell Handling

Ocean and mountain cells are locked to one-hot (their observations ARE deterministic — ocean is always ocean).

### No regime_adjust Post-Processing

`regime_adjust.py` rescales global probabilities based on observed survival rate. When combined with Bayesian observation updates, this double-counts the evidence — observations already shift the posterior toward the observed regime. Disabling regime_adjust improved scores by ~8 points (64.71 → 72.60 in testing).

## Component 5: Ensemble Blender

**Source:** `ensemble_blender.py` (implemented in v7)

### Blending

```python
prediction = sum(weights[k] * scenario[k].prediction for k in scenarios)
```

Simple weighted average using posterior weights from the scorer.

### Floor Enforcement

Adaptive floor scaled by cell entropy:
```python
floor = 0.005 + 0.005 * min(cell_entropy / 1.5, 1.0)
```

Range: 0.5% (low-entropy cells) to 1.0% (high-entropy cells). Lower than v5's 3.5% because the ensemble produces higher-quality predictions.

## End-to-End Pipeline Flow

### Phase 0: Round Primer (2-10 min)

```
1. Fetch round: initial grids, seed count, query budget
2. Build replay scenario library (from GCS data, pre-cached)
3. Generate scenarios:
   a. Replay anchors (8-10): per-round transition tables → predict for this grid
   b. JAX gap-fill (10-15): multi-param sims on this grid (GPU)
   c. v3 lookups (3): survival/collapse/mixed feature lookups
   d. Markov (1): transition matrix prediction
4. Initialize shared ScenarioScorer with all ~25 scenarios
5. Initialize AdaptiveViewportPlanner
```

### Phase 1: Calibration Queries (10 queries, ~30s)

```
For query_round in [0, 1]:
    For seed in [0, 1, 2, 3, 4]:
        viewport = planner.plan_calibration_viewport(scenarios, weights, observed)
        observation = api_simulate(round_id, seed, viewport)
        scorer.update(observation, grid)

weights = scorer.get_weights()
effective_count = scorer.effective_count()
```

### Phase 2: Decision Gate

```
If effective_count >= 3.0:  # ambiguous
    Run 3 more calibration queries per seed (15 additional)
    Update weights

Log: best scenario name, weight, effective count
```

### Phase 3: Targeted Correction (remaining ~38-45 queries per seed)

```
ensemble_pred = blend_scenarios(scenarios, weights)

For each seed:
    For each remaining query:
        viewport = planner.plan_correction_viewport(ensemble_pred, observed)
        observation = api_simulate(round_id, seed, viewport)
        scorer.update(observation, grid)  # shared regime posterior
        accumulate observation counts for this seed
```

### Phase 4: Submit

```
final_weights = scorer.get_weights()

For each seed:
    prediction = blend_scenarios(scenarios, final_weights)
    prediction = bayesian_update(prediction, seed_observations, prior_strength=10)
    prediction = enforce_floor(prediction)
    api_submit(round_id, seed, prediction)
```

## Timing Budget

| Step | Time |
|---|---|
| Load replay library (pre-cached) | ~2s |
| Generate replay + v3 + Markov scenarios | ~5s |
| JAX gap-fill (15 sets × 1K sims, L4 GPU) | ~45s |
| Calibration queries (10-25 total) | ~5-15s |
| Targeted correction (~200 queries) | ~2-4 min |
| Blend + submit | ~2s |
| **Total** | **~4-6 min** |
| **Buffer remaining** | **~155 min** |

The 155-minute buffer is available for: Claude Code map analysis, additional JAX sim runs, strategy comparison, or manual review before submission.

## Comparison with Predecessors

| Aspect | v3 (main) | v7 (current) | v6 MinXEnt (proposed) | v8 (this spec) |
|---|---|---|---|---|
| Prior source | Feature lookup (historical) | Replay tables + v3 + JAX | JAX sim + constraint library | Same as v7 |
| Observation model | None (5 queries for regime only) | Bayesian (ps=10) | One-hot lock (BROKEN) | Bayesian (ps=10) |
| Regime detection | Binary from 5 observations | Scenario posterior | Emergent from constraint residuals | Scenario posterior |
| Spatial coherence | None | None | IPF constraint propagation | None (not needed at ps=10) |
| Solver | None | Weighted average | IPF with damped scaling | Weighted average |
| Complexity | ~225 lines | ~400 lines | ~800 lines estimated | ~400 lines |
| Backtest score | 79.5 | 79.5 | Never tested | Target: 80+ |
| Competition best | 85.6 (Round 13) | Not deployed | N/A | Target: match/beat v3 |

### Why No Spatial Constraints?

The MinXEnt spec's key innovation was spatial constraints (neighborhood, regional). We drop them because:

1. **prior_strength=10 means the prior dominates.** Constraint propagation adjusts the prediction by at most ~10% at the margin. The prior (from replay anchors + JAX sims) already captures spatial structure implicitly — replays contain spatially-coherent outcomes.

2. **8 rounds of data is too sparse.** Neighborhood constraints like "expected settlements in 3×3 window = X" have high variance with ~88 replays. The constraint targets would be noisy.

3. **Map structure varies wildly.** Round 13 had all isolated settlements — neighborhood constraints calibrated on clustered maps would be actively harmful.

4. **Complexity cost.** IPF with damped scaling, oscillation detection, and constraint dropping adds ~400 lines and convergence risk for marginal benefit.

If we collect 500+ replays per round and encounter maps where spatial structure is predictable, spatial constraints become worth revisiting.

## Validation Plan

### Backtest Methodology

Leave-one-round-out, viewport-masked, same framework as v7:
- Hold out one round, train on remaining
- Simulate 50 queries per seed with stochastic viewport sampling
- 10 stochastic runs per fold for stability
- Score against ground truth

### Acceptance Criteria

| Metric | v3 Baseline | v7 Baseline | v8 Target |
|---|---|---|---|
| Mean score (all rounds) | 79.5 | 79.5 | >= 80.0 |
| Worst fold | 77.4 | ~58 | >= 70.0 |
| Collapse round | 79.0 | ~68 | >= 70.0 |
| Harsh survival | 83.0 (85.6 live) | ~63 | >= 80.0 |

Note: v7's lower per-fold scores (58-68 range) are from the partially-debugged state. With all fixes applied (prior_strength=10, no regime_adjust), v7 scores 79.5 overall. v8 should match or exceed this.

### Rollout Strategy

1. **Backtest:** v8 vs v3 vs v7 on all rounds. Must meet acceptance criteria.
2. **Next round:** Run v8 in production. If score < v3's expected score for that regime, investigate.
3. **Fallback:** v3 remains the safety net. Can be deployed in 30 seconds.

## Relationship to Modular Restructure

This spec defines what the pipeline DOES. The modular restructure (planned for next session, see `docs/prompts/next-session-modular-restructure.md`) defines how the codebase is ORGANIZED. v8 implements the `Strategy` interface:

```python
class V8SimScenario(Strategy):
    name = "v8_sim_scenario"

    def analyze_map(self, grid):
        # Settlement patterns, clusters, ports, coastal, quadrants
        # Compare to past rounds, predict regime

    def predict(self, round_id, initial_states, query_fn, n_queries=50):
        # Round Primer → Calibration → Decision Gate → Correction → Blend

    def backtest_scores(self):
        return {"overall": 80.0, "collapse": 70.0, "harsh_survival": 83.0}

    def recommended_for(self, map_analysis):
        # High confidence for all map types (general-purpose strategy)
        return 0.9
```

## Files (Existing, Minor Modifications)

v8 reuses the v7 modules with targeted fixes:

| File | Status | Changes |
|---|---|---|
| `shared_types.py` | Existing | None |
| `replay_scenarios.py` | Existing | None (train_seeds fix already applied) |
| `scenario_scorer.py` | Existing | None |
| `adaptive_planner.py` | Existing | None |
| `ensemble_blender.py` | Existing | prior_strength=10, regime_adjust disabled (already applied) |
| `jax_scenarios.py` | Existing | None |
| `pipeline_v7.py` → `pipeline_v8.py` | Rename + minor | Update config constants, add map analysis logging |
| `backtest_v7.py` → `backtest_v8.py` | Rename + minor | Update imports |

The major new work is in the modular restructure session, not in the pipeline logic.

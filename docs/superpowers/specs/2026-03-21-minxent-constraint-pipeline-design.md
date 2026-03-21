# Minimum Cross-Entropy Constraint Pipeline — Design Spec

**Date:** 2026-03-21
**Status:** proposed
**Supersedes:** v5 pipeline (pipeline.py) — Dirichlet per-cell + BetaRegimeEstimator

## Problem Statement

The current v5 pipeline treats each cell independently (Dirichlet prior from feature lookup), handles regime detection as a separate subsystem (BetaRegimeEstimator), and uses ad-hoc spatial smoothing and cross-seed pooling. This leaves signal on the table:

1. **Prior quality (pain point D):** Feature lookup uses 4 coarsely-binned features. Cells are modeled independently, so spatial correlations are lost. Priors come from historical averages, not the specific grid geometry.

2. **Regime handling (pain point A):** Binary regime classification fails on harsh-survival rounds (theta~0.24). The Beta estimator is separate from the prediction model, creating an information bottleneck.

3. **Scoring metric alignment:** We're scored on entropy-weighted KL divergence, but the Dirichlet model doesn't directly optimize this. Maximum entropy / minimum cross-entropy is the theoretically optimal framework for KL-scored prediction.

## Solution: MinXEnt with Constraint Propagation

Reframe the prediction problem as constrained entropy optimization, inspired by Sheppard (2023) "A Simple Minesweeper Algorithm" and Jaynes' principle of maximum entropy.

**Core insight:** Instead of modeling each cell independently, define *constraints that span multiple cells* and solve for the joint probability distribution that:
- Satisfies all constraints (from observations, replays, simulator)
- Minimizes KL divergence from a prior (from replay statistics and round-specific simulation)
- This is theoretically well-motivated for our KL-based scoring metric (see Theoretical Justification section)

## Architecture

```
PRE-ROUND (seconds)              PER-SEED LOOP (50 queries)          SUBMIT
+------------------------+    +----------------------------------+   +--------+
|  Round Primer           |    |         Solve-Observe Cycle      |   | Blend  |
|                         |    |                                  |   | & Post |
|  Initial grid ->        |    |  +---------+    +------------+  |   |        |
|  JAX sim (1K+ runs)     |    |  | MinXEnt |<-->|  Viewport  |  |   | Cross- |
|  -> Per-cell prior      |    |  | Solver  |    |  Selector  |  |   | seed   |
|  -> Spatial covar.      |    |  +----+----+    +------------+  |   | final  |
|  -> Regime profile      |    |       |                          |   | blend  |
|                         |    |       v                          |   |        |
|  Constraint Library     |    |  Cross-Seed Constraint Bus       |   |        |
|  (from replays, GT)     |    |  seed0 <--> seed1 <--> ... <--> |   |        |
|  -> Cell priors         |    |                                  |   |        |
|  -> Neighborhood        |    |  Regime Posterior                |   |        |
|  -> Regional            |    |  (emergent from global           |   |        |
|  -> Global/regime       |    |   constraint residuals)          |   |        |
+------------------------+    +----------------------------------+   +--------+
```

### Components

1. **Constraint Library** (offline) — Mined from replays + GT. Contains hierarchical constraints.
2. **Round Primer** (pre-round, ~30s on GPU) — JAX simulation for round-specific priors.
3. **MinXEnt Solver** (online core) — Extended IPF over 6-class categoricals with damped scaling.
4. **Viewport Selector** (online) — Information-theoretic query strategy with propagation awareness.
5. **Cross-Seed Constraint Bus** (online) — Correlation-weighted observation sharing across seeds.

## Component 1: Constraint Library

Built offline from all available replays and ground truth. Contains four tiers of constraints.

### Constraint Format

Two constraint types serve different mathematical roles:

```python
@dataclass
class LinearConstraint:
    """Sum-type constraint: expected count of a class across a cell set.
    Enforceable via IPF scaling. Used for tiers 2, 3, 4."""
    cell_indices: list[tuple[int, int]]  # which cells participate
    class_index: int                      # which terrain class
    target: float                         # expected count
    confidence: float                     # weight (see Confidence Weighting)
    regime: str | None                    # "survival", "collapse", or None (universal)
    tier: str                             # "neighborhood", "regional", "global"

@dataclass
class CellPrior:
    """Full distribution prior for a single cell. Used for tier 1.
    Enforced via MinXEnt prior pull, not IPF scaling."""
    cell: tuple[int, int]
    distribution: np.ndarray              # shape (6,) — full class distribution
    confidence: float
```

**Important distinction:** Only `LinearConstraint` (sum of probabilities for one class across a set of cells = target) is enforceable via the IPF scaling step. Non-linear statistics (connected component sizes, transition counts) cannot be expressed as linear constraints. These are captured indirectly: the cell priors and neighborhood constraints are calibrated from replays that exhibit these non-linear patterns, so the non-linear structure is encoded in the constraint *values*, not the constraint *form*.

### Confidence Weighting

Constraint confidence = `sqrt(n_samples)`. Rationale: this is a deliberate compromise between equal weighting (weight=1, ignores sample size) and full precision weighting (weight=n, over-trusts large samples). The sqrt provides diminishing returns — 100 samples is 10x more confident than 1, but 10,000 samples is only 100x, not 10,000x. This prevents high-sample constraints from completely dominating low-sample ones, which matters because our replay data is unevenly distributed across contexts.

### Tier 1: Cell Constraints

Per-cell transition priors. For each cell, given initial terrain and local context, what is the expected year-50 distribution?

**Context features** (richer than current 4-feature binned lookup):
- Initial terrain class
- Exact count of each neighbor type in Moore neighborhood (not binned)
- Distance to nearest settlement, port, coast
- Local settlement density (5x5 window)
- Whether cell is on a frontier (settlement bordering wilderness)

**Extraction:** For each (context -> outcome) pair across all replays and GT, compute mean 6-class distribution and sample count. Stored as `CellPrior` objects. Confidence weight = `sqrt(n_samples)`.

**Key change:** No regime split at this tier. Regime-dependent behavior is captured by global constraints (tier 4) pulling the solution. Cell constraints represent average behavior across regimes.

### Tier 2: Neighborhood Constraints

Encode spatial correlations — the new capability unlocked by the MaxEnt framework.

**Types:**
- **Settlement cluster size:** "Expected number of settlements in a 3x3 window centered on an initial settlement = X"
- **Forest persistence:** "Expected number of forest cells in a 3x3 window centered on an initial forest cell = Y"
- **Ruin spreading:** "Expected number of ruin cells in a 3x3 window centered on an initial ruin = Z"
- **Port co-survival:** "Expected number of port cells in a 5x5 window containing 2+ initial ports = W"

**Extraction:** Sliding window statistics over all replays. Store mean + count per pattern.

### Tier 3: Regional Constraints

Meso-scale spatial patterns, all expressible as linear sum constraints:
- **Quadrant settlement counts:** "Expected settlement count in NW/NE/SW/SE quadrant = X"
- **Coastal vs interior ratios:** "Expected settlement count among coastal cells = X"
- **Dense zone counts:** "Expected settlement count in the 10x10 subgrid with highest initial settlement density = X"

Note: Connected component statistics and other non-linear patterns are NOT included as constraints (they cannot be expressed as linear sums). Their effects are captured indirectly through the cell priors and neighborhood constraints calibrated from replays.

### Tier 4: Global Constraints (Regime-Dependent)

Each constraint exists in survival and collapse variants. All targets are **extracted from replay data** during the offline build phase. The values below are illustrative examples from our current 8-round dataset — the actual values will be recomputed as more replays are collected.

| Statistic | Survival Target (illustrative) | Collapse Target (illustrative) |
|---|---|---|
| Total surviving settlements (count) | 12 +/- 4 | 1 +/- 1 |
| Total ruins (count) | 8 +/- 3 | 20 +/- 5 |
| Total forest cells (count) | extract from replays | extract from replays |

Note: "Settlement survival rate" is a ratio, not a linear sum. It is NOT included as a direct constraint. Instead, it is converted to a count constraint: `expected surviving settlements = survival_rate * initial_settlement_count` where `initial_settlement_count` is known from the initial grid. This is the "Total surviving settlements" row above.

The solver activates a weighted blend based on the current regime posterior. As observations accumulate, one variant dominates.

## Component 2: Round Primer

Before any queries, generate a round-specific prior for THIS initial grid.

### Steps

1. **Identify static cells:** Ocean/mountain locked immediately.
2. **Compute cell context features** for all dynamic cells.
3. **Look up cell constraints** from library -> `cell_prior[40, 40, 6]`.
4. **Run JAX simulator:** 1,000+ simulations on this initial grid.
   - Per-cell empirical distributions -> `sim_prior[40, 40, 6]`
   - Spatial covariance from sim outputs
   - Regime profile: fraction of sims that look survival vs collapse
5. **Blend priors:**
   ```
   sim_confidence = min(n_sims / 1000, 1.0)
   prior = sim_confidence * sim_prior + (1 - sim_confidence) * cell_prior
   ```
6. **Initialize MinXEnt solver** for each seed with blended prior.
7. **Initialize shared regime posterior** from sim regime profile.
8. **Build cross-seed correlation map** for this grid's contexts.

## Component 3: MinXEnt Solver

The core prediction engine. Generalizes Sheppard's IPF algorithm from Bernoulli to 6-class categorical, and from MaxEnt to MinXEnt (staying close to a prior).

### State

```python
NUM_CLASSES = 6
grid_dist: np.ndarray  # shape (40, 40, 6)
# Sum over last axis = 1.0 for every cell
```

### Class Mapping

6 classes, matching the existing codebase (`bayesian_predictor.py` TERRAIN_TO_CLASS):

| Class Index | Terrain Types | Notes |
|---|---|---|
| 0 | Empty, Ocean, Plains | Merged — all non-feature land/water |
| 1 | Settlement | Dynamic — key prediction target |
| 2 | Port | Dynamic |
| 3 | Ruin | Dynamic |
| 4 | Forest | Dynamic |
| 5 | Mountain | Static — locked to one-hot |

**Static cells:** Ocean (always class 0) and Mountain (always class 5) are identified from the initial grid and locked to one-hot distributions. They are excluded from all constraint updates. The solver only operates on dynamic cells (~600-1200 cells per grid depending on map).

### Initialization

```
For each cell (x, y):
    if static (ocean/mountain):
        grid_dist[x, y] = one_hot(terrain_class)  # locked forever
    else:
        grid_dist[x, y] = blended_prior[x, y]     # from Round Primer
```

### IPF Update Rules

**Constraint scaling** (for constraint "expected count of class k across cells Omega = target c"):
```
current_sum = sum(grid_dist[i, k] for i in Omega)
if abs(current_sum - c) > epsilon and current_sum > 0:
    # Normalize confidence to [0, 1] range for damping
    # max_confidence is the highest confidence across all constraints
    damping = confidence / max_confidence  # in [0, 1]
    damped_scale = 1 + damping * (c / current_sum - 1)
    # Clamp to prevent negative probabilities
    damped_scale = max(damped_scale, 0.01)
    grid_dist[i, k] *= damped_scale  for i in Omega (unlocked only)
```

The `damping` factor is the constraint's confidence normalized to [0, 1] relative to the strongest constraint. `damping=1.0` means full IPF scaling (like Sheppard), `damping=0.1` means 10% movement toward the target. The clamp to 0.01 prevents sign flips.

**MinXEnt prior pull** (regularization toward simulation prior):
```
grid_dist[i] = grid_dist[i]^(1 - eta) * prior[i]^eta
renormalize grid_dist[i]
```
where eta is a small step size (e.g., 0.01).

**Hard observation constraints:**
```
grid_dist[x, y] = one_hot(observed_class)  # locked, never updated
```

### Full Algorithm

```
INITIALIZE:
    grid_dist <- blended_prior (40x40x6)
    Lock static cells

AFTER EACH VIEWPORT OBSERVATION:
    Lock observed cells to one-hot

    ITERATE until convergence (or max 50 iterations):

        # 1. Neighborhood constraints (tier 2)
        For each neighborhood constraint (Omega, k, target, weight):
            current = sum(grid_dist[i, k] for i in Omega)
            if abs(current - target) > epsilon:
                damped_scale = 1 + weight * (target / current - 1)
                grid_dist[i, k] *= damped_scale  for unlocked i in Omega

        # 2. Regional constraints (tier 3)
        Same damped scaling over larger cell sets

        # 3. Global constraints (tier 4, regime-weighted)
        regime_w = regime_posterior.survival_weight
        For each global constraint:
            target = regime_w * target_survival + (1 - regime_w) * target_collapse
            Apply damped scaling over all dynamic cells

        # 4. Prior pull (MinXEnt regularization)
        grid_dist = grid_dist^(1-eta) * prior^eta  (unlocked cells only)

        # 5. Renormalize each cell to sum to 1

        # 6. Re-lock observed and static cells

        # Check convergence: max change in any cell < epsilon

    UPDATE regime posterior:
        # Combine sim-based prior with observation evidence
        # Normalized L1 residuals against each regime's global constraints
        n_global = number of global constraints
        residual_surv = sum(|actual - surv_target| / surv_stddev) / n_global
        residual_coll = sum(|actual - coll_target| / coll_stddev) / n_global

        # Log-posterior: prior from sim + likelihood from residuals
        # Temperature tau controls sharpness (tunable, start with 1.0)
        tau = 1.0
        log_surv = log(prior_surv) - residual_surv / tau
        log_coll = log(prior_coll) - residual_coll / tau
        regime_posterior = softmax([log_surv, log_coll])
        # prior_surv, prior_coll initialized from Round Primer sim regime profile
```

### Damped Scaling Rationale

Sheppard's original uses full scaling (p *= c/sum), which works for small minesweeper boards with non-overlapping constraints. Our system has hundreds of overlapping constraints across ~9,600 variables, which is NOT classical IPF — it's a fixed-point iteration inspired by IPF. Full scaling would cause oscillation in this setting.

Damped scaling:
```
damped_scale = 1 + weight * (target/current - 1)
```
moves a fraction toward the target each iteration. Higher confidence constraints move faster. This empirically improves stability but does NOT have a theoretical convergence guarantee for arbitrary constraint sets.

### Convergence and Oscillation Handling

Since convergence is not guaranteed, we implement explicit monitoring:

```
residual_history: list[float] = []  # track total residual per iteration

AFTER each iteration:
    total_residual = sum(|current - target| * weight for all constraints)
    residual_history.append(total_residual)

    # Convergence: residual below threshold
    if total_residual < convergence_threshold:
        break

    # Oscillation detection: residual increased for 3 consecutive iterations
    if len(residual_history) >= 4 and all(
        residual_history[-i] > residual_history[-i-1] for i in range(1, 4)
    ):
        # Drop the lowest-confidence active constraint and retry
        drop_weakest_constraint()
        # If already dropped 10% of constraints, stop and return current best

    # Hard cap: 50 iterations
    if iteration >= 50:
        break  # return current distribution (still valid, just not fully converged)
```

The solver always returns a valid probability distribution (each cell sums to 1) even if not fully converged. A partially-converged solution is still better than the raw prior — it just hasn't fully propagated all constraint information.

### Interaction Between Prior Pull and Constraint Scaling

The prior pull step (`grid_dist^(1-eta) * prior^eta`) acts as a regularizer that prevents the distribution from drifting too far from the simulation prior. With eta=0.01 and max 50 iterations, the cumulative pull is bounded: `1 - 0.99^50 ≈ 0.39` toward the prior. This is intentional — we WANT the prior to have significant influence on unconstrained cells. For cells where constraints are strong (observed cells, cells in many overlapping constraints), the constraint scaling dominates the prior pull.

If the prior pull proves too strong in practice, reduce eta or apply it only every N-th iteration. This is a tunable parameter.

### Computational Cost

Per IPF iteration: ~1,200 dynamic cells x ~500 active constraints x NUM_CLASSES. Each operation is a multiply + normalize. With numpy vectorization, sub-millisecond per iteration.

Per query: score ~40 viewport candidates + 1 API call + IPF solve (up to 50 iterations) + cross-seed propagation. With lazy re-solving (only re-solve seeds that received new soft constraints above a threshold), we avoid solving all 5 seeds every query. Estimated: ~1-2s per query including API latency.

Total: 250 queries x 1.5s = ~6 min + 30s primer = **~7 min per round** (conservative).

## Component 4: Viewport Selector

Single unified strategy replacing the current two-phase approach. Selects the viewport whose observation will reduce total grid entropy the most.

### Three-Component Score

```
score(V) = w1 * direct_uncertainty(V)
         + w2 * constraint_leverage(V)
         + w3 * regime_information(V)
```

**Direct Uncertainty:** Sum of Shannon entropy across dynamic cells in the viewport.
```
direct_uncertainty(V) = sum(H(grid_dist[x, y]) for (x, y) in V if dynamic)
```

**Constraint Leverage:** How many unsatisfied constraints this viewport participates in.
```
constraint_leverage(V) = sum(weight_j * abs(residual_j) for constraints touching V)
```
Captures the ripple effect — observing cells in high-residual constraints propagates information to the rest of the grid.

**Regime Information:** How much the viewport would clarify the regime. Computed by checking how much cell priors differ between survival and collapse variants:
```
regime_information(V) = sum(
    JSD(cell_prior_survival[x,y], cell_prior_collapse[x,y])
    for (x,y) in V if dynamic
)
```
where `cell_prior_survival` and `cell_prior_collapse` are the tier-1 cell prior distributions under each regime assumption (pre-computed during constraint library build from regime-split replay data). JSD (Jensen-Shannon divergence) measures how distinguishable the two regime predictions are for each cell. Cells where survival and collapse predictions look identical provide no regime information. This is computed once per constraint library build, not during the solve loop, so it adds no runtime cost.

### Weight Schedule

| Budget Phase | w1 (direct) | w2 (leverage) | w3 (regime) |
|---|---|---|---|
| Queries 1-10 (20%) | 0.2 | 0.3 | 0.5 |
| Queries 11-35 (50%) | 0.3 | 0.5 | 0.2 |
| Queries 36-50 (30%) | 0.5 | 0.4 | 0.1 |

### Viewport Candidate Generation

Viewports are fixed at **15x15 cells** (competition constraint). Valid positions: (vp_x, vp_y) where 0 <= vp_x <= 25 and 0 <= vp_y <= 25.

1. Compute per-cell combined score (direct_uncertainty + constraint_leverage + regime_information)
2. Convolve with 15x15 kernel to get viewport-level scores for all 676 positions
3. Discount viewports with >80% already-observed cells (soft discount, not hard exclusion — remaining 20% may contain high-value cells)
4. Take top ~40 candidates for detailed scoring with cross-seed coordination

### Cross-Seed Viewport Coordination

When scoring a viewport for seed k, discount `direct_uncertainty` for cells already observed in other seeds (proportional to cross-seed correlation). This spreads coverage across grid regions across seeds.

## Component 5: Cross-Seed Constraint Bus

All 5 seeds share the same initial grid but differ in simulation random seed. Cross-seed sharing exploits this.

### Cross-Seed Correlation Map

Built offline from replay data. For each (initial_terrain, context) combination, compute variance of year-50 outcome across different sim_seeds.

- **correlation ~ 1.0:** Ocean, mountain, isolated forest -> nearly deterministic outcome
- **correlation ~ 0.5:** Settlement with moderate food supply -> could go either way
- **correlation ~ 0.1:** Frontier settlement in contested area -> highly stochastic

### Observation Flow

When seed k observes cell (x,y) as class c:

```python
for other_seed in all_seeds - {seed_k}:
    corr = correlation_map[x, y]
    if corr > 0.05:  # skip negligible
        soft_target = corr * 1.0 + (1 - corr) * grid_dist_j[x, y, c]
        solver[other_seed].add_soft_constraint(
            cell=(x, y),
            class_k=c,
            target=soft_target,
            confidence=corr,
            tier="cell"
        )
```

### Shared Regime Posterior

One regime posterior shared across all 5 seeds. This is valid because "regime" (survival vs collapse) is a property of the **round** (the underlying simulation parameters and map), not the individual seed. All 5 seeds share the same initial grid and simulation parameters — they differ only in the random seed, which affects stochastic outcomes but not the overall regime character. Evidence: in our replay data, settlement survival rates are highly correlated across seeds within the same round (correlation > 0.9).

Every viewport observation from any seed updates the shared regime posterior. When seed 0's observations suggest survival, this shifts global constraints for seeds 1-4 immediately.

## End-to-End Pipeline Flow

### Phase 0: Offline (when new replay data arrives)

1. Load all replays + ground truth cache
2. Build Constraint Library (cell, neighborhood, regional, global constraints)
3. Compute cross-seed correlation statistics per context
4. Serialize to disk

### Phase 1: Round Primer (new round appears, ~30s on GPU)

1. Fetch round metadata: initial grids, query budget
2. Compute cell contexts, look up cell constraints
3. Run JAX simulator (1,000+ runs) -> sim_prior + regime profile
4. Blend priors: `sim_confidence * sim_prior + (1 - sim_confidence) * cell_prior`
5. Initialize solvers, shared regime posterior, correlation map

### Phase 2: Query Loop (all seeds, ~250 total queries)

```
WHILE budget remains across any seed:
    1. Select globally best (seed, viewport) pair across all seeds
       - Score all candidates using 3-component scorer
       - Discount for cross-seed overlap
    2. Query the API
    3. Hard-constrain observed cells in this seed's solver
    4. Update shared regime posterior
    5. Push soft constraints to other seeds via cross-seed bus
    6. Re-solve all affected seeds
```

Key: pick the globally best (seed, viewport) pair, not round-robin. Seeds with high remaining uncertainty get more queries.

### Phase 3: Submit

1. Final solve with all constraints (max_iterations=200)
2. Adaptive floor enforcement (low-entropy cells: 0.001, high-entropy: 0.01)
3. Renormalize and submit

### Timing Budget

| Step | Time |
|---|---|
| Round Primer (JAX sim 1K runs) | ~20-30s on GPU |
| Per query (score candidates + API call + IPF solve for queried seed + lazy re-solve 1-2 affected seeds) | ~1-2s |
| 250 total queries (5 seeds x 50) | ~4-8 min |
| Final solve + submit | ~5s |
| **Total** | **~5-9 min per round** |

Note: "lazy re-solve" means we only re-solve other seeds when cross-seed soft constraints exceed a change threshold. In practice, most queries only trigger a re-solve for the queried seed.

## Failure Modes and Fallbacks

| Failure | Detection | Fallback |
|---|---|---|
| JAX sim unavailable | Import error | Use cell_prior from constraint library only |
| IPF doesn't converge | Max iterations with residual > threshold | Return current best distribution |
| Constraint contradiction | Oscillating residuals | Drop lowest-confidence constraints until stable |
| API timeout | HTTP error | Retry with backoff, skip viewport on repeated failure |

## Comparison with Current v5 Pipeline

| Aspect | Current v5 | MinXEnt Pipeline |
|---|---|---|
| Cell model | Independent Dirichlet per cell | Joint distribution via shared constraints |
| Prior source | Feature lookup (4 binned features) | JAX simulation (1K+ runs on THIS grid) + replay library |
| Spatial coherence | Post-hoc Gaussian smoothing | Emerges from neighborhood/regional constraints |
| Regime detection | Separate BetaRegimeEstimator | Emergent from global constraint residuals |
| Cross-seed sharing | Flat pool_weight=0.13 | Correlation-weighted soft constraints |
| Viewport strategy | Two-phase (greedy + adaptive) | Single info-theoretic scorer with propagation awareness |
| Theoretical basis | Conjugate Bayesian (per-cell) | Jaynes' MaxEnt / MinXEnt (joint, well-motivated for KL scoring) |

## Theoretical Justification

Our scoring metric is `score = 100 * exp(-3 * weighted_KL)` where `weighted_KL = Σ w(x,y) * KL(gt(x,y) || pred(x,y))` and `w(x,y)` is the entropy of the ground truth at cell (x,y).

MinXEnt finds the distribution `q` that minimizes `KL(q || prior)` subject to constraints. This is NOT the same as minimizing `KL(gt || q)` (what we're scored on), because we don't know `gt`. However, when the constraints accurately capture statistics of the ground truth distribution, the MinXEnt solution is the best prediction we can make:

1. **Jaynes' argument:** Among all distributions consistent with the known constraints, the MaxEnt/MinXEnt distribution makes the fewest additional assumptions. Any other distribution would bake in assumptions that may be wrong, adding expected KL divergence.

2. **Practical argument:** Our constraints are calibrated from replays that are Monte Carlo samples from the same simulator. When we have enough replays, the constraint targets converge to the true expected values. The MinXEnt solution consistent with these targets is the best available estimate of the ground truth distribution.

3. **Caveat:** This is "optimal in the information-theoretic sense" (Jaynes, Shore & Johnson), not a guarantee of lowest KL from the specific ground truth. If our constraints are systematically biased (e.g., the simulator doesn't match the competition server), the solution will be systematically off. The quality of the prediction is bounded by the quality of the constraints.

## Validation Plan

Before deploying v6 in competition, validate against v5 on historical data:

### Backtest Methodology

Use the existing viewport-masked, leave-one-round-out framework (consistent with `backtest_v4_vs_v5.py`):
- Hold out one round, train constraints on remaining rounds
- Simulate 50 queries with 15x15 viewports (10 stochastic runs per fold for stability)
- Score against ground truth using competition metric

### Minimum Acceptance Criteria

| Metric | v5 Baseline | v6 Minimum to Deploy |
|---|---|---|
| Mean score (all rounds) | 77.7 | >= 77.7 (no regression) |
| Worst fold (collapse round) | 69.2 | >= 65.0 (allow small regression if mean improves) |
| Survival round mean | 79.8 | >= 78.0 |

### Rollout Strategy

1. **Phase 1:** Backtest v6 against v5 on all historical rounds. Must meet acceptance criteria.
2. **Phase 2:** Run v6 in shadow mode on the next live round (compute v6 predictions but submit v5). Compare scores post-round.
3. **Phase 3:** If shadow mode scores match or exceed v5, switch to v6 for live submission.
4. **Fallback:** Keep v5 pipeline intact and deployable. If v6 regresses in competition, revert.

### Integration with Existing Code

- `pipeline_v6.py` coexists with `pipeline.py` (v5) — both remain runnable
- Reuses existing modules: API client, data loading (`ground_truth_cache.json`), `local_sim_jax.py`, `fetch_replays.py`, `gcs_data.py`
- Replaces: `bayesian_predictor.py`, `beta_regime.py`, `feature_predictor.py`, `viewport_planner.py`
- Backtest script: new `backtest_v6.py` using same evaluation framework as `backtest_v4_vs_v5.py`

## Key References

- Sheppard, M. (2023). "A Simple Minesweeper Algorithm" — IPF for entropy optimization with constraints
- Jaynes, E.T. (1957). "Information Theory and Statistical Mechanics" — Maximum entropy principle
- Shore, J. & Johnson, R. (1980). "Axiomatic derivation of the principle of maximum entropy and minimum cross-entropy" — MinXEnt is uniquely correct for inductive inference
- Darroch, J.N. & Ratcliff, D. (1972). "Generalized iterative scaling for log-linear models" — IPF convergence theory
- Bogaert, P. (2002). "Spatial prediction of categorical variables: the Bayesian maximum entropy approach" — BME for categorical spatial data

## Files to Create

| File | Purpose |
|---|---|
| `constraint_library.py` | Constraint extraction, storage, serialization |
| `minxent_solver.py` | Extended IPF solver for 6-class categoricals |
| `viewport_selector.py` | Information-theoretic viewport scoring |
| `cross_seed_bus.py` | Correlation-weighted observation sharing |
| `round_primer.py` | JAX simulation + prior blending |
| `pipeline_v6.py` | End-to-end orchestrator |
| `tests/test_minxent_solver.py` | Solver convergence, constraint satisfaction |
| `tests/test_constraint_library.py` | Constraint extraction correctness |
| `tests/test_viewport_selector.py` | Scoring function validation |
| `tests/test_cross_seed_bus.py` | Correlation map + soft constraint flow |

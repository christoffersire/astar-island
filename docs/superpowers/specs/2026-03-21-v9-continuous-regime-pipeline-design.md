# V9 Continuous Regime Pipeline Design

**Date:** 2026-03-21
**Status:** proposed

## Problem Statement

Our current prediction pipeline has three systemic failures:

1. **Binary regime classification creates a gap.** Historical rounds cluster at 2-7% survival (collapse) and 23-60% survival (growth). The 7-23% zone has no training data. Round 16 scored in this gap (16.7% survival) and neither model fit.

2. **Catastrophic regime misclassification.** R3 scored 7.4 and R10 scored 18.3 — both from using the wrong regime's prior. The map-level signal (port count) was ignored in favor of noisy observation-based detection.

3. **Observations are underutilized.** With prior_strength=10, Bayesian updates give 9% weight to observations. With 90% cell coverage, we have strong per-cell evidence that's barely used. Prior strength is fixed regardless of confidence.

## Key Findings From Analysis

Empirical replay analysis (5,400 replays, 14 rounds) established:

- **Ruins last exactly 1 year**, then resolve to settlement (48%), plains (34%), forest (17%), port (1%)
- **Settlement death rate**: 5%/year (survival) to 14.5%/year (collapse) — driven by global winter severity
- **Deaths are globally correlated** (shared winter shock, r=0.23 within replay) but spatially beneficial (dying neighbor helps survival, risk ratio 0.23x)
- **Conflict is local and zero-sum** at <5 tile range (wealth correlation r=-0.43)
- **Ports are harmful** — ocean adjacency reduces survival (3.0% vs 14.5%)
- **Individual settlement attributes (food, pop, wealth, defense) do NOT predict survival** (AUC=0.58). Fate is driven by global parameters, not local endowment.
- **Stochasticity is massive**: same initial conditions produce wildly different outcomes (collapse CV=0.85, growth CV=0.15)
- **Ground truth is from hundreds of internal simulations.** Our training data is our own Monte Carlo estimate from 40-100 replays per seed — noisier than the competition's.

## Design

### Architecture Overview

Three improvement paths compose into a single pipeline, addressing different layers of the prediction problem:

```
┌─────────────────────────────────────────────────────┐
│                   ROUND STARTS                       │
│                                                      │
│  Initial Map (free) ──► Map Prior                    │
│    • port count            • ContinuousRegimeEstimator│
│    • settlement count      • survival_rate estimate   │
│    • topology              • confidence               │
│                                                      │
├──────────── QUERY PHASE 1: Regime (2-10 queries) ───┤
│                                                      │
│  Adaptive budget from Ridge model confidence:        │
│    n_detection = int(2 + 8 × (1 - confidence))      │
│    High conf (4 ports) → ~2 queries                  │
│    Low conf (ambiguous) → ~10 queries                │
│                                                      │
│  Observations ──► Refine regime estimate             │
│    • death_rate d̂                                    │
│    • growth_rate ĝ                                   │
│    • regime confidence                               │
│                                                      │
├──────────── BUILD PREDICTIONS (3 paths parallel) ───┤
│                                                      │
│  Path 1: Regime-weighted feature lookup              │
│    • weight training seeds by regime similarity       │
│    • continuous blend, no gap                         │
│    • use v2 features if validated                     │
│                                                      │
│  Path 2: Replay-calibrated transitions               │
│    • per-context rates from replay data               │
│    • MarkovPredictor with fit_per_regime()            │
│    • blend at 20-30% weight with Path 1              │
│                                                      │
│  Path 3: Birth-death simulator                       │
│    • calibrate (d̂, ĝ) from observations             │
│    • run 1000 sims on actual map                     │
│    • blend by regime confidence (more weight when     │
│      confidence is low / in the gap)                  │
│                                                      │
├──────────── COMBINE ────────────────────────────────┤
│                                                      │
│  Continuous confidence blend:                        │
│    path3_weight = 0.30 + 0.40 × (1 - confidence)    │
│    path12_weight = 1 - path3_weight                  │
│    (ranges: 0.30 at full confidence to 0.70 at zero) │
│                                                      │
├──────────── QUERY PHASE 2: Observations (remaining) ┤
│                                                      │
│  Score-weighted viewport placement                   │
│    • target settlement areas with uncertain outcomes  │
│    • importance = P(settl) × (1 - P(settl))          │
│                                                      │
│  Cross-seed pooling                                  │
│    • seed 0 regime stats inform seeds 1-4            │
│    • pool_weight = 0.10                              │
│                                                      │
│  Adaptive Bayesian updates                           │
│    • prior_strength = 5 + 7 × confidence × coverage  │
│    • range: 5 (uncertain) to 12 (confident)          │
│                                                      │
├──────────── SUBMIT ─────────────────────────────────┤
│                                                      │
│  enforce_floor(0.005, 0.01) → normalize → submit     │
└─────────────────────────────────────────────────────┘
```

### Path 1: Continuous Regime + Weighted Feature Lookup

**Problem solved:** The binary regime gap and catastrophic misclassification.

**Changes:**

1. **Map-prior driven detection budget.** Use the existing `MapPriorModel.predict()` (Ridge regression on port count, coastal settlements, mountains, port-to-settlement ratio, quadrant balance) to set detection budget via continuous function:
   ```
   map_estimate = regime_estimator.estimate_from_map(grid)
   n_detection = int(2 + 8 * (1 - map_estimate.confidence))
   ```
   High confidence (e.g., 4 ports → confidence ~0.95 → 2 queries). Low confidence → up to 10 queries. This uses the principled Ridge model rather than a hand-coded lookup table, and avoids maintaining two separate prior estimation paths.

2. **Continuous regime estimation.** Wire `ContinuousRegimeEstimator` (already built) into the strategy. Output: `estimated_survival_rate` (float 0-1), not a binary label. The Ridge model already provides both survival rate and confidence — no binary classification anywhere in the pipeline.

3. **Regime-weighted feature lookup.** Weight training seeds by Gaussian kernel:
   ```
   weight[round_i] = exp(-((surv_estimated - surv_round_i) / bandwidth)^2)
   bandwidth = 0.10
   ```
   Build one weighted feature lookup, not two binary models. Requires modifying `build_feature_lookup()` to accept sample weights.

   **Weighted accumulation implementation:** For each context key, the current code sums ground truth distributions and divides by count. With weights:
   ```python
   def build_feature_lookup(seeds, weights=None):
       # weights is per-seed (inherited from round weight)
       for i, seed in enumerate(seeds):
           w = weights[i] if weights is not None else 1.0
           for y, x in dynamic_cells:
               key = extract_cell_features(grid, y, x)
               lookup[key]['weighted_sum'] += w * ground_truth[y, x]
               lookup[key]['weight_total'] += w
       # Normalize
       for key in lookup:
           lookup[key]['distribution'] = lookup[key]['weighted_sum'] / lookup[key]['weight_total']
   ```
   Weights are per-seed (each seed inherits its round's weight). The fallback chain in v1 and v2 uses the same weighted accumulation — fallback keys aggregate from the same weighted pool. `build_feature_lookup_v2()` follows the same pattern.

4. **Adaptive prior_strength.**
   ```
   n_samples = lookup_count[context]
   prior_strength = 5.0 + 7.0 × min(confidence, 1.0) × min(n_samples / 20, 1.0)
   ```
   Range: 5 (uncertain, rare context) to 12 (confident, common context).

5. **Cross-seed observation pooling.** Seed 0 regime statistics refine the regime estimate for seeds 1-4 before querying them.

### Path 2: Better Features + Replay Integration

**Problem solved:** Coarse feature bins, unused replay dynamics, wasted observations.

**Changes:**

1. **V2 features in production** (if backtest validates). Adds settlement distance, cluster size, plains adjacency. ~500 context groups vs ~108 current.

2. **Replay-derived transition rates per context per round.** For each historical round, extract per-context transition statistics from replays. Weight by regime similarity (same kernel as Path 1).

3. **MarkovPredictor with weighted transitions.** The existing `fit_per_regime()` accepts a binary `regime_map: dict {round_id: "survival" | "collapse"}`, which contradicts the continuous regime philosophy. Two options:
   - **Option A (simple):** Continue using binary regime selection for Markov — classify the estimated survival rate into collapse/survival and select the corresponding matrix. This is acceptable because Markov is a secondary signal (20-30% weight), so binary selection here has limited impact.
   - **Option B (principled):** Extend MarkovPredictor to accept per-round weights (same Gaussian kernel as Path 1). Build a single weighted transition matrix. This requires modifying `fit_per_regime()` to `fit_weighted(round_weights: dict)`.

   **Decision:** Start with Option A in Phase 3. If backtest shows Markov blend weight is >30%, upgrade to Option B. Markov makes uncorrelated errors with feature lookup — blending reduces variance regardless of which option is used.

4. **Score-weighted viewport placement.** Replace entropy maximization with competition-score importance:
   ```
   importance[y, x] = prior[settlement] × (1 - prior[settlement])
   ```
   Target contested settlement cells, not just high-entropy cells.

5. **Cross-seed pooling.** Transfer round-level statistics from observed seeds to unobserved seeds. Pool weight = 0.10.

### Path 3: Calibrated Birth-Death Simulator

**Problem solved:** No predictions possible in the regime gap (7-23% survival).

**Model:**
```
Each year (50 iterations):
  For each settlement:
    death_prob = death_rate × local_context_modifier
    if random() < death_prob → becomes ruin

  For each ruin (age == 1 year):
    if near thriving settlement (< 5 tiles):
      fate = weighted_choice({settlement: 0.48, plains: 0.34, forest: 0.17, port: 0.01})
    else:
      fate = weighted_choice({settlement: 0.10, plains: 0.55, forest: 0.34, port: 0.01})
    Note: forest creation happens HERE (17% of ruins become forest).
    This is the only source of new forests in the simulation.

  For each empty/plains cell adjacent to settlement:
    if random() < expansion_rate:
      becomes settlement

  For each forest cell adjacent to settlement:
    if random() < expansion_rate * 0.5:  # forests harder to colonize
      becomes settlement
    Note: this is the only way forests are destroyed (colonization).
    Net forest change = ruins_to_forest - forests_colonized.
```

**Calibration:** Grid search over:
- `death_rate in [0.02, 0.20]` (historical range: 0.05 survival to 0.145 collapse)
- `expansion_rate in [0.001, 0.05]` (historical range: 0.002 collapse to 0.028 survival)
- Grid resolution: 20×20 = 400 parameter combinations
- For each combination: run 50 fast simulations, compute simulated death/expansion rates
- Score: `|sim_death - obs_death| + |sim_expansion - obs_expansion|`
- Bayesian regularization: multiply score by prior from historical round distribution

**Integration:** Run 1000 simulations on actual map with best-fit parameters. Average year-50 grids to get (40, 40, 6) distribution. Blend with Path 1+2 using continuous confidence formula:
```
path3_weight = 0.30 + 0.40 × (1 - regime.confidence)
```

**Performance:** ~10ms per simulation in numpy with vectorized operations (benchmark early in Phase 1). If pure Python loops are too slow, use numpy broadcasting for death/expansion checks or adapt the existing JAX infrastructure at `simulation/local_sim_jax.py`. Target: calibration (400×50=20K sims) + prediction (1000 sims) completes in <60 seconds locally.

### New Strategy: V9Strategy

Composes all three paths into a single `Strategy` subclass:

```python
class V9Strategy(Strategy):
    name = "v9_continuous"

    def predict(self, round_id, initial_states, query_fn, budget):
        # Phase 1: Map prior + adaptive detection queries
        map_estimate = self.regime_estimator.estimate_from_map(grid)
        n_detection = self._detection_budget(map_estimate)
        detection_obs = self._run_detection(query_fn, n_detection)
        regime = self.regime_estimator.refine(map_estimate, detection_obs)

        # Phase 2: Build predictions (3 paths)
        path1_pred = self._weighted_feature_lookup(regime)
        path2_pred = self._replay_markov_blend(regime, path1_pred)
        path3_pred = self._birth_death_simulate(regime, grid)

        # Phase 3: Combine by confidence
        blended = self._confidence_blend(path1_pred, path2_pred, path3_pred, regime)

        # Phase 4: Observation queries + Bayesian updates
        for seed_idx in range(n_seeds):
            blended[seed_idx] = self._observe_and_update(
                query_fn, blended[seed_idx], regime, seed_idx
            )

        return PredictionResult(predictions=blended, ...)
```

## Phase 1 Validation Decision Matrix

Phase 1 runs four validations in parallel. Depending on which pass, the implementation path adjusts:

| Birth-Death Sim | v2 Features | Weighted Lookup | Action |
|----------------|-------------|-----------------|--------|
| Scores > 75 | Improves | Improves | Build full V9 (all 3 paths) |
| Scores > 75 | No improvement | Improves | V9 with v1 features, skip v2 |
| Scores < 70 | Any | Improves | V9 without Path 3 (Path 1+2 only) |
| Scores < 70 | Any | No improvement | Investigate — something fundamental is wrong |
| Scores > 75 | Any | No improvement | Use Path 3 as primary, Path 1 as fallback |

"Improves" means > 1 point backtest improvement over current v3_plus (79.3). The key gate is: does weighted feature lookup improve? If yes, Path 1 is the core. If no, we need to understand why before proceeding.

## Skill Changes (separate implementation — depends on pipeline stability)

These skills are workflow orchestration that depends on the V9 pipeline being complete and stable. They should be implemented AFTER the pipeline is validated, not concurrently.



### `analyze-round` (modify)
- Add ContinuousRegimeEstimator output (survival rate + confidence)
- Add map-prior short circuit recommendation
- Add adaptive query budget allocation
- Add closest historical round by continuous survival rate

### `observe-round` (new)
Interactive observation workflow:
- Phase 1: Adaptive detection queries
- Phase 2: Calibrate birth-death simulator
- Phase 3: Build multi-path predictions
- Phase 4: Score-weighted observation queries with cross-seed pooling
- Phase 5: Compare variants, recommend submission
- Saves all variants for potential resubmission

### `deploy-round` (modify)
- Accept pre-built variant from observe-round
- Support resubmission within time window

### `prepare-round` (new)
Between-round automation:
- Farm replays for newly completed round (target 200+/seed)
- Update ground truth cache with new replays
- Re-run backtest with updated data
- Re-validate birth-death simulator
- Report readiness status

### `review-round` (modify)
Post-round learning:
- Score all saved prediction variants against ground truth
- Identify optimal variant per regime type
- Log findings to memory
- Trigger replay farming if coverage < 200/seed

## Implementation Phases

### Phase 1: Validate Assumptions (parallel, on GCP)
- [ ] Test birth-death simulator against 14 historical ground truths
- [ ] Backtest v2 features vs v1 with same regime handling
- [ ] Backtest weighted feature lookup (continuous) vs binary regime
- [ ] Farm replays to 200+/seed for all rounds

### Phase 2: Core Pipeline — Path 1 (sequential)
- [ ] Add sample weight support to `build_feature_lookup()`
- [ ] Map-prior short circuit in query allocation
- [ ] Wire ContinuousRegimeEstimator into V9Strategy
- [ ] Implement adaptive prior_strength
- [ ] Implement cross-seed pooling
- [ ] Create V9Strategy class
- [ ] Full backtest validation

### Phase 3: Feature & Observation Improvements — Path 2
- [ ] Deploy v2 features in V8 (if validated)
- [ ] Extract per-context transition rates from replays per round
- [ ] Integrate MarkovPredictor.fit_per_regime()
- [ ] Score-weighted viewport placement
- [ ] Cross-seed observation pooling

### Phase 4: Birth-Death Simulator — Path 3
- [ ] `simulation/birth_death_sim.py` (~100 lines)
- [ ] Calibration function (grid search with Bayesian prior)
- [ ] Integration into V9Strategy
- [ ] Full pipeline backtest

### Phase 5: Skills & Workflow
- [ ] Modify `analyze-round` skill
- [ ] Create `observe-round` skill
- [ ] Modify `deploy-round` skill
- [ ] Create `prepare-round` skill
- [ ] Modify `review-round` skill

## Success Criteria

| Metric | Current | Target | Measurement |
|--------|---------|--------|-------------|
| Backtest mean | 79.3 | 85+ | LOO cross-validation |
| Worst fold (collapse) | ~69 | 75+ | Collapse rounds in backtest |
| Live score consistency | 65 avg | 78+ avg | Next 5 competition rounds |
| Catastrophic failures | 2 rounds < 20 | 0 | No round below 50 |
| Gap handling | No data 7-23% | Smooth | Birth-death sim fills gap |

## What We Are NOT Building

- **Covariance matrix optimization** — N=14 rounds is too small. Wrong loss function (quadratic vs exponential).
- **Spatial SVD** — Maps differ across rounds; physical cell positions are not aligned.
- **Settlement attribute models** — AUC=0.58; individual attributes don't predict survival.
- **Full JAX simulator fix** — Forests 4x too high. Separate effort from this pipeline.
- **Complex ensemble weighting** — Simple confidence-based blend instead.

## Risks

| Risk | Probability | Impact | Mitigation |
|------|-------------|--------|------------|
| Birth-death model too simplified | Medium | Path 3 scores < 70 | Validate in Phase 1 before building integration. Fall back to Path 1+2 only. |
| v2 features cause sparse bins | Low | Some contexts have < 5 samples | Fallback chain to v1 context. Validate in Phase 1. |
| Continuous regime interpolation doesn't help in gap | Low | Same as current for gap rounds | Birth-death simulator fills the gap independently. |
| More replays don't improve scores | Very low | Wasted compute | Replay farming is cheap (free API, GCP compute). |
| Adaptive prior_strength is miscalibrated | Medium | Over/under-trust observations | Cross-validate prior_strength values in backtest. |

## Dependencies

- GCP compute for replay farming and parallel backtesting
- ContinuousRegimeEstimator (already built in `components/regime_estimator.py`)
- MarkovPredictor with fit_per_regime (already built in `components/markov_predictor.py`)
- V2 feature extraction (already built in `components/feature_lookup.py`)
- Ground truth cache with 14 rounds (exists at `data/ground_truth/cache.json`)
- Replay data for 14 rounds (exists at `data/replays/` and `gs://astar-island-data`)

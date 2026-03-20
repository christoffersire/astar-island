# Beta-Binomial Continuous Regime Detection — Design Spec

**Date:** 2026-03-20
**Status:** Proposed
**Pipeline version:** v5

## Problem

The current pipeline (v4) uses binary regime classification (survival vs collapse) from 5 dedicated detection queries on seed 0. This fails on "harsh survival" rounds (survival rate ~0.24):

- Binary threshold at 0.15 misclassifies 49% of the time due to stochastic variance
- Misclassification as collapse costs ~30 points (56.4 vs 86.7 optimal)
- 5 queries are "wasted" on detection instead of Bayesian prediction updates
- The mixed model (no regime detection) actually outperforms the "correct" survival model on harsh rounds (85.5 vs 79.3) because the binary model overshoots

## Key Research Findings

1. **Regime is a continuous spectrum, not binary.** PCA on 8 rounds shows PC1 explains 95.9% of variance — all features (survival, expansion, forest stability, ruin rate) move together on a single "vitality" axis.

2. **Optimal interpolation for harsh survival is ~45% collapse weight.** The best prediction for round 8e839974 (survival=0.236) blends survival and collapse models nearly equally, scoring 86.7 vs 79.3 for pure survival.

3. **Settlement stats (population, food, wealth) are not useful.** Per-settlement stats are similar across all regimes. The discriminating signal is the *count* of surviving settlements, which is already captured by terrain grid observations.

4. **The mixed model is the safest default.** With no regime information, the mixed model scores 85.5 on the hardest round — better than either pure regime model.

## Design

### Architecture: Dual-Prior Beta-Binomial

Replace the binary detection phase with a continuous regime estimator that operates alongside the existing Bayesian prediction pipeline.

### Component 1: BetaRegimeEstimator

A shared Beta posterior on a scalar survival-rate parameter `theta in [0, 1]`.

**State:** `Beta(alpha, beta)`, initialized to `Beta(2, 2)` (weak prior, E[theta] = 0.5).

**Update rule:** For each viewport observation, scan cells where the initial terrain was settlement or port:
- Outcome is still settlement/port: `alpha += 1` (survival evidence)
- Outcome is ruin/forest/empty/plains: `beta += 1` (collapse evidence)

**Correlation handling:** Settlement cells within a single viewport are spatially correlated (same simulation seed). To avoid overconfident posteriors, each viewport contributes a **discounted update**: instead of incrementing alpha/beta by 1 per cell, we increment by `1/sqrt(n_settlements_in_viewport)` per cell. This means a viewport with 9 settlements contributes an effective sample size of ~3 rather than 9. Across different seeds and viewports, the correlation is weaker, so the discount is conservative.

**Query — raw theta:** `E[theta] = alpha / (alpha + beta)` — this is the estimated survival rate, NOT the blend weight.

**Query — blend weight:** The raw theta must be rescaled to a model interpolation weight. The survival model is trained on rounds with mean survival rate `mu_surv` (~0.40), and the collapse model on rounds with mean `mu_coll` (~0.04). The blend weight is the linear position of the observed theta between these endpoints:

```python
blend_weight = (theta - mu_coll) / (mu_surv - mu_coll)
blend_weight = clip(blend_weight, 0.0, 1.0)
```

Verification against known rounds:
- theta=0.42 (clear survival) → (0.42-0.04)/(0.40-0.04) = 1.06 → clipped to **1.0** (full survival model)
- theta=0.04 (clear collapse) → (0.04-0.04)/(0.40-0.04) = 0.0 → **0.0** (full collapse model)
- theta=0.236 (harsh survival) → (0.236-0.04)/(0.40-0.04) = **0.54** (matches empirically optimal 0.55)

The `mu_surv` and `mu_coll` values are computed from training data during model construction: mean survival rate across rounds (not seeds) in each group, recomputed each round from the latest cache. Any symmetric Beta prior (1,1 or 2,2 or 10,10) gives the same clipped default at zero observations; Beta(2,2) is chosen for its effect on convergence speed (regularizing away from extreme estimates with few observations).

**Cross-seed sharing:** One instance shared across all 5 seeds. All observations from all seeds update the same posterior. This is valid because all seeds share the same hidden parameters.

**Convergence:** After observing ~20 settlement cells across multiple viewports and seeds (typically 3-5 queries total), the posterior standard deviation is small enough for a reliable estimate. The sqrt-discount ensures we don't overcount correlated observations.

### Component 2: Dual-Prior BayesianGridPredictors

Per seed, maintain TWO `BayesianGridPredictor` instances:

1. **Survival predictor:** Initialized with `survival_prior = (1-MARKOV_WEIGHT) * survival_lookup + MARKOV_WEIGHT * survival_markov`
2. **Collapse predictor:** Initialized with `collapse_prior = (1-MARKOV_WEIGHT_COLLAPSE) * collapse_lookup + MARKOV_WEIGHT_COLLAPSE * collapse_markov`

Both predictors receive every viewport observation for their seed. Both maintain independent Dirichlet posteriors. This avoids the chicken-and-egg problem of needing regime information to set the prior.

**Training the endpoint models:** The pipeline builds these directly using `build_feature_lookup` and `build_terrain_baseline` from `feature_predictor.py`:

```python
# Group seeds by round, classify each round
rounds = defaultdict(list)
for s in train_seeds:
    rounds[s["round_id"]].append(s)

survival_seeds, collapse_seeds = [], []
for round_id, round_seeds in rounds.items():
    regime, surv_rate = classify_round_regime(round_seeds)
    if regime == "collapse":
        collapse_seeds.extend(round_seeds)
    else:
        survival_seeds.extend(round_seeds)

survival_lookup = build_feature_lookup(survival_seeds)
survival_baseline = build_terrain_baseline(survival_seeds)
collapse_lookup = build_feature_lookup(collapse_seeds)
collapse_baseline = build_terrain_baseline(collapse_seeds)

# Compute calibration endpoints (mean survival rate per group, averaged across rounds)
mu_surv = np.mean([classify_round_regime(rounds[rid])[1]
                    for rid in rounds if classify_round_regime(rounds[rid])[0] != "collapse"])
mu_coll = np.mean([classify_round_regime(rounds[rid])[1]
                    for rid in rounds if classify_round_regime(rounds[rid])[0] == "collapse"])
```

The binary split at `survival_rate < 0.10` (from `classify_round_regime`) defines the endpoints. Rounds with intermediate survival (like 8e839974 at 0.236) are assigned to the survival group for training — this is intentional: they are survival rounds (settlements do survive, just at lower rates). The blend weight via theta handles the interpolation.

The `RegimePredictor` class itself is no longer used. Only `classify_round_regime` is reused for the training split. The Markov predictor's per-regime prediction is also called directly.

### Component 3: Prediction Assembly

After all queries are spent:

```python
theta = regime_estimator.mean()         # E[theta] from Beta posterior
blend_weight = regime_estimator.blend_weight()  # rescaled to [0, 1]

survival_pred = survival_predictors[seed_idx].predict_all_adaptive_floor(MIN_FLOOR, MAX_FLOOR)
collapse_pred = collapse_predictors[seed_idx].predict_all_adaptive_floor(MIN_FLOOR, MAX_FLOOR)

# Interpolate between endpoint models
final = blend_weight * survival_pred + (1 - blend_weight) * collapse_pred

# Post-processing (unchanged from v4)
final = spatial_smooth(final, grid)
final = np.maximum(final, MIN_FLOOR)
final /= final.sum(axis=-1, keepdims=True)  # normalize after floor enforcement
```

No confidence-based safety blend is needed. With `Beta(2,2)` and zero observations, `theta = 0.5`, and the rescaled blend_weight ≈ `(0.5 - 0.04) / (0.40 - 0.04) ≈ 1.28` → clipped to 1.0, meaning the default is the full survival model. This is a reasonable default since 6 of 8 known rounds are survival rounds.

As observations accumulate, theta converges toward the true survival rate and the blend weight adjusts accordingly.

### Component 4: Viewport Selection (Unchanged)

The existing entropy x importance adaptive viewport selection already prioritizes settlement-dense areas (highest entropy, highest scoring weight). This naturally provides the best regime signal alongside the best prediction updates.

No dedicated detection viewports. No `select_regime_detection_viewports`. Every query does double duty.

**Verification note:** The evaluation should measure how many settlement cells are observed after N queries (N=1,2,...,10) to confirm the viewport selector provides sufficient regime signal early.

### Component 5: Cross-Seed Pooling (Unchanged)

Cross-seed pooling applies to both survival and collapse predictors independently. The shared observation counts are maintained per predictor set.

## Pipeline v5 Flow

```
1. Fetch round info, initial grids, budget
2. Build survival + collapse endpoint priors:
   a. Split cached ground truth into survival/collapse training sets
   b. Build feature lookups + terrain baselines per group
   c. Build Markov predictions per regime
   d. Compute mu_surv and mu_coll for blend weight calibration
3. Create BetaRegimeEstimator(alpha=2, beta=2, mu_surv, mu_coll)
4. Create 2 x 5 = 10 BayesianGridPredictors (survival + collapse prior per seed)
5. Allocate all 50 queries across seeds (no detection budget)
6. For each query:
   a. api_simulate -> viewport grid
   b. Update survival_predictor[seed] with observation
   c. Update collapse_predictor[seed] with observation
   d. Update shared BetaRegimeEstimator with observation
   e. Spatial propagation to neighbors (both predictors)
7. Cross-seed pooling (both predictor sets)
8. For each seed:
   blend_weight = regime_estimator.blend_weight()
   pred = blend_weight * survival_pred + (1 - blend_weight) * collapse_pred
   pred = spatial_smooth(pred)
   pred = enforce_floors_and_normalize(pred)
9. Submit all 5 seeds
```

## File Changes

### New files
- `beta_regime.py` — BetaRegimeEstimator class (~80 lines)

### Modified files
- `pipeline.py` — Main orchestrator:
  - Remove DETECTION_QUERIES constant
  - Remove Step 3 (dedicated detection)
  - Add endpoint model training (split seeds, build per-group lookups)
  - Dual predictors per seed
  - Shared regime estimator
  - Blend-weight final prediction with normalization after floors

### Reused from existing files
- `regime_predictor.py`: only `classify_round_regime` (for training data split)
- `feature_predictor.py`: `build_feature_lookup`, `build_terrain_baseline` (for endpoint models)
- `markov_predictor.py`: `MarkovPredictor.predict(regime=...)` (for endpoint priors). Must be fitted with `fit()` and `fit_regime_transitions()` before per-regime predictions are available.

### No longer imported by pipeline
- `detect_regime_from_observations`
- `select_regime_detection_viewports`
- `RegimePredictor` class
- `adjust_prior_to_regime`
- `build_soft_regime_prior`

### Unchanged files
- `bayesian_predictor.py`
- `viewport_planner.py`
- `feature_predictor.py`

### Files that become unused by pipeline
- `regime_adjust.py` (ratio-based adjustment)
- `track_e_regime.py` (GMM approach)

## Evaluation Plan

**Method:** Leave-one-round-out cross-validation across all 8 rounds with simulated viewport queries (using `viewport_masked_eval.py`).

**Metrics:**
- Per-round weighted KL score
- Overall mean score
- Worst-fold score (the metric that matters most — competition ranking depends on worst round)

**Comparisons:**
- v5 (Beta-Binomial dual-prior) vs v4 (binary detection + soft blend)
- v5 vs no-regime baseline (mixed model)
- Ablation: v5 with 50 queries vs v5 with 45 queries (isolate budget recovery impact)
- Ablation: theta convergence speed — settlement cells observed after N=1..10 queries

**Expected outcomes:**
- Harsh survival round (8e839974): +6 to +7 points vs v4 (from ~80 to ~86-87)
- Collapse rounds: no regression (blend_weight converges to ~0.0 quickly)
- Normal survival rounds: no regression (blend_weight converges to ~1.0 quickly)
- +5 queries recovered from detection phase improve prediction quality marginally across all rounds

## Risk Mitigation

**Risk: Future round with non-linear regime (high survival, low expansion)**
- Mitigation: The PCA shows 95.9% variance on one axis across 8 rounds. Even if a future round has minor divergence, the linear interpolation between endpoint models would still be close. With zero observations, blend_weight defaults to 1.0 (survival model) — reasonable since 75% of known rounds are survival.

**Risk: Very few settlement cells visible in early viewports**
- Mitigation: Beta(2,2) prior means theta starts at 0.5. The importance-based viewport selection strongly favors settlement areas. The evaluation plan includes an ablation measuring settlement cell observation rate.

**Risk: Regression on well-classified rounds**
- Mitigation: For clearly survival rounds (theta ~0.42), blend_weight ≈ 1.0 — identical to pure survival model. For clearly collapse rounds (theta ~0.04), blend_weight ≈ 0.0 — identical to pure collapse model. The continuous interpolation only matters for edge cases, where it helps.

**Risk: Observed survival rate overshoots/undershoots due to viewport bias**
- Mitigation: Cross-seed sharing means observations come from 5 different maps, reducing spatial bias. The sqrt-discount on correlated cells within viewports prevents overconfidence.

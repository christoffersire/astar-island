# 0001. Replace Binary Regime Detection with Beta-Binomial Continuous Interpolation

**Date:** 2026-03-20
**Status:** proposed

## Context

Pipeline v4 uses binary regime classification (survival vs collapse) from 5 dedicated detection queries. This approach has three critical failures:

1. **Misclassification on harsh survival rounds.** Round 8e839974 (survival=0.236) gets misclassified as collapse 49% of the time due to stochastic viewport variance. Misclassification costs ~30 points.

2. **Wasted query budget.** 5 of 50 queries (10%) are spent on detection rather than prediction updates.

3. **Wrong abstraction.** PCA analysis shows the 8 observed rounds fall on a single continuous "vitality" axis (PC1 = 95.9% variance). Binary classification forces a discrete boundary on a continuous spectrum.

The mixed model (no regime detection) scores 85.5 on the hardest round, outperforming even the "correct" survival model (79.3), because the harsh round sits between the two regimes.

## Decision

Replace the binary detection phase with a Beta-Binomial continuous regime estimator:

- Maintain a `Beta(alpha, beta)` posterior on the observed survival rate, shared across all 5 seeds.
- Each observed settlement outcome (survived/collapsed) is a Bernoulli trial updating the posterior, with a sqrt-discount for spatially correlated cells within the same viewport.
- Run dual BayesianGridPredictors per seed (survival prior + collapse prior), both receiving all observations.
- Rescale the raw survival-rate estimate theta to a blend weight: `w = (theta - mu_coll) / (mu_surv - mu_coll)`, clipped to [0, 1]. This maps observed survival rate to the correct interpolation position between endpoint models.
- Final prediction: `w * survival_pred + (1-w) * collapse_pred`.
- No dedicated detection queries — every query simultaneously updates the regime estimate and per-cell predictions.

## Consequences

**Easier:**
- Harsh survival rounds get near-optimal predictions (blend_weight ~0.54 instead of binary coin flip)
- 5 extra queries available for prediction (10% budget increase)
- No threshold tuning — the Beta posterior is parameter-free
- Principled uncertainty — starts at survival-model default, converges toward correct blend

**More difficult:**
- 2x BayesianGridPredictors per seed (10 total vs 5) — ~3MB extra memory, negligible
- If future rounds have multi-dimensional regime variation, the 1D theta model would need extension
- Existing regime detection code (`RegimePredictor`, `regime_adjust.py`, `track_e_regime.py`) becomes unused by pipeline
- The blend weight calibration depends on mu_surv and mu_coll from training data — these shift as more rounds are observed

# Astar Island — Strategic Research Prompt (v2)

> Paste this into a fresh Claude session with this project open. This prompt contains resolved design decisions from a systematic grilling session (18 questions, 24 branches). Use it to guide implementation or further investigation.

---

## Context

We are competing in **NM i AI 2026** (Norwegian AI Championship). The "Astar Island" challenge requires predicting **terrain probability distributions** (6 classes) for a **40x40 grid** Norse civilization simulator.

### Scoring
`score = 100 * exp(-3 * weighted_KL)` where weights are proportional to ground truth entropy. High-entropy cells (contested settlements) dominate scoring. Only cells with GT entropy > 0.01 contribute.

### Constraints
- **50 queries/round**, max 15x15 viewport, 5 seeds sharing same initial map and hidden parameters
- **160-minute round window** — useful for within-round cross-validation (see below)
- **Unlimited GCP compute** (CPUs + GPUs available)
- **Free /replay endpoint**: Returns 51-frame full-grid simulations on completed rounds only (403 on active rounds — confirmed). 10K+ replays across 16 rounds, 80-200 per seed. Includes per-settlement metadata: `{population, food, wealth, defense, alive, has_port, owner_id}` per frame.

### Current Performance
- **Rank ~124/347**, best single-round: 85.6
- **Backtest (LOO)**: ~79.5 overall, worst fold ~69 (collapse rounds)
- **Replay ceiling**: 87-89 per-seed (ground truth ≈ average of many replays)
- **Key gap**: 8-10 points between replay ceiling and feature lookup prediction

### Current V9 Pipeline
1. Ridge regression from 7 map features → survival rate estimate
2. Beta-Binomial Bayesian refinement from observations
3. Gaussian-kernel-weighted feature lookup (bandwidth=0.10)
4. Optional Markov replay transitions at fixed 25% blend weight
5. Adaptive Dirichlet observation updates (prior_strength 5-12)
6. Floor (0.005-0.01) + normalize

---

## Resolved Design Decisions

The following decisions were reached through systematic first-principles analysis. Each should be treated as a design constraint for implementation.

### Decision 1: Expand regime from 1D to 2D via PCA on replay-extracted parameters

**Problem:** Projecting all hidden parameters onto a single scalar (survival rate) loses information. Two rounds with identical survival rates can have very different spatial patterns (steady decline vs churn).

**Solution:** Extract 5+ regime dimensions from replay settlement trajectories, PCA to 2D, use anisotropic Gaussian kernel in 2D space.

**Mitigation:** If PCA loadings are unstable (bootstrap), fall back to 1D. If nonlinear structure is visible in the PCA space, use the two most interpretable raw dimensions instead of PCA components.

**Parameters to extract from replays (per round, aggregated across replays):**

| Parameter | How to compute | What it reveals |
|---|---|---|
| Death rate per year | `alive[t]=True → alive[t+1]=False` fraction per frame | Winter severity |
| Population growth rate | `(pop[t+1] - pop[t]) / pop[t]` for alive settlements | Birth rate |
| Food dynamics | Mean food trajectory, winter drops | Food production + winter loss |
| Wealth accumulation (port vs non-port) | Mean wealth increase/year | Trade effectiveness |
| Defense drop frequency | `defense[t+1] < defense[t]` rate | Raid probability |
| Port survival rate | Port settlements survival vs inland | Coastal vulnerability |
| Expansion rate | New settlement positions (frame 50 vs frame 0) | Colonization rate |
| Recolonization rate | Dead settlements replaced nearby | Churn dynamics |

**Key insight:** These ARE the hidden parameters, measured directly. No simulator needed. Frame-by-frame trajectory data (51 frames × 100+ replays) gives thousands of measurements per parameter per round.

**Kernel:** Anisotropic Gaussian in 2D PCA space. Two bandwidth parameters optimized via LOO (8:1 ratio on 16 rounds — safe). `weight = exp(-sum((est_d - train_d)² / bandwidth_d²))`.

### Decision 2: Enrich feature space from 4 to 8 features, build from replays

**Problem:** Current key `(terrain, adj_settlement_bin, adj_forest_bin, coastal)` has ~96 bins. Two cells with identical local neighborhoods but different structural positions (cluster center vs isolated) get identical predictions.

**Solution:** Add 4 features:
- **Settlement cluster size** — BFS connected components. Bin: (1, 2-4, 5-10, 11+)
- **Distance to nearest port** — Bin: (0=is_port, 1-3, 4-8, 9+)
- **Distance to cluster edge** — Bin: (0=edge, 1, 2, 3+)
- **Local settlement density in radius 5** — Bin: (0-2, 3-5, 6-10, 11+)

**Build lookup from replay data, not just ground truth.** Ground truth = 75 seeds = 120K cell observations. Replays = 10K+ simulations = 80M cell observations. The replay-averaged year-50 distribution converges to ground truth. This eliminates sparsity concerns for any feature space size.

**Why not ML models (CatBoost, LSTM, etc.):** Enriched lookup tables with replay data should close most of the gap. ML adds complexity without a clear advantage when the feature space captures the relevant structure and data is abundant. Skip ML unless enriched lookup plateaus.

### Decision 3: Augmented cross-seed pooling for Dirichlet updates (VALIDATED)

**Problem:** Each seed gets ~8 observation queries = ~1800 cells. With prior_strength 5-12, a single one-hot observation barely moves the posterior (60% → 63%). 72% of query budget is spent for ~3 percentage point corrections.

**Empirical validation (2026-03-21):**
- Cross-seed JS divergence = 0.015 (well below 0.05 safety threshold) — pooling is safe
- **Naive pooling (apply averaged obs to all cells sharing a key): HURTS -1.9 pts** — overwrites good priors
- **Augmented pooling (boost only observed cells with 50%-weighted cross-seed obs): HELPS +0.96 pts** — positive in 13/14 rounds

**Solution:** For directly observed cells only, augment observation counts with 50%-weighted cross-seed observations from cells sharing the same feature key. Do NOT apply pooled observations to unobserved cells. ~20-line change to `_adaptive_dirichlet_update`.

### Decision 4: Keep two-phase query approach (EMPIRICALLY VALIDATED — unified loop is WORSE)

**Original hypothesis:** Unified query loop should beat two-phase because every query provides both regime signal and observation signal.

**Empirical result (2026-03-21):** Two-phase approach scores 70.09 vs unified entropy-based 66.35 and unified coverage-based 66.31. **Current approach wins by 3.7 points.**

**Why:** Settlement-targeting viewport selection concentrates observations on the highest-scoring-weight cells (contested settlements). The unified approaches spread queries too thin across low-importance cells (forests, plains far from settlements).

**Solution:** Keep V9's two-phase approach. Regime detection (6-8 queries) then settlement-targeted observation queries. BUT: feed regime detection observations into the Dirichlet update too (don't waste them).

**Regime detection saturation:** Error plateaus at ~6% after 6-8 queries (irreducible stochastic noise). Current V9 adaptive budget (2-10 queries based on confidence) is well-calibrated.

### Decision 5: Confidence-dependent Markov blend weight

**Problem:** Fixed 25% Markov weight ignores the fact that Markov's value depends on regime confidence. Also, V9 uses binary regime for Markov (`collapse if est_surv < 0.15`) despite continuous regime everywhere else.

**Solution:**
- `markov_weight = base_weight + uncertainty_bonus * (1 - confidence)`
- When confidence HIGH: trust lookup (precisely regime-weighted) → lower Markov
- When confidence LOW: trust Markov (transition dynamics are more regime-invariant) → higher Markov
- Use continuous regime weighting for Markov transition aggregation (same 2D kernel as lookup)
- Enrich Markov context key with same 4 new features as lookup
- Optimize `base_weight` and `uncertainty_bonus` via LOO (2 parameters on 16 points)

### Decision 6: Class-aware floors (VALIDATED — biggest single win: +3.57 pts)

**Empirical result (2026-03-21):** Class-aware floors improve score by +3.57 points (64.03 → 67.60), positive in ALL 14 rounds (range +2.23 to +5.25). This is the highest-impact single change found.

**Empirical floors:** `[0.01, 0.005, 0.005, 0.005, 0.005, 0.0]` — mountain cells (class 5) never appear where they weren't initially. Setting mountain floor to 0 saves significant probability mass for correct classes.

**Even simpler:** Just reducing uniform floor from 0.01 to 0.001 gives +3.20 points. But class-aware is better (+3.57).

**Implementation:** One-line change to `enforce_floor` or pass per-class floor array.

### Decision 7: Spatial smoothing — DOES NOT HELP (empirically disproven)

**Empirical result (2026-03-21):** Residual smoothing: -0.06 pts at all sigma values. Direct smoothing: catastrophic (-7 to -34 pts). The +3 points from prior analysis was in a different context (with observation updates, not prior-only).

**Conclusion:** Do not implement spatial smoothing. The prior is already spatially coherent enough.

### Decision 8: 160-minute window usage

**Confirmed:** /replay returns 403 on active rounds — no Monte Carlo samples during live rounds.

**Viable uses:**
1. **Within-round leave-one-query-out cross-validation** — For each query q, predict q's viewport using only the other 49 queries. Compute KL. Use this to tune hyperparameters (bandwidth, Markov weight, prior strength) on the current round's data. ~5 min compute, could add 1-3 points.
2. **Sensitivity analysis** — How fragile is the prediction to regime estimate uncertainty? If fragile, shift toward Markov. ~1 min.
3. **Multi-submission** — Submit safe prediction early, optimize, resubmit if API allows.

### Decision 9: Birth-death simulator shelved

Standalone score: 51.5. Doesn't add value when replay data provides the same information more accurately. The simulator remains available but is deprioritized.

---

## Settlement Metadata — Biggest Untapped Data Source

Every replay contains per-settlement `{population, food, wealth, defense, alive, has_port, owner_id}` across 51 frames. `extract_settlement_trajectories()` exists in `fetch_replays.py` but is **never called by any strategy or component.** This data directly measures hidden parameters (see Decision 1).

**Priority investigation:** Do these parameters vary significantly across rounds and separate rounds more cleanly than survival rate alone?

---

## Research Priority Order (updated with empirical results)

Ranked by **validated_gain x feasibility / risk:**

1. **Class-aware floors** → **+3.57 pts validated**, one-line change, positive all 14 rounds (Decision 6) **IMPLEMENT IMMEDIATELY**
2. **2D regime kernel using settlement trajectory parameters** → 3 independent hidden dimensions discovered, `wealth_port` as 2nd axis (Decision 1, Workstream A)
3. **Augmented cross-seed pooling** → **+0.96 pts validated**, ~20-line change, positive 13/14 rounds (Decision 3, Workstream C)
4. **Confidence-dependent Markov weight** → untested but well-reasoned (Decision 5)
5. **Within-round hyperparameter tuning** → leave-one-query-out CV during 160-min window (Decision 8)

### Deprioritized (empirically disproven or negligible):
- ~~Feature enrichment (8 features)~~ → +0.03, negligible (Workstream B)
- ~~Replay-augmented lookup~~ → -0.13, slightly hurts (Workstream B)
- ~~Spatial smoothing~~ → -0.06, doesn't help (Workstream B)
- ~~Unified query loop~~ → -3.7 pts vs two-phase (Workstream C)
- ~~Owner/faction analysis~~ → dead end, no spatial clustering (Workstream A)

Items 1-3 are the highest-leverage changes. Items 5-6 are quick wins to implement immediately.

---

## Parallel Workstreams (for execution)

### Workstream A: Parameter Extraction (CPU, ~30 min)
- Extract 8 measurements from settlement trajectories across all rounds
- PCA on round-level parameter vectors
- Correlation analysis (which parameters add info beyond survival rate?)
- Faction/owner_id analysis
- Output: `docs/analysis/2026-03-21-parameter-extraction.md`

### Workstream B: Feature Enrichment (CPU, ~1 hour)
- Enriched 8-feature lookup vs current 4-feature
- Replay-augmented lookup vs ground-truth-only
- Prior entropy vs GT entropy correlation
- Spatial smoothing optimization
- Class-aware floors
- Output: `docs/analysis/2026-03-21-feature-enrichment.md`

### Workstream C: Cross-Seed Pooling + Query Optimization (CPU, ~1 hour)
- Cross-seed JS divergence per feature key
- Pooled vs independent Dirichlet update scoring
- Coverage curves (feature-key coverage vs query count)
- Unified query loop vs two-phase comparison
- Regime detection saturation point
- Output: `docs/analysis/2026-03-21-cross-seed-pooling.md`

These are independent and can run in parallel.

---

## Files to Read First

- `CLAUDE.md` — project instructions
- `core/types.py` — terrain types, constants, data structures
- `core/scoring.py` — the scoring function (weighted KL)
- `components/feature_lookup.py` — current feature engineering (4-tuple key, lookup building)
- `components/regime_detection.py` — binary regime detection
- `components/regime_estimator.py` — continuous regime estimation (Ridge + Beta-Binomial)
- `simulation/replay_db.py` — replay data and transition tables
- `fetch_replays.py` — replay fetching + `extract_settlement_trajectories()` (unused but available)
- `components/markov_predictor.py` — Markov transition predictor
- `strategies/v9_continuous.py` — current strategy (being implemented)
- `strategies/v3_plus.py` — previous best live strategy
- `evaluation/backtest.py` — LOO cross-validation framework
- `data/ground_truth/cache.json` — historical ground truth
- `docs/analysis/` — prior analysis results

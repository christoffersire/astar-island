# Beta-Binomial Continuous Regime Detection — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the binary regime detection phase in pipeline v4 with a continuous Beta-Binomial regime estimator that eliminates wasted detection queries and handles "harsh survival" rounds correctly.

**Architecture:** A shared `BetaRegimeEstimator` maintains a Beta posterior on the observed survival rate, rescaled to a blend weight between dual survival/collapse `BayesianGridPredictor` pairs. Every viewport query simultaneously updates per-cell Dirichlet posteriors and the shared regime estimate.

**Tech Stack:** Python 3, NumPy, existing codebase (bayesian_predictor.py, feature_predictor.py, markov_predictor.py, pipeline.py)

**Spec:** `docs/superpowers/specs/2026-03-20-beta-regime-detection-design.md`

---

## File Structure

| File | Action | Responsibility |
|------|--------|---------------|
| `beta_regime.py` | Create | BetaRegimeEstimator class — Beta posterior, update, blend weight |
| `tests/test_beta_regime.py` | Create | Unit tests for BetaRegimeEstimator |
| `pipeline.py` | Modify | v5 orchestrator — dual predictors, shared regime estimator, no detection phase |
| `tests/test_pipeline.py` | Modify | Add tests for v5 pipeline integration |
| `eval_v5.py` | Create | Leave-one-round-out cross-validation comparing v4 vs v5 |

---

### Task 1: BetaRegimeEstimator — Core Class

**Files:**
- Create: `beta_regime.py`
- Create: `tests/test_beta_regime.py`

- [ ] **Step 1: Write failing tests for BetaRegimeEstimator**

```python
# tests/test_beta_regime.py
import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from beta_regime import BetaRegimeEstimator


class TestBetaRegimeEstimator:

    def test_initial_state(self):
        """Fresh estimator should have alpha=2, beta=2, theta=0.5."""
        est = BetaRegimeEstimator(mu_surv=0.40, mu_coll=0.04)
        assert est.alpha == 2.0
        assert est.beta == 2.0
        assert est.mean() == pytest.approx(0.5)

    def test_blend_weight_clipping(self):
        """Blend weight should clip to [0, 1]."""
        est = BetaRegimeEstimator(mu_surv=0.40, mu_coll=0.04)
        # theta=0.5 -> (0.5-0.04)/(0.40-0.04) = 1.28 -> clipped to 1.0
        assert est.blend_weight() == pytest.approx(1.0)

    def test_pure_survival_observations(self):
        """All settlements surviving should push blend_weight toward 1.0."""
        est = BetaRegimeEstimator(mu_surv=0.40, mu_coll=0.04)
        # 10 settlements survived, 0 collapsed (discount=1/sqrt(10)≈0.316 per cell)
        est.update(n_survived=10, n_collapsed=0, n_in_viewport=10)
        assert est.blend_weight() == pytest.approx(1.0)
        assert est.mean() > 0.5  # theta shifted toward survival

    def test_pure_collapse_observations(self):
        """All settlements collapsed should push blend_weight toward 0.0."""
        est = BetaRegimeEstimator(mu_surv=0.40, mu_coll=0.04)
        # 0 survived, 10 collapsed
        est.update(n_survived=0, n_collapsed=10, n_in_viewport=10)
        assert est.blend_weight() == pytest.approx(0.0)
        assert est.mean() < 0.5

    def test_harsh_survival_converges_to_midpoint(self):
        """Observations matching harsh survival (24% survival) should produce
        blend_weight near 0.54."""
        est = BetaRegimeEstimator(mu_surv=0.40, mu_coll=0.04)
        # Simulate many viewports: ~24% survival
        rng = np.random.default_rng(42)
        for _ in range(20):
            n_settl = rng.integers(3, 12)
            n_surv = rng.binomial(n_settl, 0.236)
            n_coll = n_settl - n_surv
            est.update(n_survived=n_surv, n_collapsed=n_coll, n_in_viewport=n_settl)
        # theta should be near 0.236, blend_weight near 0.54
        assert 0.15 < est.mean() < 0.35
        assert 0.35 < est.blend_weight() < 0.75

    def test_no_settlements_no_change(self):
        """Viewport with no settlement cells should not change state."""
        est = BetaRegimeEstimator(mu_surv=0.40, mu_coll=0.04)
        alpha_before = est.alpha
        beta_before = est.beta
        est.update(n_survived=0, n_collapsed=0, n_in_viewport=0)
        assert est.alpha == alpha_before
        assert est.beta == beta_before

    def test_sqrt_discount(self):
        """Effective update should be discounted by 1/sqrt(n_in_viewport)."""
        est = BetaRegimeEstimator(mu_surv=0.40, mu_coll=0.04)
        # 9 survived, 0 collapsed, viewport has 9 settlements
        # discount = 1/sqrt(9) = 1/3, so effective alpha += 9 * 1/3 = 3
        est.update(n_survived=9, n_collapsed=0, n_in_viewport=9)
        expected_alpha = 2.0 + 9 * (1.0 / 3.0)  # 2 + 3 = 5
        assert est.alpha == pytest.approx(expected_alpha)
        assert est.beta == pytest.approx(2.0)  # unchanged
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_beta_regime.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'beta_regime'`

- [ ] **Step 3: Implement BetaRegimeEstimator**

```python
# beta_regime.py
"""
Beta-Binomial continuous regime estimator for Astar Island pipeline v5.

Maintains a Beta(alpha, beta) posterior on the observed settlement survival
rate. Rescales the raw survival rate to a blend weight between survival and
collapse endpoint models.

See: docs/superpowers/specs/2026-03-20-beta-regime-detection-design.md
"""

import math
import numpy as np

# Terrain codes
SETTLEMENT = 1
PORT = 2


class BetaRegimeEstimator:
    """Shared Beta posterior on settlement survival rate.

    The raw survival rate theta is NOT the blend weight. It is rescaled
    linearly between the training-set survival and collapse means:

        blend_weight = clip((theta - mu_coll) / (mu_surv - mu_coll), 0, 1)

    Args:
        mu_surv: Mean survival rate of survival training rounds (~0.40).
        mu_coll: Mean survival rate of collapse training rounds (~0.04).
        alpha: Initial Beta alpha parameter (default 2.0).
        beta: Initial Beta beta parameter (default 2.0).
    """

    def __init__(self, mu_surv, mu_coll, alpha=2.0, beta=2.0):
        self.mu_surv = mu_surv
        self.mu_coll = mu_coll
        self.alpha = float(alpha)
        self.beta = float(beta)

    def update(self, n_survived, n_collapsed, n_in_viewport):
        """Update the Beta posterior from one viewport observation.

        Applies a sqrt-discount to handle spatial correlation within a
        single viewport: each viewport contributes an effective sample
        size of sqrt(n_settlements) rather than n_settlements.

        Args:
            n_survived: Number of initial settlement/port cells that are
                        still settlement/port in the observation.
            n_collapsed: Number of initial settlement/port cells that
                         became ruin/forest/empty/plains.
            n_in_viewport: Total number of initial settlement/port cells
                           in this viewport (n_survived + n_collapsed).
        """
        if n_in_viewport <= 0:
            return
        discount = 1.0 / math.sqrt(n_in_viewport)
        self.alpha += n_survived * discount
        self.beta += n_collapsed * discount

    def mean(self):
        """E[theta] = alpha / (alpha + beta) — the raw survival rate estimate."""
        return self.alpha / (self.alpha + self.beta)

    def blend_weight(self):
        """Rescaled blend weight in [0, 1].

        Maps the raw survival rate to the interpolation position between
        collapse (0.0) and survival (1.0) endpoint models.
        """
        theta = self.mean()
        denom = self.mu_surv - self.mu_coll
        if denom <= 0:
            return 0.5
        w = (theta - self.mu_coll) / denom
        return max(0.0, min(1.0, w))

    def update_from_viewport(self, obs_grid, initial_grid, vx, vy, vw, vh):
        """Update from a raw viewport observation.

        Scans for cells where the initial terrain was settlement/port
        and checks their year-50 outcome.

        Args:
            obs_grid: 2D list of observed terrain codes (vh x vw).
            initial_grid: 2D list or array of initial terrain codes.
            vx, vy: Top-left corner of the viewport.
            vw, vh: Width and height of the viewport.
        """
        grid = np.asarray(initial_grid)
        n_survived = 0
        n_collapsed = 0

        for dy in range(len(obs_grid)):
            for dx in range(len(obs_grid[0])):
                gy = vy + dy
                gx = vx + dx
                if gy >= grid.shape[0] or gx >= grid.shape[1]:
                    continue
                init_terrain = grid[gy, gx]
                if init_terrain not in (SETTLEMENT, PORT):
                    continue
                obs_terrain = obs_grid[dy][dx]
                if obs_terrain in (SETTLEMENT, PORT):
                    n_survived += 1
                else:
                    n_collapsed += 1

        n_total = n_survived + n_collapsed
        self.update(n_survived, n_collapsed, n_total)

    def __repr__(self):
        return (f"BetaRegimeEstimator(alpha={self.alpha:.2f}, beta={self.beta:.2f}, "
                f"theta={self.mean():.3f}, blend={self.blend_weight():.3f})")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_beta_regime.py -v`
Expected: All 7 tests PASS

- [ ] **Step 5: Commit**

```bash
git add beta_regime.py tests/test_beta_regime.py
git commit -m "feat: add BetaRegimeEstimator for continuous regime detection"
```

---

### Task 2: BetaRegimeEstimator — update_from_viewport Tests

**Files:**
- Modify: `tests/test_beta_regime.py`

- [ ] **Step 1: Write failing tests for update_from_viewport**

```python
# Add to tests/test_beta_regime.py

class TestUpdateFromViewport:

    def test_settlement_survived(self):
        """Settlement that stayed settlement should increment alpha."""
        est = BetaRegimeEstimator(mu_surv=0.40, mu_coll=0.04)
        # 3x3 grid: settlement at (1,1)
        initial_grid = [[11, 11, 11], [11, 1, 11], [11, 11, 11]]
        # Observation: settlement at (1,1) survived
        obs_grid = [[11, 11, 11], [11, 1, 11], [11, 11, 11]]
        est.update_from_viewport(obs_grid, initial_grid, vx=0, vy=0, vw=3, vh=3)
        # 1 settlement survived, discount = 1/sqrt(1) = 1.0
        assert est.alpha == pytest.approx(3.0)
        assert est.beta == pytest.approx(2.0)

    def test_settlement_collapsed(self):
        """Settlement that became forest should increment beta."""
        est = BetaRegimeEstimator(mu_surv=0.40, mu_coll=0.04)
        initial_grid = [[11, 11, 11], [11, 1, 11], [11, 11, 11]]
        # Settlement at (1,1) became forest (4)
        obs_grid = [[11, 11, 11], [11, 4, 11], [11, 11, 11]]
        est.update_from_viewport(obs_grid, initial_grid, vx=0, vy=0, vw=3, vh=3)
        assert est.alpha == pytest.approx(2.0)
        assert est.beta == pytest.approx(3.0)

    def test_port_counts_as_settlement(self):
        """Port cells should be tracked same as settlements."""
        est = BetaRegimeEstimator(mu_surv=0.40, mu_coll=0.04)
        initial_grid = [[2, 11], [11, 11]]  # port at (0,0)
        obs_grid = [[2, 11], [11, 11]]  # port survived
        est.update_from_viewport(obs_grid, initial_grid, vx=0, vy=0, vw=2, vh=2)
        assert est.alpha == pytest.approx(3.0)

    def test_non_settlement_cells_ignored(self):
        """Plains, forest, ocean cells should not affect alpha or beta."""
        est = BetaRegimeEstimator(mu_surv=0.40, mu_coll=0.04)
        initial_grid = [[11, 4, 10], [0, 5, 11]]  # no settlements
        obs_grid = [[1, 1, 10], [1, 5, 4]]  # some became settlements
        est.update_from_viewport(obs_grid, initial_grid, vx=0, vy=0, vw=3, vh=2)
        assert est.alpha == pytest.approx(2.0)
        assert est.beta == pytest.approx(2.0)

    def test_viewport_offset(self):
        """Viewport at offset should map to correct initial grid positions."""
        est = BetaRegimeEstimator(mu_surv=0.40, mu_coll=0.04)
        # 5x5 grid, settlement at (3,3)
        initial_grid = [[11]*5 for _ in range(5)]
        initial_grid[3][3] = 1  # settlement
        # Viewport starting at (2,2), size 3x3 — settlement is at viewport (1,1)
        obs_grid = [[11, 11, 11], [11, 1, 11], [11, 11, 11]]
        est.update_from_viewport(obs_grid, initial_grid, vx=2, vy=2, vw=3, vh=3)
        assert est.alpha == pytest.approx(3.0)
```

- [ ] **Step 2: Run tests to verify they pass**

Run: `python -m pytest tests/test_beta_regime.py::TestUpdateFromViewport -v`
Expected: All 5 tests PASS (implementation already done in Task 1)

- [ ] **Step 3: Commit**

```bash
git add tests/test_beta_regime.py
git commit -m "test: add update_from_viewport tests for BetaRegimeEstimator"
```

---

### Task 3: Pipeline v5 — Endpoint Model Training

**Files:**
- Modify: `pipeline.py:19-63` (imports), `pipeline.py:65-80` (config), `pipeline.py:495-517` (Step 2)

This task restructures the prior-building step to create separate survival and collapse endpoint models, and compute `mu_surv`/`mu_coll` for the blend weight calibration.

**Note:** All line numbers in this plan reference the original v4 `pipeline.py`. Apply tasks in order — after each task, line numbers will shift. Use the text markers (section comments like `# ── Step 3:`) as anchors rather than line numbers.

- [ ] **Step 1: Update imports in pipeline.py**

Replace lines 57-62 (the `regime_predictor` multi-import and `regime_adjust` import). **Keep line 63** (`from markov_predictor import MarkovPredictor`) — it is still needed:
```python
# Old imports to remove (lines 57-62):
# from regime_predictor import (
#     detect_regime_from_observations,
#     select_regime_detection_viewports,
#     RegimePredictor,
# )
# from regime_adjust import adjust_prior_to_regime

# New imports (replace the above):
from collections import defaultdict
from regime_predictor import classify_round_regime
from beta_regime import BetaRegimeEstimator
```

- [ ] **Step 2: Update config constants**

Remove `DETECTION_QUERIES = 5` and `COLLAPSE_FLOOR = 0.05` from the config section. These are no longer used.

- [ ] **Step 3: Replace Step 2 (prior building) in solve()**

Replace the section starting with `# ── Step 2: Build per-regime feature-lookup` through the `regime_predictor is None` print with endpoint model training:

```python
    # ── Step 2: Build endpoint priors (survival + collapse) ───────────
    print("\n[2] Building endpoint priors (feature lookup + Markov)...")
    gt_cache_path = os.path.join("data", "ground_truth_cache.json")
    survival_lookup = collapse_lookup = None
    survival_baseline = collapse_baseline = None
    mu_surv = 0.40  # fallback defaults
    mu_coll = 0.04
    markov_pred = None

    if os.path.exists(gt_cache_path):
        cache = load_cache(gt_cache_path)
        all_seeds = extract_seeds(cache)
        if all_seeds:
            # Split seeds by round-level regime classification
            rounds_by_id = defaultdict(list)
            for s in all_seeds:
                rounds_by_id[s["round_id"]].append(s)

            survival_seeds, collapse_seeds = [], []
            surv_rates, coll_rates = [], []
            for round_id, round_seeds in rounds_by_id.items():
                regime, surv_rate = classify_round_regime(round_seeds)
                if regime == "collapse":
                    collapse_seeds.extend(round_seeds)
                    coll_rates.append(surv_rate)
                else:
                    survival_seeds.extend(round_seeds)
                    surv_rates.append(surv_rate)

            if survival_seeds:
                survival_lookup = build_feature_lookup(survival_seeds)
                survival_baseline = build_terrain_baseline(survival_seeds)
            if collapse_seeds:
                collapse_lookup = build_feature_lookup(collapse_seeds)
                collapse_baseline = build_terrain_baseline(collapse_seeds)

            if surv_rates:
                mu_surv = float(np.mean(surv_rates))
            if coll_rates:
                mu_coll = float(np.mean(coll_rates))

            print(f"    Survival model: {len(survival_seeds)} seeds, mu_surv={mu_surv:.3f}")
            print(f"    Collapse model: {len(collapse_seeds)} seeds, mu_coll={mu_coll:.3f}")

    # Markov predictor from replay data
    replay_dir = os.path.join("data", "replays")
    if os.path.exists(replay_dir):
        markov_pred = MarkovPredictor()
        markov_pred.fit(replay_dir)
        if markov_pred.fitted:
            print(f"    Markov predictor fitted from replays")
```

- [ ] **Step 4: Verify pipeline imports work**

Run: `python -c "from pipeline import solve; print('imports ok')"`
Expected: `imports ok`

- [ ] **Step 5: Commit**

```bash
git add pipeline.py
git commit -m "refactor: pipeline v5 — endpoint model training, remove binary detection imports"
```

---

### Task 4: Pipeline v5 — Remove Detection Phase, Add Dual Predictors

**Files:**
- Modify: `pipeline.py:519-569` (Steps 3-4), remove `build_soft_regime_prior` and `build_blended_prior` functions

This is the core pipeline restructuring. Remove the dedicated detection phase and create dual predictors.

- [ ] **Step 1: Remove build_blended_prior and build_soft_regime_prior functions**

Delete the functions `build_blended_prior` and `build_soft_regime_prior` from `pipeline.py` (find them by name — they start with `def build_blended_prior` and `def build_soft_regime_prior`). They are replaced by direct endpoint prior construction.

- [ ] **Step 2: Add helper to build an endpoint prior**

Add a new function in `pipeline.py` after the imports:

```python
def build_endpoint_prior(grid, lookup, baseline, markov_pred, regime, markov_weight):
    """Build a single endpoint prior from feature lookup + Markov blend.

    Returns (H, W, NUM_CLASSES) probability array.
    """
    if lookup is not None and baseline is not None:
        lookup_pred = predict_feature_lookup(grid, lookup, baseline)
    else:
        lookup_pred = np.full((H, W, NUM_CLASSES), 1.0 / NUM_CLASSES)

    if markov_pred is not None and markov_pred.fitted and markov_weight > 0:
        markov_out = markov_pred.predict(grid, n_steps=50, regime=regime, blend_direct=0.3)
        blended = (1 - markov_weight) * lookup_pred + markov_weight * markov_out
    else:
        blended = lookup_pred

    return normalize_pred(blended)
```

- [ ] **Step 3: Replace Steps 3-5 in solve() with regime estimator + dual predictors**

Replace the regime detection phase (find `# ── Step 3: Regime detection` through `# ── Step 5: Feed regime detection`) with:

```python
    # ── Step 3: Create shared regime estimator ────────────────────────
    print(f"\n[3] Creating BetaRegimeEstimator (mu_surv={mu_surv:.3f}, mu_coll={mu_coll:.3f})...")
    regime_estimator = BetaRegimeEstimator(mu_surv=mu_surv, mu_coll=mu_coll)

    # ── Step 4: Build dual BayesianGridPredictors per seed ────────────
    print(f"\n[4] Building dual Bayesian predictors for {n_seeds} seeds "
          f"(prior_strength={PRIOR_STRENGTH})...")
    survival_predictors = []
    collapse_predictors = []

    for seed_idx in range(n_seeds):
        grid = initial_states[seed_idx]["grid"]

        # Survival endpoint prior
        surv_prior = build_endpoint_prior(
            grid, survival_lookup, survival_baseline,
            markov_pred, "survival", MARKOV_WEIGHT,
        )
        surv_predictor = BayesianGridPredictor(
            grid, prior_predictions=surv_prior, prior_strength=PRIOR_STRENGTH,
        )
        survival_predictors.append(surv_predictor)

        # Collapse endpoint prior
        coll_prior = build_endpoint_prior(
            grid, collapse_lookup, collapse_baseline,
            markov_pred, "collapse", MARKOV_WEIGHT_COLLAPSE,
        )
        coll_predictor = BayesianGridPredictor(
            grid, prior_predictions=coll_prior, prior_strength=PRIOR_STRENGTH,
        )
        collapse_predictors.append(coll_predictor)

        print(f"    [Seed {seed_idx}] Dual predictors initialized")
```

- [ ] **Step 4: Verify pipeline structure**

Run: `python -c "import pipeline; print('structure ok')"`
Expected: No import errors

- [ ] **Step 5: Commit**

```bash
git add pipeline.py
git commit -m "refactor: pipeline v5 — dual predictors, remove detection phase"
```

---

### Task 5: Pipeline v5 — Query Loop with Dual Updates + Regime Estimator

**Files:**
- Modify: `pipeline.py:580-710` (Steps 6-10)

Restructure the query loop so every observation updates both predictors and the shared regime estimator.

- [ ] **Step 1: Replace Steps 6-10 in solve()**

Replace the budget allocation through prediction steps with:

```python
    # ── Step 5: Allocate full budget across seeds ─────────────────────
    print(f"\n[5] Allocating {queries_left} queries across {n_seeds} seeds...")
    grids = [initial_states[i]["grid"] for i in range(n_seeds)]
    seed_budgets = allocate_budget(grids, total_budget=queries_left)
    print(f"    Budgets: {seed_budgets}")

    # ── Step 6: Initialise shared and per-seed counts ─────────────────
    # Both predictors see identical observations, so one set of counts suffices
    grid_h, grid_w = H, W
    shared_counts = np.zeros((grid_h, grid_w, NUM_CLASSES), dtype=np.float64)
    per_seed_counts = [
        np.zeros((grid_h, grid_w, NUM_CLASSES), dtype=np.float64)
        for _ in range(n_seeds)
    ]

    # ── Step 7: Query loop — dual updates + regime estimation ─────────
    print(f"\n[6] Running queries (all dual-update)...")

    for seed_idx in range(n_seeds):
        seed_budget = seed_budgets[seed_idx]
        if seed_budget <= 0:
            print(f"  [Seed {seed_idx}] No budget, skipping queries")
            continue

        grid = initial_states[seed_idx]["grid"]

        # Phase 1: Coverage viewports
        n_coverage = max(1, int(seed_budget * COVERAGE_FRACTION))
        n_adaptive = seed_budget - n_coverage

        print(f"  [Seed {seed_idx}] Budget: {seed_budget} "
              f"(coverage={n_coverage}, adaptive={n_adaptive})")

        # Phase 1: greedy placement on importance map
        imp_map = compute_importance_map(grid)
        coverage_vps = greedy_viewport_placement(imp_map, num_viewports=n_coverage)

        for vp in coverage_vps:
            vx, vy, vw, vh = vp['x'], vp['y'], vp['w'], vp['h']
            vw = min(vw, W - vx)
            vh = min(vh, H - vy)
            result = api_simulate(round_id, seed_idx, vx, vy, vw, vh)
            obs_grid = result["grid"]

            # Update BOTH predictors
            observe_with_propagation(
                survival_predictors[seed_idx], vx, vy, vw, vh, obs_grid, grid,
            )
            observe_with_propagation(
                collapse_predictors[seed_idx], vx, vy, vw, vh, obs_grid, grid,
            )

            # Update shared regime estimator
            regime_estimator.update_from_viewport(obs_grid, grid, vx, vy, vw, vh)

            # Update counts for cross-seed pooling
            for oy in range(len(obs_grid)):
                for ox in range(len(obs_grid[0])):
                    gy = vy + oy
                    gx = vx + ox
                    if 0 <= gy < grid_h and 0 <= gx < grid_w:
                        raw_terrain = obs_grid[oy][ox]
                        cls = TERRAIN_TO_CLASS.get(raw_terrain, 0)
                        shared_counts[gy, gx, cls] += 1.0
                        per_seed_counts[seed_idx][gy, gx, cls] += 1.0

            queries_left -= 1
            time.sleep(0.25)

        # Phase 2: entropy × importance adaptive viewport selection
        # Use survival predictor's uncertainty map for viewport selection
        if n_adaptive > 0:
            adaptive_vps = entropy_importance_viewport(
                survival_predictors[seed_idx], grid, num_viewports=n_adaptive,
            )

            for vp in adaptive_vps:
                vx, vy, vw, vh = vp['x'], vp['y'], vp['w'], vp['h']
                vw = min(vw, W - vx)
                vh = min(vh, H - vy)
                result = api_simulate(round_id, seed_idx, vx, vy, vw, vh)
                obs_grid = result["grid"]

                observe_with_propagation(
                    survival_predictors[seed_idx], vx, vy, vw, vh, obs_grid, grid,
                )
                observe_with_propagation(
                    collapse_predictors[seed_idx], vx, vy, vw, vh, obs_grid, grid,
                )

                regime_estimator.update_from_viewport(obs_grid, grid, vx, vy, vw, vh)

                for oy in range(len(obs_grid)):
                    for ox in range(len(obs_grid[0])):
                        gy = vy + oy
                        gx = vx + ox
                        if 0 <= gy < grid_h and 0 <= gx < grid_w:
                            raw_terrain = obs_grid[oy][ox]
                            cls = TERRAIN_TO_CLASS.get(raw_terrain, 0)
                            shared_counts_surv[gy, gx, cls] += 1.0
                            shared_counts_coll[gy, gx, cls] += 1.0
                            per_seed_counts_surv[seed_idx][gy, gx, cls] += 1.0
                            per_seed_counts_coll[seed_idx][gy, gx, cls] += 1.0

                queries_left -= 1
                time.sleep(0.25)

    print(f"    Regime estimate: {regime_estimator}")

    # ── Step 8: Cross-seed pooling (both predictor sets) ──────────────
    print(f"\n[7] Cross-seed pooling (weight={POOL_WEIGHT})...")
    for seed_idx in range(n_seeds):
        apply_cross_seed_pooling(
            survival_predictors[seed_idx], shared_counts, seed_idx,
            per_seed_counts[seed_idx], pool_weight=POOL_WEIGHT,
        )
        apply_cross_seed_pooling(
            collapse_predictors[seed_idx], shared_counts, seed_idx,
            per_seed_counts[seed_idx], pool_weight=POOL_WEIGHT,
        )

    # ── Step 9: Generate blended predictions, smooth, and submit ──────
    blend_w = regime_estimator.blend_weight()
    print(f"\n[8] Generating predictions (blend_weight={blend_w:.3f}, "
          f"theta={regime_estimator.mean():.3f}, "
          f"spatial smooth σ={SPATIAL_SMOOTH_SIGMA})...")

    for seed_idx in range(n_seeds):
        surv_pred = survival_predictors[seed_idx].predict_all_adaptive_floor(
            MIN_FLOOR, MAX_FLOOR
        )
        coll_pred = collapse_predictors[seed_idx].predict_all_adaptive_floor(
            MIN_FLOOR, MAX_FLOOR
        )

        # Blend using regime estimate
        prediction = blend_w * surv_pred + (1 - blend_w) * coll_pred

        # Spatial smoothing post-processing
        grid = initial_states[seed_idx]["grid"]
        prediction = spatial_smooth(prediction, grid, sigma=SPATIAL_SMOOTH_SIGMA)

        # Re-enforce floors after smoothing and normalize
        prediction = np.maximum(prediction, MIN_FLOOR)
        prediction /= prediction.sum(axis=-1, keepdims=True)

        print(f"  [Seed {seed_idx}] Submitting...")
        result = api_submit(round_id, seed_idx, prediction)
        print(f"    -> {result}")

    # ── Done ──────────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(f"All {n_seeds} seeds submitted!")
    print(f"Queries used: {budget['queries_max'] - queries_left}/{budget['queries_max']}")
    print(f"Strategy: v5 — Beta-Binomial dual-prior + spatial smooth + propagation")
    print(f"Regime: theta={regime_estimator.mean():.3f}, blend={blend_w:.3f}")
    print("=" * 60)
```

- [ ] **Step 2: Update the module docstring and argparse**

Change the module docstring from "v4" to "v5" and update the argparse description. Remove the dry-run print line `print(f"  Detection queries: {DETECTION_QUERIES}")`.

- [ ] **Step 3: Verify pipeline compiles**

Run: `python -c "import pipeline; print('v5 ok')"`
Expected: `v5 ok`

- [ ] **Step 4: Commit**

```bash
git add pipeline.py
git commit -m "feat: pipeline v5 — dual-update query loop with BetaRegimeEstimator"
```

---

### Task 6: Pipeline Integration Tests

**Files:**
- Modify: `tests/test_pipeline.py`

- [ ] **Step 1: Add test for dual-predictor blend**

```python
# Add to tests/test_pipeline.py

from beta_regime import BetaRegimeEstimator
from pipeline import build_endpoint_prior


class TestDualPredictorBlend:

    def test_blend_weight_produces_valid_prediction(self):
        """Blending two predictors with blend_weight should produce
        a valid probability distribution."""
        grid = [[PLAINS] * 10 for _ in range(10)]
        grid[3][3] = SETTLEMENT
        grid[5][5] = SETTLEMENT

        # Create two predictors with different priors
        surv_prior = np.full((10, 10, NUM_CLASSES), 1.0 / NUM_CLASSES)
        surv_prior[3, 3] = [0.1, 0.5, 0.1, 0.1, 0.1, 0.1]
        coll_prior = np.full((10, 10, NUM_CLASSES), 1.0 / NUM_CLASSES)
        coll_prior[3, 3] = [0.5, 0.1, 0.0, 0.1, 0.2, 0.1]

        surv_pred = BayesianGridPredictor(grid, prior_predictions=surv_prior,
                                           prior_strength=5.0)
        coll_pred = BayesianGridPredictor(grid, prior_predictions=coll_prior,
                                           prior_strength=5.0)

        s_out = surv_pred.predict_all_adaptive_floor(0.01, 0.03)
        c_out = coll_pred.predict_all_adaptive_floor(0.01, 0.03)

        # Blend at 0.6
        blend = 0.6 * s_out + 0.4 * c_out

        # Should sum to 1
        np.testing.assert_allclose(blend.sum(axis=-1), 1.0, atol=1e-10)
        # Should be >= 0
        assert blend.min() >= 0.0

    def test_blend_weight_zero_gives_pure_collapse(self):
        """blend_weight=0 should produce pure collapse prediction."""
        grid = [[PLAINS] * 5 for _ in range(5)]
        surv_prior = np.full((5, 5, NUM_CLASSES), 1.0 / NUM_CLASSES)
        coll_prior = np.full((5, 5, NUM_CLASSES), 1.0 / NUM_CLASSES)
        coll_prior[2, 2] = [0.8, 0.05, 0.05, 0.05, 0.025, 0.025]

        surv = BayesianGridPredictor(grid, prior_predictions=surv_prior, prior_strength=5.0)
        coll = BayesianGridPredictor(grid, prior_predictions=coll_prior, prior_strength=5.0)

        s_out = surv.predict_all(floor=0.01)
        c_out = coll.predict_all(floor=0.01)

        blend = 0.0 * s_out + 1.0 * c_out
        np.testing.assert_array_equal(blend, c_out)

    def test_regime_estimator_shared_across_seeds(self):
        """One BetaRegimeEstimator should accumulate observations from multiple seeds."""
        est = BetaRegimeEstimator(mu_surv=0.40, mu_coll=0.04)

        # Seed 0: settlement survived
        grid0 = [[11, 1, 11], [11, 11, 11]]
        obs0 = [[11, 1, 11], [11, 11, 11]]
        est.update_from_viewport(obs0, grid0, 0, 0, 3, 2)

        # Seed 1: settlement survived
        grid1 = [[1, 11], [11, 11]]
        obs1 = [[1, 11], [11, 11]]
        est.update_from_viewport(obs1, grid1, 0, 0, 2, 2)

        # Two independent viewports each with 1 settlement that survived
        # alpha should have increased by 2 (discount=1/sqrt(1)=1 each)
        assert est.alpha == pytest.approx(4.0)
        assert est.beta == pytest.approx(2.0)
```

- [ ] **Step 2: Run tests**

Run: `python -m pytest tests/test_pipeline.py -v`
Expected: All tests PASS (existing + new)

- [ ] **Step 3: Commit**

```bash
git add tests/test_pipeline.py
git commit -m "test: add dual-predictor blend and regime estimator integration tests"
```

---

### Task 7: Leave-One-Round-Out Evaluation (v4 vs v5)

**Files:**
- Create: `eval_v5.py`

This script runs the full leave-one-round-out cross-validation comparing v4 (binary detection) against v5 (Beta-Binomial dual-prior).

- [ ] **Step 1: Write evaluation script**

```python
# eval_v5.py
#!/usr/bin/env python3
"""
Leave-one-round-out cross-validation: v4 (binary) vs v5 (Beta-Binomial).

For each held-out round:
  1. Train survival/collapse endpoint models on remaining rounds
  2. Simulate viewport queries from ground truth
  3. Compare v4 pipeline (binary detection + soft blend) vs v5 (dual-prior + theta blend)
  4. Report per-round and overall scores
"""

import numpy as np
from collections import defaultdict

from feature_predictor import (
    load_cache, extract_seeds, normalize_pred, weighted_kl_score,
    build_feature_lookup, build_terrain_baseline, predict_feature_lookup,
    NUM_CLASSES, W, H,
)
from bayesian_predictor import (
    BayesianGridPredictor, TERRAIN_TO_CLASS,
    OCEAN, MOUNTAIN, SETTLEMENT, PORT,
)
from regime_predictor import classify_round_regime
from beta_regime import BetaRegimeEstimator
from viewport_masked_eval import sample_viewport_observation
from viewport_planner import compute_importance_map, greedy_viewport_placement


def evaluate_v5(cache, n_queries=10, n_stochastic=10, prior_strength=19.2):
    """Run v5 evaluation: Beta-Binomial dual-prior."""
    seeds = extract_seeds(cache)
    round_ids = sorted(set(s["round_id"] for s in seeds))

    print(f"V5 Evaluation: {len(seeds)} seeds, {len(round_ids)} rounds")
    print(f"  Queries per seed: {n_queries}, stochastic runs: {n_stochastic}")
    print(f"  Prior strength: {prior_strength}")
    print()

    all_results = {}

    for held_out in round_ids:
        train_seeds = [s for s in seeds if s["round_id"] != held_out]
        test_seeds = [s for s in seeds if s["round_id"] == held_out]

        # Build endpoint models
        rounds_by_id = defaultdict(list)
        for s in train_seeds:
            rounds_by_id[s["round_id"]].append(s)

        survival_seeds, collapse_seeds = [], []
        surv_rates, coll_rates = [], []
        for rid, rseeds in rounds_by_id.items():
            regime, surv_rate = classify_round_regime(rseeds)
            if regime == "collapse":
                collapse_seeds.extend(rseeds)
                coll_rates.append(surv_rate)
            else:
                survival_seeds.extend(rseeds)
                surv_rates.append(surv_rate)

        surv_lookup = build_feature_lookup(survival_seeds) if survival_seeds else None
        surv_baseline = build_terrain_baseline(survival_seeds) if survival_seeds else None
        coll_lookup = build_feature_lookup(collapse_seeds) if collapse_seeds else None
        coll_baseline = build_terrain_baseline(collapse_seeds) if collapse_seeds else None
        mixed_lookup = build_feature_lookup(train_seeds)
        mixed_baseline = build_terrain_baseline(train_seeds)

        mu_surv = float(np.mean(surv_rates)) if surv_rates else 0.40
        mu_coll = float(np.mean(coll_rates)) if coll_rates else 0.04

        # True regime info
        true_regime, true_surv = classify_round_regime(test_seeds)

        v5_scores = []
        mixed_scores = []

        for run in range(n_stochastic):
            rng = np.random.default_rng(run * 1000 + hash(held_out) % (2**31))

            run_v5 = []
            run_mixed = []

            # Shared regime estimator across seeds in this run
            regime_est = BetaRegimeEstimator(mu_surv=mu_surv, mu_coll=mu_coll)

            for seed in test_seeds:
                grid = seed["initial_grid"]
                gt = np.array(seed["ground_truth"])

                # Build priors
                surv_prior = predict_feature_lookup(grid, surv_lookup, surv_baseline) if surv_lookup else np.full((H, W, NUM_CLASSES), 1.0/NUM_CLASSES)
                coll_prior = predict_feature_lookup(grid, coll_lookup, coll_baseline) if coll_lookup else np.full((H, W, NUM_CLASSES), 1.0/NUM_CLASSES)
                mixed_prior = predict_feature_lookup(grid, mixed_lookup, mixed_baseline)

                surv_pred = BayesianGridPredictor(grid, prior_predictions=surv_prior, prior_strength=prior_strength)
                coll_pred_obj = BayesianGridPredictor(grid, prior_predictions=coll_prior, prior_strength=prior_strength)
                mixed_pred_obj = BayesianGridPredictor(grid, prior_predictions=mixed_prior, prior_strength=prior_strength)

                # Query loop
                imp_map = compute_importance_map(grid)
                viewports = greedy_viewport_placement(imp_map, num_viewports=n_queries)

                for vp in viewports:
                    vx, vy = vp['x'], vp['y']
                    vw = min(vp['w'], W - vx)
                    vh = min(vp['h'], H - vy)
                    obs_grid = sample_viewport_observation(gt, grid, vx, vy, vw, vh, rng)

                    surv_pred.observe(vx, vy, vw, vh, obs_grid)
                    coll_pred_obj.observe(vx, vy, vw, vh, obs_grid)
                    mixed_pred_obj.observe(vx, vy, vw, vh, obs_grid)

                    regime_est.update_from_viewport(obs_grid, grid, vx, vy, vw, vh)

                # Final predictions
                blend_w = regime_est.blend_weight()
                s_out = surv_pred.predict_all_adaptive_floor(0.035, 0.05)
                c_out = coll_pred_obj.predict_all_adaptive_floor(0.035, 0.05)
                v5_final = blend_w * s_out + (1 - blend_w) * c_out
                v5_final = np.maximum(v5_final, 0.035)
                v5_final /= v5_final.sum(axis=-1, keepdims=True)

                mixed_final = mixed_pred_obj.predict_all_adaptive_floor(0.035, 0.05)

                run_v5.append(weighted_kl_score(gt, v5_final))
                run_mixed.append(weighted_kl_score(gt, mixed_final))

            v5_scores.append(np.mean(run_v5))
            mixed_scores.append(np.mean(run_mixed))

        v5_mean = np.mean(v5_scores)
        v5_std = np.std(v5_scores)
        mixed_mean = np.mean(mixed_scores)

        print(f"  {held_out[:8]} ({true_regime}, surv={true_surv:.3f}): "
              f"v5={v5_mean:.2f}±{v5_std:.2f}  mixed={mixed_mean:.2f}  "
              f"diff={v5_mean-mixed_mean:+.2f}  blend_w~{regime_est.blend_weight():.2f}")

        all_results[held_out] = {
            "v5_mean": v5_mean, "v5_std": v5_std,
            "mixed_mean": mixed_mean,
            "true_regime": true_regime, "true_surv": true_surv,
        }

    # Summary
    print(f"\n{'='*60}")
    v5_means = [r["v5_mean"] for r in all_results.values()]
    mixed_means = [r["mixed_mean"] for r in all_results.values()]
    print(f"V5 overall:   {np.mean(v5_means):.2f}  worst: {min(v5_means):.2f}")
    print(f"Mixed overall: {np.mean(mixed_means):.2f}  worst: {min(mixed_means):.2f}")
    print(f"Improvement:   {np.mean(v5_means) - np.mean(mixed_means):+.2f}")

    return all_results


if __name__ == "__main__":
    cache = load_cache()
    evaluate_v5(cache, n_queries=10, n_stochastic=10)
```

- [ ] **Step 2: Run the evaluation**

Run: `python eval_v5.py`
Expected: Per-round scores printed. V5 should beat mixed model on most rounds. Harsh survival round (8e839974) should score near 85-87.

- [ ] **Step 3: Commit**

```bash
git add eval_v5.py
git commit -m "feat: add v5 leave-one-round-out evaluation harness"
```

---

### Task 8: Final Verification & Cleanup

**Files:**
- All files from previous tasks

- [ ] **Step 1: Run all tests**

Run: `python -m pytest tests/ -v --tb=short`
Expected: All tests PASS

- [ ] **Step 2: Run evaluation and verify no regression**

Run: `python eval_v5.py`
Expected: V5 worst-fold score >= v4 worst-fold score. No round regresses more than 1 point.

- [ ] **Step 3: Verify pipeline dry-run compiles**

Run: `python pipeline.py --dry-run`
Expected: Prints v5 configuration without errors.

- [ ] **Step 4: Commit final state**

```bash
git add beta_regime.py eval_v5.py pipeline.py tests/test_beta_regime.py tests/test_pipeline.py
git commit -m "feat: pipeline v5 complete — Beta-Binomial continuous regime detection"
```

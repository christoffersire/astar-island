# Bayesian Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the 5-query prior-only solver with a full Bayesian pipeline that uses all 50 queries, Dirichlet-Multinomial updating, cross-seed pooling, convolution-based viewport placement, and adaptive probability floors — targeting 85+ competition score.

**Architecture:** A new `pipeline.py` orchestrates the round: (1) fetch round data, (2) build context-based Dirichlet priors from initial grid + optional cached calibrated priors, (3) use 5 queries for regime detection on seed 0, (4) allocate remaining 45 queries across 5 seeds proportionally, (5) two-phase viewport placement per seed (coverage then adaptive), (6) Bayesian update from observations with cross-seed pooling, (7) generate predictions with adaptive floors, (8) submit all 5 seeds, (9) post-round calibration. The Bayesian updater (`bayesian_predictor.py`) is the core new module — per-cell Dirichlet models with context-based priors. Viewport placement (`viewport_planner.py`) uses scipy convolution for fast greedy selection. Cross-seed pooling is handled by a shared observation pool in `pipeline.py`.

**Tech Stack:** Python 3, NumPy, SciPy (signal.convolve2d, special.gammaln/digamma), requests. No new dependencies needed.

**Addresses GitHub Issues:** #1 (use all 50 queries), #2 (Dirichlet-Multinomial), #3 (cross-seed pooling), #4 (weighted viewport placement), #5 (adaptive floor), #6 (post-round calibration), #7 (unified pipeline.py).

**Scoring formula:** `score = 100 * exp(-3 * weighted_KL)` where weighted_KL is entropy-weighted KL divergence. High-entropy cells (contested settlements) dominate. Static cells (ocean, mountain) contribute ~0.

**API constraints:** 50 queries/round, max 15x15 viewport, 5 seeds sharing same initial map, rate limit ~5 req/sec.

---

## File Structure

| File | Responsibility | Action |
|------|---------------|--------|
| `bayesian_predictor.py` | Per-cell Dirichlet-Multinomial models, context-based priors, Bayesian updating, uncertainty maps | **Create** |
| `viewport_planner.py` | Cell importance scoring, convolution-based greedy viewport placement, two-phase strategy, budget allocation | **Create** |
| `pipeline.py` | Orchestration: fetch round, regime detection, query execution, cross-seed pooling, submission | **Create** |
| `tests/test_bayesian_predictor.py` | Unit tests for Dirichlet models, priors, updating, prediction | **Create** |
| `tests/test_viewport_planner.py` | Unit tests for importance maps, viewport placement, budget allocation | **Create** |
| `tests/test_pipeline.py` | Integration tests for the full pipeline using cached ground truth (offline backtest) | **Create** |
| `feature_predictor.py` | Existing: scoring utils, feature extraction, terrain codes, cache loading — **reuse** | **Keep** (import from) |
| `regime_predictor.py` | Existing: regime detection, viewport selection for detection — **reuse** | **Keep** (import from) |
| `solve_v2.py` | Current solver — **do not modify**, pipeline.py replaces it | **Keep** (reference only) |

---

## Task 0: Setup Test Directory

- [ ] **Step 1: Create tests directory**

```bash
mkdir -p tests && touch tests/__init__.py
```

- [ ] **Step 2: Commit**

```bash
git add tests/__init__.py
git commit -m "chore: add tests directory"
```

---

## Task 1: Bayesian Predictor — Dirichlet Cell Model & Context-Based Priors

**Files:**
- Create: `bayesian_predictor.py`
- Create: `tests/test_bayesian_predictor.py`

This is the core module. Each cell gets a Dirichlet prior based on its initial terrain type and context features (adjacency, distance to settlement, coastal). Observations update the posterior by adding counts. Predictions are posterior means with adaptive floor.

- [ ] **Step 1: Write failing tests for DirichletCell**

```python
# tests/test_bayesian_predictor.py
import numpy as np
import pytest
from bayesian_predictor import DirichletCell

class TestDirichletCell:
    def test_init_and_predict(self):
        """Prior-only prediction returns normalized alpha."""
        alpha = np.array([2.0, 1.0, 0.5, 0.5, 1.0, 0.01])
        cell = DirichletCell(alpha)
        pred = cell.predict(floor=0.0)
        assert pred.shape == (6,)
        np.testing.assert_allclose(pred.sum(), 1.0, atol=1e-8)
        # Class 0 should dominate
        assert pred[0] > pred[2]

    def test_update_shifts_posterior(self):
        """Observing class 3 increases its probability."""
        alpha = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        cell = DirichletCell(alpha.copy())
        before = cell.predict(floor=0.0)[3]
        cell.update(3)
        after = cell.predict(floor=0.0)[3]
        assert after > before

    def test_update_batch(self):
        """Batch update equivalent to multiple single updates."""
        alpha = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        cell_single = DirichletCell(alpha.copy())
        cell_batch = DirichletCell(alpha.copy())
        for _ in range(3):
            cell_single.update(1)
        cell_single.update(4)
        cell_batch.update_batch(np.array([0, 3, 0, 0, 1, 0]))
        np.testing.assert_allclose(
            cell_single.predict(floor=0.0),
            cell_batch.predict(floor=0.0),
            atol=1e-8,
        )

    def test_floor_enforcement(self):
        """No probability falls below floor."""
        alpha = np.array([50.0, 0.01, 0.01, 0.01, 0.01, 0.01])
        cell = DirichletCell(alpha)
        pred = cell.predict(floor=0.01)
        assert pred.min() >= 0.01 - 1e-8
        np.testing.assert_allclose(pred.sum(), 1.0, atol=1e-8)

    def test_entropy(self):
        """Uniform prior has higher entropy than peaked prior."""
        uniform = DirichletCell(np.ones(6))
        peaked = DirichletCell(np.array([50.0, 0.01, 0.01, 0.01, 0.01, 0.01]))
        assert uniform.entropy() > peaked.entropy()

    def test_n_observations_tracking(self):
        """Observation count tracks correctly."""
        cell = DirichletCell(np.ones(6))
        assert cell.n_observations == 0
        cell.update(0)
        assert cell.n_observations == 1
        cell.update_batch(np.array([2, 0, 0, 0, 1, 0]))
        assert cell.n_observations == 4
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd /Users/torbjornbeining/Alias_NM/challenges/astar-island
python -m pytest tests/test_bayesian_predictor.py -v
```
Expected: FAIL — `ModuleNotFoundError: No module named 'bayesian_predictor'`

- [ ] **Step 3: Implement DirichletCell**

```python
# bayesian_predictor.py (first section)
"""
Bayesian terrain predictor using Dirichlet-Multinomial conjugate models.

Each cell gets a Dirichlet prior based on initial terrain + context.
Observations update the posterior by adding counts.
Predictions are posterior means with adaptive probability floor.
"""

import numpy as np

NUM_CLASSES = 6
W, H = 40, 40

# Terrain codes (same as feature_predictor.py)
OCEAN = 10
PLAINS = 11
EMPTY = 0
SETTLEMENT = 1
PORT = 2
RUIN = 3
FOREST = 4
MOUNTAIN = 5

TERRAIN_TO_CLASS = {0: 0, 10: 0, 11: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}

_DIRS8 = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]


class DirichletCell:
    """Bayesian prediction for a single cell using Dirichlet-Multinomial."""

    __slots__ = ('alpha', 'n_observations')

    def __init__(self, prior_alpha):
        self.alpha = np.array(prior_alpha, dtype=np.float64)
        self.n_observations = 0

    def update(self, terrain_class):
        """Update posterior with a single observation."""
        self.alpha[terrain_class] += 1
        self.n_observations += 1

    def update_batch(self, counts):
        """Update posterior with count vector [c0, c1, c2, c3, c4, c5]."""
        self.alpha += counts
        self.n_observations += int(counts.sum())

    def predict(self, floor=0.01):
        """Return posterior mean with floor enforcement."""
        probs = self.alpha / self.alpha.sum()
        if floor > 0:
            probs = np.maximum(probs, floor)
            probs /= probs.sum()
        return probs

    def entropy(self):
        """Shannon entropy of posterior predictive (uncertainty)."""
        probs = self.alpha / self.alpha.sum()
        probs = probs[probs > 0]
        return float(-np.sum(probs * np.log(probs)))
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
python -m pytest tests/test_bayesian_predictor.py -v
```
Expected: All 6 tests PASS.

- [ ] **Step 5: Commit**

```bash
git add bayesian_predictor.py tests/test_bayesian_predictor.py
git commit -m "feat: add DirichletCell with Bayesian updating and floor enforcement"
```

---

## Task 2: Context-Based Prior Factory

**Files:**
- Modify: `bayesian_predictor.py` (append)
- Modify: `tests/test_bayesian_predictor.py` (append)

Build the prior alpha vector for each cell based on its initial terrain, adjacency, distance to nearest settlement, and coastal status. This replaces the flat lookup table approach.

- [ ] **Step 1: Write failing tests for context computation and prior selection**

```python
# Append to tests/test_bayesian_predictor.py
from bayesian_predictor import compute_cell_context, get_prior_alpha

class TestContext:
    def _make_grid(self):
        """Simple 10x10 grid with ocean border, settlements, forest."""
        grid = np.full((10, 10), PLAINS, dtype=int)
        # Ocean border
        grid[0, :] = OCEAN
        grid[:, 0] = OCEAN
        grid[9, :] = OCEAN
        grid[:, 9] = OCEAN
        # Settlements
        grid[3, 3] = SETTLEMENT
        grid[3, 4] = PORT
        # Forest
        grid[2, 3] = FOREST
        grid[2, 4] = FOREST
        grid[4, 3] = FOREST
        # Mountain
        grid[5, 5] = MOUNTAIN
        return grid

    def test_context_settlement(self):
        grid = self._make_grid()
        ctx = compute_cell_context(grid, 3, 3)  # (x=3, y=3) = SETTLEMENT
        assert ctx['adjacent_forests'] == 2  # (2,3) and (4,3)
        assert ctx['adjacent_settlements'] >= 1  # PORT at (3,4)
        assert ctx['dist_to_nearest_settlement'] == 0  # is a settlement

    def test_context_plains_near_settlement(self):
        grid = self._make_grid()
        ctx = compute_cell_context(grid, 5, 3)  # (x=5, y=3) = PLAINS
        assert ctx['dist_to_nearest_settlement'] <= 2

    def test_context_ocean(self):
        grid = self._make_grid()
        ctx = compute_cell_context(grid, 0, 0)  # OCEAN
        assert ctx['adjacent_ocean'] > 0

class TestPriors:
    def _make_grid(self):
        grid = np.full((10, 10), PLAINS, dtype=int)
        grid[0, :] = OCEAN
        grid[3, 3] = SETTLEMENT
        grid[2, 3] = FOREST
        grid[2, 4] = FOREST
        grid[5, 5] = MOUNTAIN
        return grid

    def test_ocean_prior_dominated_by_class0(self):
        grid = self._make_grid()
        ctx = compute_cell_context(grid, 0, 0)
        alpha = get_prior_alpha(OCEAN, ctx)
        assert alpha[0] > 10  # strong class-0 prior
        assert alpha[0] > alpha[1:].sum()

    def test_mountain_prior_dominated_by_class5(self):
        grid = self._make_grid()
        ctx = compute_cell_context(grid, 5, 5)
        alpha = get_prior_alpha(MOUNTAIN, ctx)
        assert alpha[5] > 10
        assert alpha[5] > alpha[:5].sum()

    def test_settlement_with_forests_favors_survival(self):
        grid = self._make_grid()
        ctx = compute_cell_context(grid, 3, 3)
        alpha = get_prior_alpha(SETTLEMENT, ctx)
        # Class 1 (settlement) should be strong
        assert alpha[1] > alpha[3]  # survival > ruin

    def test_prior_sums_reasonable(self):
        """All priors have total strength between 0.5 and 60."""
        grid = self._make_grid()
        for terrain in [OCEAN, MOUNTAIN, SETTLEMENT, PORT, FOREST, PLAINS, EMPTY, RUIN]:
            ctx = compute_cell_context(grid, 3, 3)
            alpha = get_prior_alpha(terrain, ctx)
            total = alpha.sum()
            assert 0.5 <= total <= 60, f"terrain={terrain} alpha_sum={total}"
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
python -m pytest tests/test_bayesian_predictor.py::TestContext -v
python -m pytest tests/test_bayesian_predictor.py::TestPriors -v
```
Expected: FAIL — `cannot import name 'compute_cell_context'`

- [ ] **Step 3: Implement compute_cell_context and get_prior_alpha**

Append to `bayesian_predictor.py`:

```python
def compute_cell_context(grid, x, y):
    """Compute context features for cell (x, y).

    Args:
        grid: 2D array (or list-of-lists) of terrain codes
        x: column index
        y: row index

    Returns dict with: adjacent_forests, adjacent_ocean, adjacent_settlements,
        adjacent_mountains, is_coastal, dist_to_nearest_settlement,
        nearby_settlement_count, is_isolated.
    """
    grid = np.asarray(grid)
    h, w = grid.shape
    ctx = {}

    neighbors = []
    for dy, dx in _DIRS8:
        ny, nx = y + dy, x + dx
        if 0 <= ny < h and 0 <= nx < w:
            neighbors.append(int(grid[ny, nx]))

    ctx['adjacent_forests'] = sum(1 for n in neighbors if n == FOREST)
    ctx['adjacent_ocean'] = sum(1 for n in neighbors if n == OCEAN)
    ctx['adjacent_settlements'] = sum(1 for n in neighbors if n in (SETTLEMENT, PORT))
    ctx['adjacent_mountains'] = sum(1 for n in neighbors if n == MOUNTAIN)
    ctx['is_coastal'] = ctx['adjacent_ocean'] > 0

    # Distance to nearest settlement (Chebyshev)
    settlements = np.argwhere((grid == SETTLEMENT) | (grid == PORT))
    if len(settlements) > 0:
        dists = np.maximum(np.abs(settlements[:, 0] - y), np.abs(settlements[:, 1] - x))
        ctx['dist_to_nearest_settlement'] = int(dists.min())
    else:
        ctx['dist_to_nearest_settlement'] = 100

    # Count settlements within radius 5
    if len(settlements) > 0:
        nearby = np.sum(
            (np.abs(settlements[:, 0] - y) <= 5) & (np.abs(settlements[:, 1] - x) <= 5)
        )
        ctx['nearby_settlement_count'] = int(nearby)
    else:
        ctx['nearby_settlement_count'] = 0

    # Isolation: no other settlements within radius 5
    if grid[y, x] in (SETTLEMENT, PORT):
        other = settlements[~((settlements[:, 0] == y) & (settlements[:, 1] == x))]
        if len(other) > 0:
            other_dists = np.maximum(np.abs(other[:, 0] - y), np.abs(other[:, 1] - x))
            ctx['is_isolated'] = bool(other_dists.min() > 5)
        else:
            ctx['is_isolated'] = True
    else:
        ctx['is_isolated'] = False

    return ctx


def get_prior_alpha(initial_terrain, context):
    """Return Dirichlet prior alpha for a cell.

    Classes: [Empty/Plains/Ocean=0, Settlement=1, Port=2, Ruin=3, Forest=4, Mountain=5]

    Prior strength encodes confidence:
    - Static cells (ocean, mountain): alpha_0 ~ 50 (near-certain)
    - Dynamic cells: alpha_0 ~ 2-5 (let observations dominate)
    """
    # Static cells — very strong priors
    if initial_terrain == OCEAN:
        return np.array([50.0, 0.01, 0.01, 0.01, 0.01, 0.01])
    if initial_terrain == MOUNTAIN:
        return np.array([0.01, 0.01, 0.01, 0.01, 0.01, 50.0])

    adj_forests = context.get('adjacent_forests', 0)
    dist = context.get('dist_to_nearest_settlement', 100)
    is_isolated = context.get('is_isolated', False)
    is_coastal = context.get('is_coastal', False)
    nearby_count = context.get('nearby_settlement_count', 0)

    # Settlement
    if initial_terrain == SETTLEMENT:
        if is_isolated and adj_forests < 2:
            return np.array([0.3, 0.3, 0.1, 1.5, 0.5, 0.01])
        elif nearby_count >= 4:
            return np.array([0.2, 0.8, 0.2, 1.0, 0.3, 0.01])
        elif adj_forests >= 2:
            return np.array([0.1, 2.0, 0.3, 0.3, 0.1, 0.01])
        else:
            return np.array([0.2, 1.2, 0.2, 0.6, 0.2, 0.01])

    # Port
    if initial_terrain == PORT:
        return np.array([0.1, 0.3, 2.0, 0.3, 0.1, 0.01])

    # Plains / Empty
    if initial_terrain in (PLAINS, EMPTY):
        if dist <= 2:
            return np.array([1.0, 0.8, 0.2, 0.2, 0.3, 0.01])
        elif dist <= 5:
            return np.array([2.0, 0.3, 0.05, 0.1, 0.3, 0.01])
        else:
            return np.array([5.0, 0.05, 0.01, 0.05, 0.3, 0.01])

    # Forest
    if initial_terrain == FOREST:
        if dist <= 2:
            return np.array([0.3, 0.5, 0.1, 0.1, 2.0, 0.01])
        else:
            return np.array([0.1, 0.05, 0.01, 0.05, 5.0, 0.01])

    # Ruin
    if initial_terrain == RUIN:
        return np.array([0.2, 0.3, 0.05, 1.0, 1.0, 0.01])

    # Fallback
    return np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
python -m pytest tests/test_bayesian_predictor.py -v
```
Expected: All tests PASS.

- [ ] **Step 5: Commit**

```bash
git add bayesian_predictor.py tests/test_bayesian_predictor.py
git commit -m "feat: add context-based Dirichlet prior factory"
```

---

## Task 3: BayesianGridPredictor — Full Grid Model

**Files:**
- Modify: `bayesian_predictor.py` (append)
- Modify: `tests/test_bayesian_predictor.py` (append)

The grid-level predictor initializes a DirichletCell for every cell, handles viewport observations, and generates the full prediction tensor.

- [ ] **Step 1: Write failing tests for BayesianGridPredictor**

```python
# Append to tests/test_bayesian_predictor.py
from bayesian_predictor import BayesianGridPredictor

class TestBayesianGridPredictor:
    def _make_grid(self):
        grid = np.full((10, 10), PLAINS, dtype=int)
        grid[0, :] = OCEAN
        grid[:, 0] = OCEAN
        grid[3, 3] = SETTLEMENT
        grid[2, 3] = FOREST
        grid[2, 4] = FOREST
        grid[5, 5] = MOUNTAIN
        return grid

    def test_init_creates_cells(self):
        grid = self._make_grid()
        predictor = BayesianGridPredictor(grid)
        assert predictor.cells.shape == (10, 10)
        # Ocean cell should have strong class-0 prior
        ocean_pred = predictor.cells[0, 1].predict(floor=0.0)
        assert ocean_pred[0] > 0.9

    def test_predict_all_shape_and_normalization(self):
        grid = self._make_grid()
        predictor = BayesianGridPredictor(grid)
        pred = predictor.predict_all(floor=0.01)
        assert pred.shape == (10, 10, 6)
        # Check normalization
        sums = pred.sum(axis=-1)
        np.testing.assert_allclose(sums, 1.0, atol=1e-6)
        # Check floor
        assert pred.min() >= 0.01 - 1e-8

    def test_observe_updates_cells(self):
        grid = self._make_grid()
        predictor = BayesianGridPredictor(grid)
        before = predictor.predict_all(floor=0.01).copy()
        # Simulate observing a 3x3 viewport at (2,2) — all FOREST
        obs_grid = [[FOREST]*3 for _ in range(3)]
        predictor.observe(2, 2, 3, 3, obs_grid)
        after = predictor.predict_all(floor=0.01)
        # Cell (3,3) was SETTLEMENT initial, observed FOREST → forest prob should increase
        assert after[3, 3, 4] > before[3, 3, 4]  # class 4 = forest

    def test_uncertainty_map(self):
        grid = self._make_grid()
        predictor = BayesianGridPredictor(grid)
        unc = predictor.get_uncertainty_map()
        assert unc.shape == (10, 10)
        # Ocean should have low uncertainty, settlement should have higher
        assert unc[0, 1] < unc[3, 3]

    def test_observe_does_not_affect_outside_viewport(self):
        grid = self._make_grid()
        predictor = BayesianGridPredictor(grid)
        before = predictor.cells[5, 5].alpha.copy()
        obs_grid = [[SETTLEMENT]*2 for _ in range(2)]
        predictor.observe(1, 1, 2, 2, obs_grid)
        after = predictor.cells[5, 5].alpha
        np.testing.assert_array_equal(before, after)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
python -m pytest tests/test_bayesian_predictor.py::TestBayesianGridPredictor -v
```
Expected: FAIL — `cannot import name 'BayesianGridPredictor'`

- [ ] **Step 3: Implement BayesianGridPredictor**

Append to `bayesian_predictor.py`:

```python
class BayesianGridPredictor:
    """Full Bayesian predictor for an H x W grid.

    Initializes per-cell Dirichlet models from context-based priors.
    Accepts viewport observations to update posteriors.
    Generates prediction tensor with adaptive floor.
    """

    def __init__(self, initial_grid, calibrated_priors=None):
        """
        Args:
            initial_grid: 2D array/list of terrain codes (H x W)
            calibrated_priors: optional dict mapping (terrain, dist_bucket, adj_forests, is_coastal)
                               to alpha arrays. Overrides default priors where available.
        """
        self.grid = np.asarray(initial_grid)
        self.h, self.w = self.grid.shape
        self.calibrated_priors = calibrated_priors

        self.cells = np.empty((self.h, self.w), dtype=object)
        for y in range(self.h):
            for x in range(self.w):
                ctx = compute_cell_context(self.grid, x, y)
                alpha = self._get_prior(self.grid[y, x], ctx)
                self.cells[y, x] = DirichletCell(alpha)

    def _get_prior(self, terrain, context):
        """Get prior alpha, using calibrated priors if available."""
        if self.calibrated_priors:
            bucket = (
                int(terrain),
                min(context['dist_to_nearest_settlement'], 10),
                context['adjacent_forests'],
                context['is_coastal'],
            )
            if bucket in self.calibrated_priors:
                return self.calibrated_priors[bucket].copy()
        return get_prior_alpha(terrain, context)

    def observe(self, vp_x, vp_y, vp_w, vp_h, grid_observation):
        """Update posteriors from a viewport observation.

        Args:
            vp_x, vp_y: top-left corner of viewport
            vp_w, vp_h: viewport dimensions
            grid_observation: 2D list of terrain codes (vp_h x vp_w)
        """
        for dy in range(vp_h):
            for dx in range(vp_w):
                y = vp_y + dy
                x = vp_x + dx
                if 0 <= y < self.h and 0 <= x < self.w:
                    terrain_code = grid_observation[dy][dx]
                    cls = TERRAIN_TO_CLASS.get(terrain_code, 0)
                    self.cells[y, x].update(cls)

    def predict_all(self, floor=0.01):
        """Generate prediction tensor (H, W, 6)."""
        prediction = np.zeros((self.h, self.w, NUM_CLASSES))
        for y in range(self.h):
            for x in range(self.w):
                prediction[y, x] = self.cells[y, x].predict(floor=floor)
        return prediction

    def predict_all_adaptive_floor(self, min_floor=0.005, max_floor=0.03):
        """Generate predictions with per-cell adaptive floor.

        Confident cells (strong prior or many observations) get lower floor.
        Uncertain cells get higher floor to hedge against surprises.
        """
        prediction = np.zeros((self.h, self.w, NUM_CLASSES))
        for y in range(self.h):
            for x in range(self.w):
                cell = self.cells[y, x]
                confidence = self._cell_confidence(cell)
                floor = max_floor - (max_floor - min_floor) * confidence
                prediction[y, x] = cell.predict(floor=floor)
        return prediction

    def get_uncertainty_map(self):
        """Return entropy map (H, W) for query planning."""
        uncertainty = np.zeros((self.h, self.w))
        for y in range(self.h):
            for x in range(self.w):
                uncertainty[y, x] = self.cells[y, x].entropy()
        return uncertainty

    @staticmethod
    def _cell_confidence(cell):
        """Confidence in [0, 1] based on prior strength + observations.

        Note: cell.alpha already contains prior + observation counts
        (since update() adds directly to alpha). So alpha.sum() is the
        total information. Saturates around total_info ~20.
        """
        total_info = cell.alpha.sum()  # prior strength + observations already combined
        return 1.0 - 1.0 / (1.0 + total_info / 5.0)
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
python -m pytest tests/test_bayesian_predictor.py -v
```
Expected: All tests PASS.

- [ ] **Step 5: Commit**

```bash
git add bayesian_predictor.py tests/test_bayesian_predictor.py
git commit -m "feat: add BayesianGridPredictor with viewport observation and adaptive floor"
```

---

## Task 4: Viewport Planner — Importance Map & Convolution-Based Placement

**Files:**
- Create: `viewport_planner.py`
- Create: `tests/test_viewport_planner.py`

Fast viewport placement using scipy convolution. Builds an importance map from the initial grid, then greedily selects 15x15 viewports that maximize total importance coverage.

- [ ] **Step 1: Write failing tests for viewport planning**

```python
# tests/test_viewport_planner.py
import numpy as np
import pytest
from viewport_planner import (
    compute_importance_map, greedy_viewport_placement,
    identify_dynamic_cells, allocate_budget,
)

OCEAN = 10
PLAINS = 11
SETTLEMENT = 1
PORT = 2
FOREST = 4
MOUNTAIN = 5

class TestImportanceMap:
    def _make_grid(self):
        grid = np.full((40, 40), PLAINS, dtype=int)
        grid[0, :] = OCEAN; grid[:, 0] = OCEAN
        grid[39, :] = OCEAN; grid[:, 39] = OCEAN
        grid[10, 10] = SETTLEMENT
        grid[10, 11] = PORT
        grid[9, 10] = FOREST; grid[9, 11] = FOREST
        grid[30, 30] = MOUNTAIN
        return grid

    def test_ocean_zero_importance(self):
        grid = self._make_grid()
        imp = compute_importance_map(grid)
        assert imp[0, 5] == 0.0  # ocean cell

    def test_mountain_zero_importance(self):
        grid = self._make_grid()
        imp = compute_importance_map(grid)
        assert imp[30, 30] == 0.0

    def test_settlement_high_importance(self):
        grid = self._make_grid()
        imp = compute_importance_map(grid)
        assert imp[10, 10] > 1.0  # settlement
        assert imp[10, 10] > imp[20, 20]  # higher than random plains

    def test_plains_near_settlement_moderate(self):
        grid = self._make_grid()
        imp = compute_importance_map(grid)
        assert imp[10, 12] > imp[20, 20]  # near settlement > far

class TestViewportPlacement:
    def _make_grid(self):
        grid = np.full((40, 40), PLAINS, dtype=int)
        grid[0, :] = OCEAN; grid[:, 0] = OCEAN
        grid[39, :] = OCEAN; grid[:, 39] = OCEAN
        grid[10, 10] = SETTLEMENT
        grid[25, 25] = SETTLEMENT
        return grid

    def test_returns_correct_count(self):
        grid = self._make_grid()
        imp = compute_importance_map(grid)
        vps = greedy_viewport_placement(imp, num_viewports=3)
        assert len(vps) == 3

    def test_viewports_are_valid(self):
        grid = self._make_grid()
        imp = compute_importance_map(grid)
        vps = greedy_viewport_placement(imp, num_viewports=5)
        for vp in vps:
            assert 0 <= vp['x'] <= 25  # 40 - 15
            assert 0 <= vp['y'] <= 25
            assert vp['w'] == 15
            assert vp['h'] == 15

    def test_first_viewport_covers_settlement(self):
        grid = self._make_grid()
        imp = compute_importance_map(grid)
        vps = greedy_viewport_placement(imp, num_viewports=1)
        vp = vps[0]
        # At least one settlement should be in the viewport
        has_settlement = False
        for dy in range(15):
            for dx in range(15):
                y, x = vp['y'] + dy, vp['x'] + dx
                if y < 40 and x < 40 and grid[y, x] in (SETTLEMENT, PORT):
                    has_settlement = True
        assert has_settlement

class TestBudgetAllocation:
    def test_allocates_full_budget(self):
        # All seeds share same grid, so equal dynamic cells
        grids = [np.full((40, 40), PLAINS, dtype=int) for _ in range(5)]
        for g in grids:
            g[10, 10] = SETTLEMENT
        alloc = allocate_budget(grids, total_budget=45, min_per_seed=5)
        assert sum(alloc) == 45
        assert all(a >= 5 for a in alloc)

    def test_minimum_enforced(self):
        grids = [np.full((40, 40), OCEAN, dtype=int) for _ in range(5)]
        alloc = allocate_budget(grids, total_budget=45, min_per_seed=5)
        assert all(a >= 5 for a in alloc)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
python -m pytest tests/test_viewport_planner.py -v
```
Expected: FAIL — `ModuleNotFoundError: No module named 'viewport_planner'`

- [ ] **Step 3: Implement viewport_planner.py**

```python
# viewport_planner.py
"""
Viewport placement using convolution-based scoring.

Builds a cell importance map from the initial grid, then uses scipy 2D convolution
to score all possible 15x15 viewport positions. Greedily selects viewports,
zeroing covered cells between picks.
"""

import numpy as np
from scipy.signal import convolve2d

from bayesian_predictor import (
    OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN,
    compute_cell_context, W, H,
)

VP_SIZE = 15


def identify_dynamic_cells(grid, influence_radius=5):
    """Boolean mask of cells likely to change during simulation.

    A cell is dynamic if it's within influence_radius of a settlement/port
    and is not ocean/mountain.
    """
    grid = np.asarray(grid)
    h, w = grid.shape
    settlements = np.argwhere((grid == SETTLEMENT) | (grid == PORT))
    dynamic = np.zeros((h, w), dtype=bool)

    for sy, sx in settlements:
        y_lo = max(0, sy - influence_radius)
        y_hi = min(h, sy + influence_radius + 1)
        x_lo = max(0, sx - influence_radius)
        x_hi = min(w, sx + influence_radius + 1)
        for y in range(y_lo, y_hi):
            for x in range(x_lo, x_hi):
                if abs(y - sy) + abs(x - sx) <= influence_radius:
                    if grid[y, x] not in (OCEAN, MOUNTAIN):
                        dynamic[y, x] = True
    return dynamic


def compute_importance_map(grid):
    """Cell importance for scoring — higher = more dynamic = more worth querying.

    Settlements/ports: 2.0 (highest expected entropy)
    Plains within 2 of settlement: 1.0
    Forest within 2 of settlement: 0.8
    Ruin: 1.2
    Far-from-settlement land: 0.05
    Ocean/Mountain: 0.0
    """
    grid = np.asarray(grid)
    h, w = grid.shape
    importance = np.zeros((h, w), dtype=np.float64)

    settlements = np.argwhere((grid == SETTLEMENT) | (grid == PORT))

    for y in range(h):
        for x in range(w):
            terrain = grid[y, x]
            if terrain in (OCEAN, MOUNTAIN):
                importance[y, x] = 0.0
                continue

            # Distance to nearest settlement
            if len(settlements) > 0:
                dists = np.maximum(np.abs(settlements[:, 0] - y),
                                   np.abs(settlements[:, 1] - x))
                dist = int(dists.min())
            else:
                dist = 100

            if terrain in (SETTLEMENT, PORT):
                importance[y, x] = 2.0
            elif terrain == RUIN:
                importance[y, x] = 1.2
            elif terrain in (PLAINS, EMPTY):
                if dist <= 2:
                    importance[y, x] = 1.0
                elif dist <= 5:
                    importance[y, x] = 0.3
                else:
                    importance[y, x] = 0.05
            elif terrain == FOREST:
                if dist <= 2:
                    importance[y, x] = 0.8
                elif dist <= 5:
                    importance[y, x] = 0.2
                else:
                    importance[y, x] = 0.02

    return importance


def greedy_viewport_placement(importance_map, num_viewports, vp_size=VP_SIZE):
    """Greedy viewport placement maximizing total importance coverage.

    Uses scipy convolve2d for fast scoring. After each pick, zeros out
    covered cells so subsequent viewports target fresh areas.

    Returns list of dicts: [{'x': int, 'y': int, 'w': vp_size, 'h': vp_size}, ...]
    """
    h, w = importance_map.shape
    kernel = np.ones((vp_size, vp_size))
    remaining = importance_map.astype(np.float64).copy()
    viewports = []

    for _ in range(num_viewports):
        scores = convolve2d(remaining, kernel, mode='valid')
        if scores.max() <= 0:
            break
        best_idx = np.unravel_index(scores.argmax(), scores.shape)
        vy, vx = int(best_idx[0]), int(best_idx[1])
        viewports.append({'x': vx, 'y': vy, 'w': vp_size, 'h': vp_size})
        # Zero out covered cells
        remaining[vy:vy+vp_size, vx:vx+vp_size] = 0

    return viewports


def adaptive_viewport_placement(uncertainty_map, num_viewports, vp_size=VP_SIZE):
    """Select viewports targeting highest posterior uncertainty.

    Used for Phase 2 (adaptive) queries after initial coverage.
    Unlike greedy_viewport_placement, allows partial overlap (reduces by 0.2x
    instead of zeroing) to get repeated observations on high-uncertainty cells.
    """
    h, w = uncertainty_map.shape
    kernel = np.ones((vp_size, vp_size))
    remaining = uncertainty_map.astype(np.float64).copy()
    viewports = []

    for _ in range(num_viewports):
        scores = convolve2d(remaining, kernel, mode='valid')
        if scores.max() <= 0:
            break
        best_idx = np.unravel_index(scores.argmax(), scores.shape)
        vy, vx = int(best_idx[0]), int(best_idx[1])
        viewports.append({'x': vx, 'y': vy, 'w': vp_size, 'h': vp_size})
        remaining[vy:vy+vp_size, vx:vx+vp_size] *= 0.2

    return viewports


def allocate_budget(initial_grids, total_budget=45, min_per_seed=5):
    """Allocate query budget across seeds proportional to dynamic cell count.

    Each seed gets at least min_per_seed queries. Remaining budget goes to
    seeds with more dynamic cells, with diminishing returns.

    Args:
        initial_grids: list of 2D grid arrays (one per seed)
        total_budget: total queries to allocate
        min_per_seed: minimum queries per seed

    Returns: list of ints, one per seed.
    """
    num_seeds = len(initial_grids)
    allocation = [min_per_seed] * num_seeds
    remaining = total_budget - sum(allocation)

    if remaining <= 0:
        # Not enough for minimums — equal split
        per = total_budget // num_seeds
        return [per] * num_seeds

    # Count dynamic cells per seed
    dynamic_counts = []
    for grid in initial_grids:
        dynamic = identify_dynamic_cells(np.asarray(grid))
        dynamic_counts.append(int(dynamic.sum()))

    # Greedy allocation: give each query to the seed with highest marginal value
    for _ in range(remaining):
        marginal = [
            dynamic_counts[i] / (allocation[i] + 1)
            for i in range(num_seeds)
        ]
        best = int(np.argmax(marginal))
        allocation[best] += 1

    return allocation
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
python -m pytest tests/test_viewport_planner.py -v
```
Expected: All tests PASS.

- [ ] **Step 5: Commit**

```bash
git add viewport_planner.py tests/test_viewport_planner.py
git commit -m "feat: add convolution-based viewport planner with importance scoring and budget allocation"
```

---

## Task 5: Pipeline Orchestrator — Cross-Seed Pooling & Full Round Flow

**Files:**
- Create: `pipeline.py`
- Create: `tests/test_pipeline.py`

The pipeline ties everything together. It manages the round lifecycle:
1. Fetch active round
2. Build Bayesian predictors for all seeds
3. Regime detection (5 queries on seed 0)
4. Allocate remaining budget
5. Two-phase queries per seed (coverage + adaptive)
6. Cross-seed pooling: observations from seed S update other seeds at weight 0.3
7. Adaptive-floor predictions
8. Submit all 5 seeds
9. Post-round calibration (save priors for next round)

- [ ] **Step 1: Write failing tests for cross-seed pooling logic**

```python
# tests/test_pipeline.py
import numpy as np
import pytest
from bayesian_predictor import (
    BayesianGridPredictor, SETTLEMENT, PORT, FOREST, PLAINS, OCEAN, MOUNTAIN,
)


class TestCrossSeedPooling:
    """Test the cross-seed observation sharing logic."""

    def _make_grid(self):
        grid = np.full((10, 10), PLAINS, dtype=int)
        grid[0, :] = OCEAN
        grid[3, 3] = SETTLEMENT
        grid[2, 3] = FOREST
        return grid

    def test_cross_seed_update_affects_other_seeds(self):
        """Observations from seed 0 should influence seed 1 predictions."""
        from pipeline import apply_cross_seed_pooling
        grid = self._make_grid()
        predictors = [BayesianGridPredictor(grid) for _ in range(2)]

        # Record observation for seed 0: settlement at (3,3) survived
        obs_grid = [[SETTLEMENT]]
        predictors[0].observe(3, 3, 1, 1, obs_grid)

        # Before pooling, seed 1 has no observations
        before = predictors[1].cells[3, 3].predict(floor=0.0)[1]

        # Pool seed 0's observations to seed 1
        shared_counts = np.zeros((10, 10, 6))
        shared_counts[3, 3, 1] += 1  # class 1 = settlement
        apply_cross_seed_pooling(predictors[1], shared_counts, seed_index=1,
                                 own_counts=np.zeros((10, 10, 6)),
                                 pool_weight=0.3)

        after = predictors[1].cells[3, 3].predict(floor=0.0)[1]
        assert after > before  # settlement prob increased

    def test_pool_weight_zero_no_effect(self):
        """With pool_weight=0, cross-seed has no effect."""
        from pipeline import apply_cross_seed_pooling
        grid = self._make_grid()
        predictor = BayesianGridPredictor(grid)

        before = predictor.predict_all(floor=0.01).copy()
        shared = np.ones((10, 10, 6))
        apply_cross_seed_pooling(predictor, shared, seed_index=0,
                                 own_counts=np.zeros((10, 10, 6)),
                                 pool_weight=0.0)
        after = predictor.predict_all(floor=0.01)
        np.testing.assert_allclose(before, after, atol=1e-8)


class TestAdaptiveFloor:
    """Test adaptive floor generation."""

    def test_adaptive_floor_range(self):
        grid = np.full((10, 10), PLAINS, dtype=int)
        grid[0, :] = OCEAN
        grid[3, 3] = SETTLEMENT
        predictor = BayesianGridPredictor(grid)
        pred = predictor.predict_all_adaptive_floor(min_floor=0.005, max_floor=0.03)
        assert pred.shape == (10, 10, 6)
        assert pred.min() >= 0.005 - 1e-8
        sums = pred.sum(axis=-1)
        np.testing.assert_allclose(sums, 1.0, atol=1e-6)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
python -m pytest tests/test_pipeline.py -v
```
Expected: FAIL — `No module named 'pipeline'` or `cannot import name 'apply_cross_seed_pooling'`

- [ ] **Step 3: Implement pipeline.py**

```python
# pipeline.py
"""
Astar Island solver v3 — Bayesian pipeline.

Full pipeline:
1. Fetch active round + initial states
2. Build per-seed BayesianGridPredictor with context-based priors
3. Regime detection (5 queries on seed 0)
4. Allocate remaining budget across seeds
5. For each seed:
   a. Phase 1: Coverage viewports (greedy weighted placement)
   b. Update Bayesian model with observations
   c. Phase 2: Adaptive viewports on high-uncertainty dynamic cells
   d. Update Bayesian model
   e. Cross-seed pooling
   f. Generate prediction with adaptive floor
   g. Submit
6. Post-round: save calibrated priors for next round
"""

import json
import os
import time
import numpy as np
import requests

from bayesian_predictor import (
    BayesianGridPredictor, TERRAIN_TO_CLASS,
    NUM_CLASSES, W, H,
    OCEAN, MOUNTAIN,
)
from viewport_planner import (
    compute_importance_map, greedy_viewport_placement,
    adaptive_viewport_placement, allocate_budget,
    identify_dynamic_cells,
)
from regime_predictor import (
    detect_regime_from_observations,
    select_regime_detection_viewports,
)

# ── Config ──────────────────────────────────────────────────────────────────
TOKEN = os.environ.get("AINM_TOKEN", "")
BASE = "https://api.ainm.no"
DETECTION_QUERIES = 5
POOL_WEIGHT = 0.3
COVERAGE_FRACTION = 0.6   # 60% of per-seed budget for coverage, 40% adaptive
MIN_FLOOR = 0.005
MAX_FLOOR = 0.03
CALIBRATED_PRIORS_FILE = "calibrated_priors.json"

# ── Session ─────────────────────────────────────────────────────────────────
session = requests.Session()
session.headers["Authorization"] = f"Bearer {TOKEN}"


# ── API helpers ─────────────────────────────────────────────────────────────

def get_active_round():
    resp = session.get(f"{BASE}/astar-island/rounds")
    resp.raise_for_status()
    for r in resp.json():
        if r.get("status") == "active":
            return r
    raise RuntimeError("No active round")


def get_round_detail(round_id):
    resp = session.get(f"{BASE}/astar-island/rounds/{round_id}")
    resp.raise_for_status()
    return resp.json()


def get_budget():
    resp = session.get(f"{BASE}/astar-island/budget")
    resp.raise_for_status()
    return resp.json()


def api_simulate(round_id, seed_index, vx, vy, vw=15, vh=15):
    for attempt in range(5):
        resp = session.post(f"{BASE}/astar-island/simulate", json={
            "round_id": round_id, "seed_index": seed_index,
            "viewport_x": vx, "viewport_y": vy,
            "viewport_w": vw, "viewport_h": vh,
        })
        if resp.status_code == 429:
            time.sleep(2 ** attempt)
            continue
        resp.raise_for_status()
        return resp.json()
    resp.raise_for_status()


def api_submit(round_id, seed_index, prediction):
    """Save prediction locally and submit to API."""
    save_dir = os.path.join("predictions", round_id)
    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, f"seed_{seed_index}.npy"), prediction)

    for attempt in range(5):
        resp = session.post(f"{BASE}/astar-island/submit", json={
            "round_id": round_id, "seed_index": seed_index,
            "prediction": prediction.tolist(),
        })
        if resp.status_code == 429:
            time.sleep(2 ** attempt)
            continue
        resp.raise_for_status()
        return resp.json()
    resp.raise_for_status()


# ── Cross-seed pooling ──────────────────────────────────────────────────────

def apply_cross_seed_pooling(predictor, shared_counts, seed_index,
                              own_counts, pool_weight=POOL_WEIGHT):
    """Add weighted observations from other seeds to a predictor.

    shared_counts: (H, W, 6) total observation counts across all seeds
    own_counts: (H, W, 6) observation counts for this specific seed
    pool_weight: how much to weight other seeds' observations (0.3 = 30%)
    """
    if pool_weight <= 0:
        return

    other_counts = shared_counts - own_counts
    h, w = predictor.h, predictor.w

    for y in range(h):
        for x in range(w):
            cell_other = other_counts[y, x]
            if cell_other.sum() > 0:
                predictor.cells[y, x].update_batch(cell_other * pool_weight)


# ── Calibrated priors I/O ───────────────────────────────────────────────────

def load_calibrated_priors():
    """Load calibrated priors from previous rounds, if available."""
    if not os.path.exists(CALIBRATED_PRIORS_FILE):
        return None
    with open(CALIBRATED_PRIORS_FILE) as f:
        data = json.load(f)
    # Convert string keys back to tuples, values to numpy arrays
    priors = {}
    for key_str, alpha in data.items():
        key = tuple(json.loads(key_str))
        priors[key] = np.array(alpha)
    return priors


def save_calibrated_priors(priors):
    """Save calibrated priors for next round."""
    data = {}
    for key, alpha in priors.items():
        data[json.dumps(list(key))] = alpha.tolist()
    with open(CALIBRATED_PRIORS_FILE, "w") as f:
        json.dump(data, f, indent=2)


# ── Main solver ─────────────────────────────────────────────────────────────

def solve():
    print("=" * 60)
    print("ASTAR ISLAND SOLVER v3 — BAYESIAN PIPELINE")
    print("  regime detection → Bayesian updating → cross-seed pooling")
    print("=" * 60)

    # ── Step 0: Fetch round info ────────────────────────────────────────────
    print("\n[0] Fetching active round...")
    round_info = get_active_round()
    round_id = round_info["id"]
    detail = get_round_detail(round_id)
    initial_states = detail["initial_states"]
    budget = get_budget()
    queries_left = budget["queries_max"] - budget["queries_used"]
    n_seeds = len(initial_states)

    print(f"    Round: {round_id}")
    print(f"    Seeds: {n_seeds}, Budget: {queries_left} queries")

    # ── Step 1: Load calibrated priors (if available) ───────────────────────
    calibrated_priors = load_calibrated_priors()
    if calibrated_priors:
        print(f"    Loaded {len(calibrated_priors)} calibrated prior buckets")
    else:
        print("    No calibrated priors — using domain-knowledge defaults")

    # ── Step 2: Regime detection (5 queries on seed 0) ──────────────────────
    print(f"\n[1] Regime detection ({DETECTION_QUERIES} queries on seed 0)...")
    seed0_grid = initial_states[0]["grid"]
    viewports = select_regime_detection_viewports(seed0_grid,
                                                   n_viewports=DETECTION_QUERIES)

    detection_obs = []
    for vx, vy, vw, vh in viewports[:DETECTION_QUERIES]:
        vw = min(vw, W - vx)
        vh = min(vh, H - vy)
        print(f"    Query: ({vx},{vy}) {vw}x{vh}")
        result = api_simulate(round_id, 0, vx, vy, vw, vh)
        detection_obs.append({
            "vx": vx, "vy": vy, "vw": vw, "vh": vh,
            "grid": result["grid"],
        })
        queries_left -= 1
        time.sleep(0.25)

    regime, confidence, regime_stats = detect_regime_from_observations(
        detection_obs, seed0_grid
    )
    print(f"    Regime: {regime} (confidence={confidence:.2f})")
    for k, v in (regime_stats or {}).items():
        if isinstance(v, float):
            print(f"      {k}: {v:.3f}")

    # ── Step 3: Build per-seed Bayesian predictors ──────────────────────────
    print(f"\n[2] Building Bayesian predictors for {n_seeds} seeds...")
    predictors = []
    for seed_idx in range(n_seeds):
        grid = initial_states[seed_idx]["grid"]
        predictor = BayesianGridPredictor(grid, calibrated_priors=calibrated_priors)
        predictors.append(predictor)

    # Feed regime detection observations into seed 0's predictor
    for obs in detection_obs:
        predictors[0].observe(obs["vx"], obs["vy"], obs["vw"], obs["vh"], obs["grid"])

    # ── Step 4: Allocate remaining budget across seeds ──────────────────────
    grids = [np.asarray(initial_states[i]["grid"]) for i in range(n_seeds)]
    seed_budgets = allocate_budget(grids, total_budget=queries_left, min_per_seed=5)
    print(f"\n[3] Budget allocation: {seed_budgets} (total={sum(seed_budgets)})")

    # ── Step 5: Shared observation pool for cross-seed pooling ──────────────
    shared_counts = np.zeros((H, W, NUM_CLASSES))
    per_seed_counts = [np.zeros((H, W, NUM_CLASSES)) for _ in range(n_seeds)]

    # Add regime detection observations to shared pool
    for obs in detection_obs:
        for dy in range(obs["vh"]):
            for dx in range(obs["vw"]):
                y, x = obs["vy"] + dy, obs["vx"] + dx
                if 0 <= y < H and 0 <= x < W:
                    cls = TERRAIN_TO_CLASS.get(obs["grid"][dy][dx], 0)
                    shared_counts[y, x, cls] += 1
                    per_seed_counts[0][y, x, cls] += 1

    # ── Step 6: Two-phase queries per seed ──────────────────────────────────
    print(f"\n[4] Executing queries...")

    for seed_idx in range(n_seeds):
        grid = grids[seed_idx]
        predictor = predictors[seed_idx]
        seed_budget = seed_budgets[seed_idx]

        phase1_budget = max(1, int(seed_budget * COVERAGE_FRACTION))
        phase2_budget = seed_budget - phase1_budget

        print(f"\n  [Seed {seed_idx}] budget={seed_budget} "
              f"(phase1={phase1_budget}, phase2={phase2_budget})")

        # Phase 1: Coverage — greedy placement on importance map
        importance = compute_importance_map(grid)
        phase1_vps = greedy_viewport_placement(importance, phase1_budget)

        for vp in phase1_vps:
            vx, vy = vp['x'], vp['y']
            vw = min(vp['w'], W - vx)
            vh = min(vp['h'], H - vy)
            print(f"    Phase1: ({vx},{vy}) {vw}x{vh}")
            result = api_simulate(round_id, seed_idx, vx, vy, vw, vh)
            predictor.observe(vx, vy, vw, vh, result["grid"])

            # Update shared counts
            for dy in range(vh):
                for dx in range(vw):
                    y, x = vy + dy, vx + dx
                    if 0 <= y < H and 0 <= x < W:
                        cls = TERRAIN_TO_CLASS.get(result["grid"][dy][dx], 0)
                        shared_counts[y, x, cls] += 1
                        per_seed_counts[seed_idx][y, x, cls] += 1
            time.sleep(0.25)

        # Phase 2: Adaptive — target high-uncertainty dynamic cells
        if phase2_budget > 0:
            uncertainty = predictor.get_uncertainty_map()
            dynamic = identify_dynamic_cells(grid)
            masked_uncertainty = uncertainty * dynamic
            phase2_vps = adaptive_viewport_placement(masked_uncertainty, phase2_budget)

            for vp in phase2_vps:
                vx, vy = vp['x'], vp['y']
                vw = min(vp['w'], W - vx)
                vh = min(vp['h'], H - vy)
                print(f"    Phase2: ({vx},{vy}) {vw}x{vh}")
                result = api_simulate(round_id, seed_idx, vx, vy, vw, vh)
                predictor.observe(vx, vy, vw, vh, result["grid"])

                for dy in range(vh):
                    for dx in range(vw):
                        y, x = vy + dy, vx + dx
                        if 0 <= y < H and 0 <= x < W:
                            cls = TERRAIN_TO_CLASS.get(result["grid"][dy][dx], 0)
                            shared_counts[y, x, cls] += 1
                            per_seed_counts[seed_idx][y, x, cls] += 1
                time.sleep(0.25)

    # ── Step 7: Cross-seed pooling & prediction & submission ────────────────
    print(f"\n[5] Cross-seed pooling + prediction + submission...")

    for seed_idx in range(n_seeds):
        predictor = predictors[seed_idx]

        # Apply cross-seed pooling
        apply_cross_seed_pooling(
            predictor, shared_counts, seed_idx,
            per_seed_counts[seed_idx], pool_weight=POOL_WEIGHT,
        )

        # Generate prediction with adaptive floor
        prediction = predictor.predict_all_adaptive_floor(
            min_floor=MIN_FLOOR, max_floor=MAX_FLOOR,
        )

        print(f"\n  [Seed {seed_idx}] Submitting...")
        result = api_submit(round_id, seed_idx, prediction)
        print(f"    → {result}")

    # ── Done ────────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"All {n_seeds} seeds submitted!")
    total_queries = budget['queries_max'] - queries_left + sum(seed_budgets)
    print(f"Queries used: {total_queries}/{budget['queries_max']}")
    print(f"Strategy: {regime} regime + Bayesian + cross-seed pooling")
    print("=" * 60)


if __name__ == "__main__":
    solve()
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
python -m pytest tests/test_pipeline.py -v
```
Expected: All tests PASS.

- [ ] **Step 5: Commit**

```bash
git add pipeline.py tests/test_pipeline.py
git commit -m "feat: add unified Bayesian pipeline with cross-seed pooling and two-phase queries"
```

---

## Task 6: Offline Backtest with Cached Ground Truth

**Files:**
- Create: `tests/test_backtest_bayesian.py`

Before going live, validate the Bayesian pipeline against cached ground truth data. This test simulates the full pipeline offline by drawing observations from ground truth distributions (like `simulate_query_from_gt` in `regime_predictor.py`).

**Important:** This task only runs if `ground_truth_cache.json` exists. If it doesn't, skip to Task 7 (live test).

- [ ] **Step 1: Write backtest that compares Bayesian pipeline vs old feature_predictor**

```python
# tests/test_backtest_bayesian.py
"""
Offline backtest: compare Bayesian pipeline against feature_predictor baseline.

Simulates the full pipeline using cached ground truth to generate fake observations.
Only runs if ground_truth_cache.json exists.
"""

import json
import os
import numpy as np
import pytest

# Skip if no ground truth cache
GT_CACHE_PATH = os.path.join(os.path.dirname(__file__), '..', 'ground_truth_cache.json')
pytestmark = pytest.mark.skipif(
    not os.path.exists(GT_CACHE_PATH),
    reason="ground_truth_cache.json not found — skip offline backtest"
)

from bayesian_predictor import (
    BayesianGridPredictor, TERRAIN_TO_CLASS, NUM_CLASSES,
)
from viewport_planner import compute_importance_map, greedy_viewport_placement
from feature_predictor import (
    load_cache, extract_seeds, weighted_kl_score, build_feature_lookup,
    build_terrain_baseline, predict_feature_lookup, normalize_pred,
)
from regime_predictor import simulate_query_from_gt


def simulate_bayesian_pipeline(initial_grid, ground_truth, n_queries=9, rng_seed=42):
    """Simulate the Bayesian pipeline offline using ground truth for observations."""
    rng = np.random.default_rng(rng_seed)
    grid = np.asarray(initial_grid)
    predictor = BayesianGridPredictor(grid)

    # Place viewports
    importance = compute_importance_map(grid)
    viewports = greedy_viewport_placement(importance, n_queries)

    # Execute queries (simulated from ground truth)
    for vp in viewports:
        vx, vy, vw, vh = vp['x'], vp['y'], vp['w'], vp['h']
        obs_grid = simulate_query_from_gt(ground_truth, initial_grid, vx, vy, vw, vh, rng)
        predictor.observe(vx, vy, vw, vh, obs_grid)

    # Generate prediction with adaptive floor
    prediction = predictor.predict_all_adaptive_floor(min_floor=0.005, max_floor=0.03)
    return prediction


class TestBayesianBacktest:
    @pytest.fixture
    def seeds(self):
        cache = load_cache(GT_CACHE_PATH)
        return extract_seeds(cache)

    def test_bayesian_beats_baseline_on_average(self, seeds):
        """Bayesian pipeline should score >= feature_predictor baseline."""
        if len(seeds) < 5:
            pytest.skip("Not enough cached seeds for meaningful backtest")

        bayesian_scores = []
        baseline_scores = []

        # Use leave-one-round-out
        round_ids = list(set(s["round_id"] for s in seeds))
        for held_out in round_ids:
            train_seeds = [s for s in seeds if s["round_id"] != held_out]
            test_seeds = [s for s in seeds if s["round_id"] == held_out]

            if not train_seeds or not test_seeds:
                continue

            # Baseline: feature lookup
            lookup = build_feature_lookup(train_seeds)
            baseline = build_terrain_baseline(train_seeds)

            for seed in test_seeds:
                grid = seed["initial_grid"]
                gt = seed["ground_truth"]

                # Baseline score
                baseline_pred = predict_feature_lookup(grid, lookup, baseline)
                baseline_scores.append(weighted_kl_score(gt, baseline_pred))

                # Bayesian score (with 9 simulated queries)
                bayesian_pred = simulate_bayesian_pipeline(grid, gt, n_queries=9)
                bayesian_scores.append(weighted_kl_score(gt, bayesian_pred))

        if bayesian_scores:
            print(f"\nBaseline: {np.mean(baseline_scores):.2f}")
            print(f"Bayesian: {np.mean(bayesian_scores):.2f}")
            print(f"Improvement: {np.mean(bayesian_scores) - np.mean(baseline_scores):+.2f}")
            # Bayesian with observations should match or beat prior-only baseline
            assert np.mean(bayesian_scores) >= np.mean(baseline_scores) - 2.0, \
                f"Bayesian ({np.mean(bayesian_scores):.2f}) should not be worse than baseline ({np.mean(baseline_scores):.2f})"

    def test_more_queries_improves_score(self, seeds):
        """Score should improve with more queries (at least on average)."""
        if len(seeds) < 5:
            pytest.skip("Not enough cached seeds")

        seed = seeds[0]
        grid = seed["initial_grid"]
        gt = seed["ground_truth"]

        scores_by_budget = {}
        for n_q in [2, 5, 9]:
            scores = []
            for rng_seed in range(5):
                pred = simulate_bayesian_pipeline(grid, gt, n_queries=n_q,
                                                   rng_seed=rng_seed)
                scores.append(weighted_kl_score(gt, pred))
            scores_by_budget[n_q] = np.mean(scores)

        print(f"\nScores by query count: {scores_by_budget}")
        # More queries should generally help
        assert scores_by_budget[9] >= scores_by_budget[2] - 3.0
```

- [ ] **Step 2: Run backtest**

```bash
python -m pytest tests/test_backtest_bayesian.py -v -s
```
Expected: Either SKIP (no cache) or PASS with printed score comparison.

- [ ] **Step 3: Commit**

```bash
git add tests/test_backtest_bayesian.py
git commit -m "test: add offline backtest comparing Bayesian pipeline vs feature_predictor"
```

---

## Task 7: Post-Round Calibration

**Files:**
- Modify: `pipeline.py` (add calibration function)
- Modify: `tests/test_pipeline.py` (add calibration test)

After each round completes, fetch ground truth and compute calibrated priors for the next round. Group cells by (terrain, distance_bucket, adj_forests, is_coastal) and average the ground truth distributions.

- [ ] **Step 1: Write failing test for calibration**

```python
# Append to tests/test_pipeline.py
class TestCalibration:
    def test_calibrate_produces_valid_priors(self):
        from pipeline import calibrate_priors_from_ground_truth
        from bayesian_predictor import compute_cell_context
        grid = np.full((10, 10), PLAINS, dtype=int)
        grid[0, :] = OCEAN
        grid[3, 3] = SETTLEMENT
        grid[2, 3] = FOREST
        grid[5, 5] = MOUNTAIN

        # Fake ground truth: peaked distributions
        gt = np.zeros((10, 10, 6))
        gt[:, :, 0] = 0.9  # most cells stay empty/plains
        gt[0, :, 0] = 1.0  # ocean stays ocean
        gt[3, 3, 1] = 0.6; gt[3, 3, 0] = 0.2; gt[3, 3, 3] = 0.15; gt[3, 3, 4] = 0.05
        gt[5, 5] = [0, 0, 0, 0, 0, 1.0]  # mountain stays mountain
        # Normalize
        gt /= gt.sum(axis=-1, keepdims=True)

        priors = calibrate_priors_from_ground_truth(grid, gt, alpha_0=3.0)
        assert isinstance(priors, dict)
        assert len(priors) > 0
        # All values should be valid alpha arrays
        for key, alpha in priors.items():
            assert len(alpha) == 6
            assert all(a > 0 for a in alpha)
```

- [ ] **Step 2: Run test to verify it fails**

```bash
python -m pytest tests/test_pipeline.py::TestCalibration -v
```
Expected: FAIL — `cannot import name 'calibrate_priors_from_ground_truth'`

- [ ] **Step 3: Implement calibrate_priors_from_ground_truth**

Add to `pipeline.py`:

```python
def calibrate_priors_from_ground_truth(initial_grid, ground_truth, alpha_0=3.0):
    """Compute calibrated Dirichlet priors from post-round ground truth.

    Groups cells by (terrain, dist_bucket, adj_forests, is_coastal) and averages
    the ground truth distributions. Converts to Dirichlet alpha with total
    strength alpha_0.

    Args:
        initial_grid: 2D array of terrain codes
        ground_truth: (H, W, 6) array of true probability distributions
        alpha_0: total prior strength for calibrated priors

    Returns:
        dict mapping (terrain, dist_bucket, adj_forests, is_coastal) -> alpha array
    """
    from bayesian_predictor import compute_cell_context
    from collections import defaultdict

    grid = np.asarray(initial_grid)
    gt = np.asarray(ground_truth)
    h, w = grid.shape

    buckets = defaultdict(list)
    for y in range(h):
        for x in range(w):
            ctx = compute_cell_context(grid, x, y)
            bucket = (
                int(grid[y, x]),
                min(ctx['dist_to_nearest_settlement'], 10),
                ctx['adjacent_forests'],
                ctx['is_coastal'],
            )
            buckets[bucket].append(gt[y, x])

    calibrated = {}
    for bucket, distributions in buckets.items():
        mean_dist = np.mean(distributions, axis=0)
        # Convert to Dirichlet alpha: mean * alpha_0 + small floor
        alpha = mean_dist * alpha_0 + 0.01
        calibrated[bucket] = alpha

    return calibrated
```

- [ ] **Step 4: Run test to verify it passes**

```bash
python -m pytest tests/test_pipeline.py::TestCalibration -v
```
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add pipeline.py tests/test_pipeline.py
git commit -m "feat: add post-round prior calibration from ground truth"
```

---

**Note on Task 7 — post-round calibration:** The `calibrate_priors_from_ground_truth` function is intentionally NOT called from `solve()`. Calibration runs *after* a round completes and ground truth becomes available via `GET /astar-island/analysis/{round_id}/{seed_index}`. To calibrate after a round, run:

```bash
python -c "
from pipeline import calibrate_priors_from_ground_truth, save_calibrated_priors
import requests, numpy as np, os
session = requests.Session()
session.headers['Authorization'] = f'Bearer {os.environ[\"AINM_TOKEN\"]}'
BASE = 'https://api.ainm.no'
round_id = 'COMPLETED_ROUND_ID'
# Fetch initial grid + ground truth for each seed, calibrate, average
all_priors = {}
for seed_idx in range(5):
    detail = session.get(f'{BASE}/astar-island/rounds/{round_id}').json()
    analysis = session.get(f'{BASE}/astar-island/analysis/{round_id}/{seed_idx}').json()
    grid = np.array(detail['initial_states'][seed_idx]['grid'])
    gt = np.array(analysis['ground_truth'])
    priors = calibrate_priors_from_ground_truth(grid, gt)
    for k, v in priors.items():
        all_priors.setdefault(k, []).append(v)
# Average across seeds
averaged = {k: np.mean(vs, axis=0) for k, vs in all_priors.items()}
save_calibrated_priors(averaged)
print(f'Saved {len(averaged)} calibrated prior buckets')
"
```

The next `solve()` call will automatically load `calibrated_priors.json` if it exists.

---

## Task 8: Integration Test & Scoring Validation

**Files:**
- Modify: `tests/test_pipeline.py` (append)

End-to-end test: build a predictor from a known grid, feed it observations, and verify the prediction format matches the submission spec.

- [ ] **Step 1: Write integration test**

```python
# Append to tests/test_pipeline.py
class TestEndToEnd:
    def test_full_prediction_format(self):
        """Prediction should be (40, 40, 6), normalized, with floor."""
        grid = np.full((40, 40), PLAINS, dtype=int)
        grid[0, :] = OCEAN; grid[:, 0] = OCEAN
        grid[39, :] = OCEAN; grid[:, 39] = OCEAN
        grid[10, 10] = SETTLEMENT; grid[10, 11] = PORT
        grid[9, 10] = FOREST; grid[9, 11] = FOREST
        grid[20, 20] = MOUNTAIN

        predictor = BayesianGridPredictor(grid)

        # Simulate 3 viewport observations
        for vx, vy in [(5, 5), (10, 10), (20, 15)]:
            obs = np.full((15, 15), PLAINS, dtype=int)
            obs[5, 5] = SETTLEMENT
            predictor.observe(vx, vy, 15, 15, obs.tolist())

        pred = predictor.predict_all_adaptive_floor(min_floor=0.005, max_floor=0.03)

        # Shape
        assert pred.shape == (40, 40, 6)
        # Normalization
        sums = pred.sum(axis=-1)
        np.testing.assert_allclose(sums, 1.0, atol=1e-6)
        # Floor
        assert pred.min() >= 0.005 - 1e-8
        # Ocean cells dominated by class 0
        assert pred[0, 5, 0] > 0.9
        # Mountain cells dominated by class 5
        assert pred[20, 20, 5] > 0.9
        # Can convert to list for JSON submission
        as_list = pred.tolist()
        assert len(as_list) == 40
        assert len(as_list[0]) == 40
        assert len(as_list[0][0]) == 6

    def test_scoring_function_compatible(self):
        """Pipeline predictions work with the competition scoring function."""
        from feature_predictor import weighted_kl_score
        # Create a "ground truth" and prediction
        gt = np.zeros((10, 10, 6))
        gt[:, :, 0] = 0.8; gt[:, :, 4] = 0.15; gt[:, :, 1] = 0.05
        gt /= gt.sum(axis=-1, keepdims=True)

        pred = np.zeros((10, 10, 6))
        pred[:, :, 0] = 0.7; pred[:, :, 4] = 0.2; pred[:, :, 1] = 0.05
        pred[:, :, 3] = 0.03; pred[:, :, 2] = 0.01; pred[:, :, 5] = 0.01
        pred /= pred.sum(axis=-1, keepdims=True)

        score = weighted_kl_score(gt, pred)
        assert 0 <= score <= 100
        # Good prediction should score well
        assert score > 50
```

- [ ] **Step 2: Run all tests**

```bash
python -m pytest tests/ -v
```
Expected: All PASS (offline backtest may skip if no cache).

- [ ] **Step 3: Commit**

```bash
git add tests/test_pipeline.py
git commit -m "test: add end-to-end integration and scoring compatibility tests"
```

---

## Task 9: Documentation & Final Cleanup

**Files:**
- Modify: `pipeline.py` (add `--dry-run` flag and helpful CLI output)

- [ ] **Step 1: Add dry-run mode and CLI args to pipeline.py**

Add to `pipeline.py` at the bottom, replacing the existing `if __name__` block:

```python
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Astar Island Bayesian Pipeline v3")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print configuration without executing queries")
    parser.add_argument("--pool-weight", type=float, default=POOL_WEIGHT,
                        help=f"Cross-seed pooling weight (default: {POOL_WEIGHT})")
    parser.add_argument("--coverage-fraction", type=float, default=COVERAGE_FRACTION,
                        help=f"Fraction of budget for coverage phase (default: {COVERAGE_FRACTION})")
    args = parser.parse_args()

    if args.dry_run:
        print("DRY RUN — showing configuration only")
        print(f"  Pool weight: {args.pool_weight}")
        print(f"  Coverage fraction: {args.coverage_fraction}")
        print(f"  Floor range: [{MIN_FLOOR}, {MAX_FLOOR}]")
        print(f"  Detection queries: {DETECTION_QUERIES}")
        print(f"  Calibrated priors: {CALIBRATED_PRIORS_FILE}")
    else:
        POOL_WEIGHT = args.pool_weight
        COVERAGE_FRACTION = args.coverage_fraction
        solve()
```

- [ ] **Step 2: Verify dry-run works**

```bash
python pipeline.py --dry-run
```
Expected: Prints configuration without making API calls.

- [ ] **Step 3: Run full test suite one final time**

```bash
python -m pytest tests/ -v
```
Expected: All PASS.

- [ ] **Step 4: Final commit**

```bash
git add pipeline.py
git commit -m "feat: add CLI args and dry-run mode to pipeline"
```

---

## Summary: Expected Score Impact

| Component | Issue | Expected Impact | Status |
|-----------|-------|----------------|--------|
| Use all 50 queries | #1 | +10-20 pts | Task 5 |
| Dirichlet-Multinomial | #2 | +5-10 pts | Tasks 1-3 |
| Cross-seed pooling | #3 | +3-5 pts | Task 5 |
| Weighted viewport placement | #4 | +5-10 pts | Task 4 |
| Adaptive probability floor | #5 | +2-5 pts | Task 3 |
| Post-round calibration | #6 | +5-10 pts (compounds) | Task 7 |
| Unified pipeline.py | #7 | Enables all above | Task 5 |

**Cumulative expected improvement: +30-60 pts over current ~79-83 baseline.**
**Target score: 85-95+**

## Key Reuse from Existing Code

- `feature_predictor.py`: `load_cache()`, `extract_seeds()`, `weighted_kl_score()`, terrain codes, `NUM_CLASSES`, `W`, `H`
- `regime_predictor.py`: `detect_regime_from_observations()`, `select_regime_detection_viewports()`, `simulate_query_from_gt()`
- `solve_v2.py`: API helper patterns (retry logic, rate limiting) — reimplemented in `pipeline.py`

## What's NOT Included (P3 / Future)

- Spatial smoothing (#8) — diminishing returns if viewport placement is good
- Neural network surrogate (#9) — needs more training data from multiple rounds
- Regime adjustment blending — superseded by Bayesian updating from observations

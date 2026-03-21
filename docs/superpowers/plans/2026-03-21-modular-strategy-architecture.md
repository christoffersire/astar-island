# Modular Strategy Architecture — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Restructure the monolithic Astar Island codebase into `core/`, `components/`, `strategies/`, `simulation/`, `evaluation/` packages with a Strategy ABC interface and unified backtest verification.

**Architecture:** Bottom-up build: `core/` first (zero deps), then `components/` (depends on core), then `strategies/` (depends on both), then `evaluation/` (depends on strategies). Each layer is tested before building the next. Work happens in a separate worktree branched from `torbjorn/test`.

**Tech Stack:** Python 3.11+, numpy, scipy, pytest. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-03-21-modular-strategy-architecture-design.md`

---

## File Structure

### New files to create

**core/**
- `core/__init__.py` — Package init, re-exports key types
- `core/types.py` — Constants, MapAnalysis, Observation, PredictionResult dataclasses
- `core/grid.py` — `analyze_map()`, `extract_context()`, `compute_cell_context()`, `is_dynamic()`
- `core/api.py` — `AstarAPI` class (deduplicated from 3 solvers)
- `core/scoring.py` — `kl_divergence()`, `entropy()`, `weighted_kl_score()`

**components/**
- `components/__init__.py` — Package init
- `components/feature_lookup.py` — From `feature_predictor.py` + `feature_predictor_v2.py`
- `components/bayesian_predictor.py` — From `bayesian_predictor.py` (cleaned imports)
- `components/markov_predictor.py` — From `markov_predictor.py` (cleaned imports)
- `components/regime_detection.py` — From `regime_predictor.py` + `beta_regime.py`
- `components/viewport_planning.py` — From `viewport_planner.py` (cleaned imports)
- `components/post_processing.py` — Floor enforcement, smoothing, normalization

**strategies/**
- `strategies/__init__.py` — Package init
- `strategies/base.py` — Strategy ABC with `__init__`, `recommended_for`, `query_budget`, `predict`
- `strategies/registry.py` — `list_strategies()`, `get_strategy()`, `rank_strategies()`
- `strategies/v3_regime.py` — V3Strategy wrapping `solve_v2_r13.py` logic
- `strategies/v5_bayesian.py` — V5Strategy wrapping `pipeline.py` logic
- `strategies/v7/__init__.py` — V7 sub-package init
- `strategies/v7/strategy.py` — V7Strategy class
- `strategies/v7/scenario_scorer.py` — From `scenario_scorer.py`
- `strategies/v7/ensemble_blender.py` — From `ensemble_blender.py` (minus floor)
- `strategies/v7/replay_scenarios.py` — From `replay_scenarios.py` (scenario generation)
- `strategies/v7/adaptive_planner.py` — From `adaptive_planner.py`

**simulation/**
- `simulation/__init__.py` — Package init
- `simulation/local_sim.py` — From `local_sim.py` (cleaned imports to use `core.types`)
- `simulation/local_sim_jax.py` — From `local_sim_jax.py` (cleaned imports to use `core.types`)
- `simulation/replay_db.py` — From `replay_scenarios.py` (`build_replay_transition_table`)

**evaluation/**
- `evaluation/__init__.py` — Package init
- `evaluation/backtest.py` — Unified leave-one-round-out framework
- `evaluation/compare.py` — Head-to-head strategy comparison

**tests/**
- `tests/test_core_types.py`
- `tests/test_core_grid.py`
- `tests/test_core_scoring.py`
- `tests/test_core_api.py`
- `tests/test_components_feature_lookup.py`
- `tests/test_components_regime_detection.py`
- `tests/test_components_post_processing.py`
- `tests/test_strategy_interface.py`
- `tests/test_strategy_v3.py`
- `tests/test_strategy_v5.py`
- `tests/test_strategy_v7.py`
- `tests/test_evaluation_backtest.py`
- `tests/test_registry.py`

**data/**
- `data/ground_truth/cache.json` — Moved from `data/ground_truth_cache.json`
- `data/results/backtest/` — New directory
- `data/results/rounds/` — New directory

---

## Task 1: Setup — Worktree + Directory Skeleton

**Files:**
- Create: `core/__init__.py`, `components/__init__.py`, `strategies/__init__.py`, `strategies/v7/__init__.py`, `simulation/__init__.py`, `evaluation/__init__.py`
- Move: `data/ground_truth_cache.json` → `data/ground_truth/cache.json`
- Create: `data/results/backtest/.gitkeep`, `data/results/rounds/.gitkeep`

- [ ] **Step 1: Create worktree branch**

```bash
git worktree add ../astar-island-modular torbjorn/test -b torbjorn/modular-restructure
cd ../astar-island-modular
```

All subsequent work happens in this worktree.

- [ ] **Step 2: Create package directories with empty `__init__.py`**

```bash
mkdir -p core components strategies/v7 simulation evaluation
touch core/__init__.py components/__init__.py strategies/__init__.py
touch strategies/v7/__init__.py simulation/__init__.py evaluation/__init__.py
```

- [ ] **Step 3: Move ground truth cache**

```bash
mkdir -p data/ground_truth data/results/backtest data/results/rounds
cp data/ground_truth_cache.json data/ground_truth/cache.json
touch data/results/backtest/.gitkeep data/results/rounds/.gitkeep
```

Keep the old file in place (old root scripts depend on it).

- [ ] **Step 4: Commit skeleton**

```bash
git add core/ components/ strategies/ simulation/ evaluation/ data/ground_truth/ data/results/
git commit -m "chore: create package skeleton for modular restructure"
```

---

## Task 2: `core/types.py` — Constants and Data Classes

**Files:**
- Create: `core/types.py`
- Test: `tests/test_core_types.py`
- Source: `shared_types.py:1-96`, `feature_predictor.py:13-26`

- [ ] **Step 1: Write test for constants and dataclasses**

```python
# tests/test_core_types.py
import numpy as np
from core.types import (
    NUM_CLASSES, W, H, VP_SIZE,
    OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN,
    TERRAIN_TO_CLASS, DIRS8,
    MapAnalysis, Observation, PredictionResult,
)


def test_constants():
    assert NUM_CLASSES == 6
    assert W == 40 and H == 40
    assert VP_SIZE == 15


def test_terrain_to_class_maps_ocean_plains_empty_to_zero():
    assert TERRAIN_TO_CLASS[OCEAN] == 0
    assert TERRAIN_TO_CLASS[PLAINS] == 0
    assert TERRAIN_TO_CLASS[EMPTY] == 0


def test_terrain_to_class_maps_others():
    assert TERRAIN_TO_CLASS[SETTLEMENT] == 1
    assert TERRAIN_TO_CLASS[PORT] == 2
    assert TERRAIN_TO_CLASS[RUIN] == 3
    assert TERRAIN_TO_CLASS[FOREST] == 4
    assert TERRAIN_TO_CLASS[MOUNTAIN] == 5


def test_map_analysis_creation():
    ma = MapAnalysis(
        n_settlements=10, n_ports=2, n_forests=50,
        settlement_clusters=[3, 2, 1], all_isolated=False,
        coastal_settlements=4,
        terrain_distribution={0: 0.3, 4: 0.5},
        quadrant_balance=np.array([3, 2, 4, 1]),
    )
    assert ma.n_settlements == 10
    assert ma.all_isolated is False


def test_observation_defaults():
    obs = Observation(vx=0, vy=0, vw=15, vh=15, grid=[[0]*15]*15)
    assert obs.seed_index == 0


def test_prediction_result_defaults():
    pr = PredictionResult(predictions=[np.zeros((40, 40, 6))])
    assert pr.regime_detected is None
    assert pr.queries_used == 0
    assert pr.metadata == {}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_core_types.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'core.types'`

- [ ] **Step 3: Write `core/types.py`**

Extract constants from `shared_types.py:9-26` and dataclasses. The `Scenario` and `ScoredEnsemble` types stay v7-specific (they move to `strategies/v7/` later). `Observation` uses same fields as `shared_types.py:78-85` but belongs in core since all strategies use it.

```python
# core/types.py
"""Shared types and constants for the Astar Island competition.

Single source of truth for terrain codes, grid dimensions, and data structures
used across all packages. No internal imports.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field

# Grid constants
NUM_CLASSES = 6
W, H = 40, 40
VP_SIZE = 15

# Terrain codes
OCEAN = 10
PLAINS = 11
EMPTY = 0
SETTLEMENT = 1
PORT = 2
RUIN = 3
FOREST = 4
MOUNTAIN = 5

# Map raw terrain codes to class indices [0..5]
# Ocean (10), Plains (11), Empty (0) all map to class 0
TERRAIN_TO_CLASS = {0: 0, 10: 0, 11: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}

# 8-directional neighbor offsets (dy, dx)
DIRS8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


@dataclass
class MapAnalysis:
    """Result of analyzing a round's initial grid."""
    n_settlements: int
    n_ports: int
    n_forests: int
    settlement_clusters: list           # list of cluster sizes
    all_isolated: bool
    coastal_settlements: int
    terrain_distribution: dict          # class -> fraction
    quadrant_balance: np.ndarray        # (4,) settlement counts per quadrant


@dataclass
class Observation:
    """One viewport observation from the API or mock."""
    vx: int
    vy: int
    vw: int
    vh: int
    grid: list                          # raw terrain codes [vh][vw]
    seed_index: int = 0


@dataclass
class PredictionResult:
    """Output of a strategy's predict() method."""
    predictions: list                   # list of (H, W, NUM_CLASSES) arrays
    regime_detected: str | None = None
    survival_rate_observed: float | None = None
    queries_used: int = 0
    metadata: dict = field(default_factory=dict)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_core_types.py -v`
Expected: All 6 tests PASS

- [ ] **Step 5: Commit**

```bash
git add core/types.py tests/test_core_types.py
git commit -m "feat(core): add types.py with shared constants and dataclasses"
```

---

## Task 3: `core/grid.py` — Grid Analysis and Context Extraction

**Files:**
- Create: `core/grid.py`
- Test: `tests/test_core_grid.py`
- Source: `shared_types.py:29-61` (`extract_context`, `is_dynamic`), `bayesian_predictor.py:112-185` (`compute_cell_context`)

- [ ] **Step 1: Write tests**

```python
# tests/test_core_grid.py
import numpy as np
from core.types import OCEAN, MOUNTAIN, SETTLEMENT, FOREST, PLAINS, EMPTY, PORT
from core.grid import is_dynamic, extract_context, compute_cell_context, analyze_map


def test_is_dynamic_static_cells():
    assert not is_dynamic(OCEAN)
    assert not is_dynamic(MOUNTAIN)


def test_is_dynamic_dynamic_cells():
    assert is_dynamic(SETTLEMENT)
    assert is_dynamic(FOREST)
    assert is_dynamic(PLAINS)
    assert is_dynamic(EMPTY)


def test_extract_context_isolated_settlement():
    # 3x3 grid: settlement in center, all empty around it
    grid = np.full((3, 3), EMPTY)
    grid[1, 1] = SETTLEMENT
    ctx = extract_context(grid, 1, 1)
    terrain_class, n_settl, n_forest, is_coastal = ctx
    assert terrain_class == 1  # SETTLEMENT -> class 1
    assert n_settl == 0        # no settlement neighbors
    assert n_forest == 0
    assert not is_coastal


def test_extract_context_coastal_forest():
    grid = np.full((3, 3), EMPTY)
    grid[0, 0] = OCEAN
    grid[1, 1] = FOREST
    ctx = extract_context(grid, 1, 1)
    _, _, _, is_coastal = ctx
    assert is_coastal


def test_extract_context_edge_is_coastal():
    grid = np.full((3, 3), EMPTY)
    grid[0, 0] = SETTLEMENT
    ctx = extract_context(grid, 0, 0)
    _, _, _, is_coastal = ctx
    assert is_coastal  # edge cells are coastal


def test_compute_cell_context_returns_dict():
    grid = np.full((5, 5), EMPTY)
    grid[2, 2] = SETTLEMENT
    ctx = compute_cell_context(grid, 2, 2)
    assert isinstance(ctx, dict)
    assert "adjacent_settlements" in ctx
    assert "is_coastal" in ctx


def test_analyze_map_basic():
    grid = np.full((40, 40), EMPTY)
    grid[5, 5] = SETTLEMENT
    grid[20, 20] = SETTLEMENT
    grid[10, 10] = FOREST
    grid[0, :] = OCEAN
    result = analyze_map(grid)
    assert result.n_settlements == 2
    assert result.n_ports == 0
    assert result.n_forests == 1
    assert result.all_isolated is True  # settlements not adjacent
    assert len(result.terrain_distribution) > 0
    assert result.quadrant_balance.shape == (4,)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_core_grid.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'core.grid'`

- [ ] **Step 3: Write `core/grid.py`**

Extract `is_dynamic` and `extract_context` from `shared_types.py:29-61`. Extract `compute_cell_context` from `bayesian_predictor.py:112-185`. Write new `analyze_map()`.

```python
# core/grid.py
"""Grid analysis utilities for Astar Island.

Provides map analysis, cell context extraction, and terrain classification.
No internal imports beyond core.types.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from core.types import (
    NUM_CLASSES, W, H,
    OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN,
    TERRAIN_TO_CLASS, DIRS8,
    MapAnalysis,
)


def is_dynamic(terrain_code: int) -> bool:
    """True if this terrain code can change (not ocean or mountain)."""
    return terrain_code not in (OCEAN, MOUNTAIN)


def extract_context(initial_grid: np.ndarray, x: int, y: int) -> tuple:
    """Extract cell context tuple for transition table lookup.

    Returns: (terrain_class, n_settlement_neighbors, n_forest_neighbors, is_coastal)
    """
    grid = initial_grid if isinstance(initial_grid, np.ndarray) else np.asarray(initial_grid)
    h, w = grid.shape
    terrain = int(grid[y, x])
    terrain_class = TERRAIN_TO_CLASS.get(terrain, 0)

    n_settlement = 0
    n_forest = 0
    is_coastal = False

    for dy, dx in DIRS8:
        ny, nx = y + dy, x + dx
        if 0 <= ny < h and 0 <= nx < w:
            nb = int(grid[ny, nx])
            if nb in (SETTLEMENT, PORT):
                n_settlement += 1
            elif nb == FOREST:
                n_forest += 1
            elif nb == OCEAN:
                is_coastal = True
        else:
            is_coastal = True  # map edge

    return (terrain_class, n_settlement, n_forest, is_coastal)


def compute_cell_context(grid, x: int, y: int) -> dict:
    """Compute contextual features for cell (x, y) on the initial grid.

    Extracted from bayesian_predictor.py. Used by components/bayesian_predictor.py
    and components/viewport_planning.py.

    Returns dict with keys:
        adjacent_forests, adjacent_ocean, adjacent_settlements,
        adjacent_mountains, is_coastal, dist_to_nearest_settlement,
        nearby_settlement_count, is_isolated.
    """
    h = len(grid)
    w = len(grid[0]) if h > 0 else 0

    adj_forests = 0
    adj_ocean = 0
    adj_settlements = 0
    adj_mountains = 0

    for dy, dx in DIRS8:
        ny, nx = y + dy, x + dx
        if 0 <= ny < h and 0 <= nx < w:
            nb = grid[ny][nx] if isinstance(grid[ny], list) else int(grid[ny, nx])
            if nb == FOREST:
                adj_forests += 1
            elif nb == OCEAN:
                adj_ocean += 1
            elif nb in (SETTLEMENT, PORT):
                adj_settlements += 1
            elif nb == MOUNTAIN:
                adj_mountains += 1

    is_coastal = adj_ocean > 0

    # Nearby settlement count (Chebyshev radius 3)
    nearby = 0
    min_dist = 999
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            if dy == 0 and dx == 0:
                continue
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w:
                val = grid[ny][nx] if isinstance(grid[ny], list) else int(grid[ny, nx])
                if val in (SETTLEMENT, PORT):
                    nearby += 1
                    dist = max(abs(dy), abs(dx))
                    min_dist = min(min_dist, dist)

    if min_dist == 999:
        min_dist = -1

    return {
        "adjacent_forests": adj_forests,
        "adjacent_ocean": adj_ocean,
        "adjacent_settlements": adj_settlements,
        "adjacent_mountains": adj_mountains,
        "is_coastal": is_coastal,
        "dist_to_nearest_settlement": min_dist,
        "nearby_settlement_count": nearby,
        "is_isolated": nearby <= 1,
    }


def analyze_map(grid: np.ndarray) -> MapAnalysis:
    """Full map analysis: settlement patterns, terrain distribution, clustering.

    Args:
        grid: 2D array of terrain codes, shape (H, W).

    Returns:
        MapAnalysis dataclass with settlement counts, clustering info,
        terrain distribution, and quadrant balance.
    """
    grid = np.asarray(grid)
    h, w = grid.shape

    # Count terrain types
    n_settlements = int(np.sum(grid == SETTLEMENT))
    n_ports = int(np.sum(grid == PORT))
    n_forests = int(np.sum(grid == FOREST))

    # Terrain distribution by class
    terrain_dist = {}
    total_cells = h * w
    for code, cls in TERRAIN_TO_CLASS.items():
        count = int(np.sum(grid == code))
        if count > 0:
            terrain_dist[cls] = terrain_dist.get(cls, 0) + count / total_cells

    # Settlement clustering via BFS
    settl_mask = (grid == SETTLEMENT) | (grid == PORT)
    visited = np.zeros_like(settl_mask)
    clusters = []

    for y in range(h):
        for x in range(w):
            if settl_mask[y, x] and not visited[y, x]:
                # BFS flood fill
                cluster_size = 0
                queue = deque([(y, x)])
                visited[y, x] = True
                while queue:
                    cy, cx = queue.popleft()
                    cluster_size += 1
                    for dy, dx in DIRS8:
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < h and 0 <= nx < w and settl_mask[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            queue.append((ny, nx))
                clusters.append(cluster_size)

    all_isolated = all(c == 1 for c in clusters) if clusters else True

    # Coastal settlements
    coastal_settlements = 0
    for y in range(h):
        for x in range(w):
            if settl_mask[y, x]:
                for dy, dx in DIRS8:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w:
                        if int(grid[ny, nx]) == OCEAN:
                            coastal_settlements += 1
                            break

    # Quadrant balance (TL, TR, BL, BR)
    mid_y, mid_x = h // 2, w // 2
    quad = np.zeros(4, dtype=np.int32)
    for y in range(h):
        for x in range(w):
            if settl_mask[y, x]:
                qi = (1 if x >= mid_x else 0) + (2 if y >= mid_y else 0)
                quad[qi] += 1

    return MapAnalysis(
        n_settlements=n_settlements,
        n_ports=n_ports,
        n_forests=n_forests,
        settlement_clusters=clusters,
        all_isolated=all_isolated,
        coastal_settlements=coastal_settlements,
        terrain_distribution=terrain_dist,
        quadrant_balance=quad,
    )
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_core_grid.py -v`
Expected: All 7 tests PASS

- [ ] **Step 5: Commit**

```bash
git add core/grid.py tests/test_core_grid.py
git commit -m "feat(core): add grid.py with analyze_map, extract_context, compute_cell_context"
```

---

## Task 4: `core/scoring.py` — Competition Metric

**Files:**
- Create: `core/scoring.py`
- Test: `tests/test_core_scoring.py`
- Source: `feature_predictor.py:74-93`

- [ ] **Step 1: Write tests**

```python
# tests/test_core_scoring.py
import numpy as np
from core.scoring import entropy, kl_divergence, weighted_kl_score


def test_entropy_uniform():
    p = np.array([0.25, 0.25, 0.25, 0.25])
    assert abs(entropy(p) - np.log(4)) < 1e-6


def test_entropy_deterministic():
    p = np.array([1.0, 0.0, 0.0, 0.0])
    assert entropy(p) < 1e-6


def test_kl_divergence_identical():
    p = np.array([0.5, 0.3, 0.2])
    assert kl_divergence(p, p) < 1e-6


def test_kl_divergence_different():
    p = np.array([0.9, 0.05, 0.05])
    q = np.array([0.33, 0.33, 0.34])
    assert kl_divergence(p, q) > 0


def test_weighted_kl_score_perfect():
    # Perfect prediction should score ~100
    gt = np.random.dirichlet([1]*6, size=(40, 40))
    score = weighted_kl_score(gt, gt)
    assert score > 99.0


def test_weighted_kl_score_range():
    gt = np.random.dirichlet([1]*6, size=(40, 40))
    pred = np.ones((40, 40, 6)) / 6  # uniform
    score = weighted_kl_score(gt, pred)
    assert 0 <= score <= 100
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_core_scoring.py -v`
Expected: FAIL

- [ ] **Step 3: Write `core/scoring.py`**

Direct extraction from `feature_predictor.py:74-93`.

```python
# core/scoring.py
"""Competition scoring metrics for Astar Island.

Score = 100 * exp(-3 * weighted_KL), where KL is weighted by entropy
of the ground truth. Higher is better.
"""
import numpy as np


def entropy(p: np.ndarray) -> np.ndarray:
    """Shannon entropy. Works on single vectors or (H,W,C) arrays."""
    p_safe = np.maximum(p, 1e-10)
    return -np.sum(p_safe * np.log(p_safe), axis=-1)


def kl_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """KL(p || q) with epsilon floor. Works on single vectors or arrays."""
    p_safe = np.maximum(p, 1e-10)
    q_safe = np.maximum(q, 1e-10)
    return np.sum(p_safe * np.log(p_safe / q_safe), axis=-1)


def weighted_kl_score(ground_truth: np.ndarray, prediction: np.ndarray) -> float:
    """Competition metric: 100 * exp(-3 * weighted_KL).

    Entropy-weighted so high-entropy cells (contested settlements) dominate scoring.
    Returns float in [0, 100].
    """
    kl = kl_divergence(ground_truth, prediction)
    ent = entropy(ground_truth)
    mask = ent > 0.01
    if mask.sum() == 0:
        return 100.0
    weighted_kl = np.average(kl[mask], weights=ent[mask])
    return float(max(0, min(100, 100 * np.exp(-3 * weighted_kl))))
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_core_scoring.py -v`
Expected: All 6 tests PASS

- [ ] **Step 5: Commit**

```bash
git add core/scoring.py tests/test_core_scoring.py
git commit -m "feat(core): add scoring.py with KL divergence and competition metric"
```

---

## Task 5: `core/api.py` — Shared API Client

**Files:**
- Create: `core/api.py`
- Test: `tests/test_core_api.py`
- Source: `solve_v2_r13.py:34-98`, `pipeline_v7.py:49-99`

- [ ] **Step 1: Write tests**

```python
# tests/test_core_api.py
from unittest.mock import patch, MagicMock
from core.api import AstarAPI


def test_api_init_from_env():
    with patch.dict("os.environ", {"AINM_TOKEN": "test-token"}):
        api = AstarAPI()
        assert api.session.headers["Authorization"] == "Bearer test-token"


def test_api_init_explicit_token():
    api = AstarAPI(token="explicit-token")
    assert api.session.headers["Authorization"] == "Bearer explicit-token"


def test_simulate_params():
    api = AstarAPI(token="t")
    with patch.object(api.session, "post") as mock_post:
        mock_post.return_value = MagicMock(status_code=200, json=lambda: {"grid": []})
        api.simulate("round-1", 0, 5, 10, 15, 15)
        call_json = mock_post.call_args[1]["json"]
        assert call_json["round_id"] == "round-1"
        assert call_json["seed_index"] == 0
        assert call_json["viewport_x"] == 5
        assert call_json["viewport_y"] == 10
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_core_api.py -v`
Expected: FAIL

- [ ] **Step 3: Write `core/api.py`**

Consolidate API helpers from `solve_v2_r13.py:34-98` and `pipeline_v7.py:49-99`. Unify the viewport parameter names (v3 uses `viewport_w`/`viewport_h`, v7 uses `viewport_width`/`viewport_height`). Use the v3 convention since that's the one that's been tested live.

```python
# core/api.py
"""Shared API client for the Astar Island competition.

Consolidates duplicated API code from solve_v2_r13.py, pipeline.py, pipeline_v7.py.
"""
import os
import time

import numpy as np
import requests


BASE_URL = "https://api.ainm.no"


class AstarAPI:
    """API client for the Astar Island competition."""

    def __init__(self, token: str | None = None, base_url: str = BASE_URL):
        self.base_url = base_url
        self.session = requests.Session()
        token = token or os.environ.get("AINM_TOKEN", "")
        self.session.headers["Authorization"] = f"Bearer {token}"

    def get_active_round(self) -> dict:
        """Get the currently active round."""
        resp = self.session.get(f"{self.base_url}/astar-island/rounds")
        resp.raise_for_status()
        for r in resp.json():
            if r.get("status") == "active":
                return r
        raise RuntimeError("No active round found")

    def get_round_detail(self, round_id: str) -> dict:
        """Get full round details including initial_states."""
        resp = self.session.get(f"{self.base_url}/astar-island/rounds/{round_id}")
        resp.raise_for_status()
        return resp.json()

    def get_budget(self) -> dict:
        """Get current query budget."""
        resp = self.session.get(f"{self.base_url}/astar-island/budget")
        resp.raise_for_status()
        return resp.json()

    def simulate(self, round_id: str, seed_index: int,
                 vx: int, vy: int, vw: int = 15, vh: int = 15) -> dict:
        """Query the simulation API. Retries on 429."""
        for attempt in range(5):
            resp = self.session.post(f"{self.base_url}/astar-island/simulate", json={
                "round_id": round_id,
                "seed_index": seed_index,
                "viewport_x": vx,
                "viewport_y": vy,
                "viewport_w": vw,
                "viewport_h": vh,
            })
            if resp.status_code == 429:
                time.sleep(2 ** attempt)
                continue
            resp.raise_for_status()
            return resp.json()
        resp.raise_for_status()

    def submit(self, round_id: str, seed_index: int,
               prediction: np.ndarray) -> dict:
        """Submit predictions. Retries on 429."""
        for attempt in range(5):
            resp = self.session.post(f"{self.base_url}/astar-island/submit", json={
                "round_id": round_id,
                "seed_index": seed_index,
                "prediction": prediction.tolist(),
            })
            if resp.status_code == 429:
                time.sleep(2 ** attempt)
                continue
            resp.raise_for_status()
            return resp.json()
        resp.raise_for_status()

    def save_and_submit(self, round_id: str, seed_index: int,
                        prediction: np.ndarray,
                        save_dir: str = "predictions") -> dict:
        """Save prediction to disk and submit to API."""
        save_path = os.path.join(save_dir, round_id)
        os.makedirs(save_path, exist_ok=True)
        np.save(os.path.join(save_path, f"seed_{seed_index}.npy"), prediction)
        return self.submit(round_id, seed_index, prediction)
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_core_api.py -v`
Expected: All 3 tests PASS

- [ ] **Step 5: Commit**

```bash
git add core/api.py tests/test_core_api.py
git commit -m "feat(core): add api.py with deduplicated AstarAPI client"
```

---

## Task 6: `core/__init__.py` — Re-exports

**Files:**
- Modify: `core/__init__.py`

- [ ] **Step 1: Write `core/__init__.py`**

```python
# core/__init__.py
"""Core package — shared types, grid analysis, scoring, and API client.

This package has no internal dependencies beyond standard library + numpy.
"""
from core.types import (
    NUM_CLASSES, W, H, VP_SIZE,
    OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN,
    TERRAIN_TO_CLASS, DIRS8,
    MapAnalysis, Observation, PredictionResult,
)
from core.grid import is_dynamic, extract_context, compute_cell_context, analyze_map
from core.scoring import entropy, kl_divergence, weighted_kl_score

__all__ = [
    "NUM_CLASSES", "W", "H", "VP_SIZE",
    "OCEAN", "PLAINS", "EMPTY", "SETTLEMENT", "PORT", "RUIN", "FOREST", "MOUNTAIN",
    "TERRAIN_TO_CLASS", "DIRS8",
    "MapAnalysis", "Observation", "PredictionResult",
    "is_dynamic", "extract_context", "compute_cell_context", "analyze_map",
    "entropy", "kl_divergence", "weighted_kl_score",
]
```

- [ ] **Step 2: Verify all core tests still pass**

Run: `pytest tests/test_core_*.py -v`
Expected: All tests PASS

- [ ] **Step 3: Commit**

```bash
git add core/__init__.py
git commit -m "feat(core): add __init__.py with re-exports"
```

---

## Task 7: `components/feature_lookup.py` — Feature-Based Prediction

**Files:**
- Create: `components/feature_lookup.py`
- Test: `tests/test_components_feature_lookup.py`
- Source: `feature_predictor.py:32-216`, `feature_predictor_v2.py`

- [ ] **Step 1: Write tests**

```python
# tests/test_components_feature_lookup.py
import json
import numpy as np
import pytest
from core.types import NUM_CLASSES, H, W, SETTLEMENT, EMPTY, OCEAN, MOUNTAIN
from components.feature_lookup import (
    load_cache, extract_seeds, normalize_pred,
    build_feature_lookup, build_terrain_baseline, predict_feature_lookup,
)


def test_normalize_pred_floors_and_sums():
    pred = np.zeros((2, 2, 6))
    pred[0, 0, 0] = 1.0  # one-hot
    result = normalize_pred(pred)
    assert np.all(result >= 0.01)
    np.testing.assert_allclose(result.sum(axis=-1), 1.0, atol=1e-6)


def test_build_feature_lookup_returns_dict():
    # Minimal synthetic seed
    grid = np.full((H, W), EMPTY, dtype=int).tolist()
    gt = np.ones((H, W, NUM_CLASSES)) / NUM_CLASSES
    seeds = [{"initial_grid": grid, "ground_truth": gt, "round_id": "test"}]
    lookup = build_feature_lookup(seeds)
    assert isinstance(lookup, dict)
    assert len(lookup) > 0


def test_predict_feature_lookup_shape():
    grid = np.full((H, W), EMPTY, dtype=int).tolist()
    gt = np.ones((H, W, NUM_CLASSES)) / NUM_CLASSES
    seeds = [{"initial_grid": grid, "ground_truth": gt, "round_id": "test"}]
    lookup = build_feature_lookup(seeds)
    baseline = build_terrain_baseline(seeds)
    pred = predict_feature_lookup(grid, lookup, baseline)
    assert pred.shape == (H, W, NUM_CLASSES)
    np.testing.assert_allclose(pred.sum(axis=-1), 1.0, atol=1e-6)


@pytest.mark.skipif(
    not __import__("os").path.exists("data/ground_truth/cache.json"),
    reason="No ground truth cache available"
)
def test_load_real_cache():
    cache = load_cache("data/ground_truth/cache.json")
    seeds = extract_seeds(cache)
    assert len(seeds) > 0
    assert "initial_grid" in seeds[0]
    assert "ground_truth" in seeds[0]
    assert "round_id" in seeds[0]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_components_feature_lookup.py -v`
Expected: FAIL

- [ ] **Step 3: Write `components/feature_lookup.py`**

Copy functions from `feature_predictor.py:32-216`. Replace local constants with imports from `core.types`. Include `extract_cell_features` as internal helper. Also bring in `feature_predictor_v2.py` functions, fixing internal import of `extract_cell_features` to use the local copy.

The file consolidates:
- `load_cache()` (from `feature_predictor.py:32-34`, updated default path)
- `extract_seeds()` (from `feature_predictor.py:37-52`)
- `normalize_pred()` (from `feature_predictor.py:55-58`)
- `extract_cell_features()` (from `feature_predictor.py:134-163`)
- `build_feature_lookup()` (from `feature_predictor.py:166-183`)
- `build_terrain_baseline()` (from `feature_predictor.py:98-115`)
- `predict_feature_lookup()` (from `feature_predictor.py:186-216`)
- `predict_terrain_baseline()` (from `feature_predictor.py:118-129`)
- `build_feature_lookup_v2()` (from `feature_predictor_v2.py`)
- `predict_feature_lookup_v2()` (from `feature_predictor_v2.py`)

All constants imported from `core.types`. All internal helpers (`_neighbors`, `extract_cell_features`) stay in this file.

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_components_feature_lookup.py -v`
Expected: All tests PASS

- [ ] **Step 5: Commit**

```bash
git add components/feature_lookup.py tests/test_components_feature_lookup.py
git commit -m "feat(components): add feature_lookup.py with v1+v2 feature tables"
```

---

## Task 8: `components/regime_detection.py` — Regime Classification

**Files:**
- Create: `components/regime_detection.py`
- Test: `tests/test_components_regime_detection.py`
- Source: `regime_predictor.py:43-233`, `beta_regime.py:1-99`

- [ ] **Step 1: Write tests**

```python
# tests/test_components_regime_detection.py
import numpy as np
from core.types import SETTLEMENT, PORT, EMPTY, H, W
from components.regime_detection import (
    classify_round_regime,
    select_regime_detection_viewports,
    BetaRegimeEstimator,
)


def test_classify_survival():
    # Mock seeds where settlements survive at ~40%
    grid = np.full((H, W), EMPTY, dtype=int).tolist()
    grid[5][5] = SETTLEMENT
    gt = np.zeros((H, W, 6))
    gt[:, :, 0] = 1.0  # mostly empty
    gt[5, 5, 1] = 0.4  # 40% survival
    gt[5, 5, 0] = 0.6
    seeds = [{"initial_grid": grid, "ground_truth": gt, "round_id": "test"}]
    regime, _ = classify_round_regime(seeds)
    assert regime == "survival"


def test_classify_collapse():
    grid = np.full((H, W), EMPTY, dtype=int).tolist()
    grid[5][5] = SETTLEMENT
    gt = np.zeros((H, W, 6))
    gt[:, :, 0] = 1.0
    gt[5, 5, 1] = 0.02  # 2% survival
    gt[5, 5, 0] = 0.98
    seeds = [{"initial_grid": grid, "ground_truth": gt, "round_id": "test"}]
    regime, _ = classify_round_regime(seeds)
    assert regime == "collapse"


def test_select_viewports_returns_tuples():
    grid = np.full((H, W), EMPTY)
    grid[10, 10] = SETTLEMENT
    grid[30, 30] = SETTLEMENT
    viewports = select_regime_detection_viewports(grid, n_viewports=2)
    assert len(viewports) <= 2
    for vp in viewports:
        assert len(vp) == 4  # (vx, vy, vw, vh)


def test_detect_regime_from_observations():
    from components.regime_detection import detect_regime_from_observations
    grid = np.full((H, W), EMPTY, dtype=int).tolist()
    grid[5][5] = SETTLEMENT
    grid[6][5] = SETTLEMENT
    # Observation where settlements collapsed (turned empty)
    obs = [{"vx": 0, "vy": 0, "vw": 15, "vh": 15,
            "grid": [[EMPTY]*15 for _ in range(15)]}]
    regime, confidence, stats = detect_regime_from_observations(obs, grid)
    assert regime in ("survival", "collapse")
    assert isinstance(confidence, float)
    assert isinstance(stats, dict)


def test_beta_regime_estimator():
    est = BetaRegimeEstimator(mu_surv=0.40, mu_coll=0.04)
    est.update(10, 0, 10)  # 10 survived, 0 collapsed
    assert est.mean() > 0.5
    assert est.blend_weight() > 0.5


def test_beta_regime_collapse():
    est = BetaRegimeEstimator(mu_surv=0.40, mu_coll=0.04)
    est.update(0, 10, 10)  # 0 survived, 10 collapsed
    assert est.mean() < 0.3
    assert est.blend_weight() < 0.3
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_components_regime_detection.py -v`
Expected: FAIL

- [ ] **Step 3: Write `components/regime_detection.py`**

Merge `regime_predictor.py:43-233` (classification + detection + viewport selection) with `beta_regime.py:1-99` (BetaRegimeEstimator). Replace all constants with `core.types` imports. The `RegimePredictor` class (which depends on feature_lookup) is NOT included here — that's strategy-level orchestration and belongs in v3/v5 strategies.

Functions to include:
- `classify_round_regime()` from `regime_predictor.py:43-59`
- `detect_regime_from_observations()` from `regime_predictor.py:62-145`
- `select_regime_detection_viewports()` from `regime_predictor.py:199-233`
- `simulate_query_from_gt()` from `regime_predictor.py:238-259` (needed by backtest)
- `BetaRegimeEstimator` class from `beta_regime.py:18-99`

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_components_regime_detection.py -v`
Expected: All 5 tests PASS

- [ ] **Step 5: Commit**

```bash
git add components/regime_detection.py tests/test_components_regime_detection.py
git commit -m "feat(components): add regime_detection.py merging regime_predictor + beta_regime"
```

---

## Task 9: `components/post_processing.py` + `components/bayesian_predictor.py` + `components/markov_predictor.py` + `components/viewport_planning.py`

**Files:**
- Create: `components/post_processing.py`, `components/bayesian_predictor.py`, `components/markov_predictor.py`, `components/viewport_planning.py`
- Test: `tests/test_components_post_processing.py`
- Source: `ensemble_blender.py:97-107`, `pipeline.py:78`, `bayesian_predictor.py`, `markov_predictor.py`, `viewport_planner.py`

- [ ] **Step 1: Write post_processing tests**

```python
# tests/test_components_post_processing.py
import numpy as np
from components.post_processing import enforce_floor, normalize, spatial_smooth


def test_enforce_floor_minimum():
    pred = np.zeros((5, 5, 6))
    pred[:, :, 0] = 1.0
    result = enforce_floor(pred)
    assert np.all(result >= 0.005)
    np.testing.assert_allclose(result.sum(axis=-1), 1.0, atol=1e-6)


def test_normalize():
    pred = np.random.rand(5, 5, 6)
    result = normalize(pred)
    np.testing.assert_allclose(result.sum(axis=-1), 1.0, atol=1e-6)
    assert np.all(result >= 0.001)


def test_spatial_smooth_preserves_shape():
    pred = np.random.dirichlet([1]*6, size=(10, 10))
    result = spatial_smooth(pred, sigma=0.3)
    assert result.shape == pred.shape
    # Should still roughly sum to 1
    np.testing.assert_allclose(result.sum(axis=-1), 1.0, atol=0.01)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_components_post_processing.py -v`
Expected: FAIL

- [ ] **Step 3: Write `components/post_processing.py`**

```python
# components/post_processing.py
"""Shared post-processing: floor enforcement, smoothing, normalization."""
import numpy as np
from scipy.ndimage import gaussian_filter


def enforce_floor(pred: np.ndarray, min_floor: float = 0.005,
                  max_floor: float = 0.01) -> np.ndarray:
    """Entropy-scaled probability floor. From ensemble_blender.py _enforce_floor."""
    result = pred.copy()
    h, w = result.shape[:2]
    for y in range(h):
        for x in range(w):
            p = result[y, x]
            cell_ent = -np.sum(p * np.log(np.clip(p, 1e-10, 1.0)))
            floor = min_floor + (max_floor - min_floor) * min(cell_ent / 1.5, 1.0)
            result[y, x] = np.maximum(p, floor)
            result[y, x] /= result[y, x].sum()
    return result


def normalize(pred: np.ndarray, min_prob: float = 0.001) -> np.ndarray:
    """Floor + renormalize prediction array."""
    result = np.maximum(pred, min_prob)
    result /= result.sum(axis=-1, keepdims=True)
    return result


def spatial_smooth(pred: np.ndarray, sigma: float = 0.3) -> np.ndarray:
    """Gaussian smoothing per class channel, then renormalize."""
    result = pred.copy()
    for c in range(pred.shape[-1]):
        result[..., c] = gaussian_filter(pred[..., c], sigma=sigma)
    result = np.maximum(result, 1e-6)
    result /= result.sum(axis=-1, keepdims=True)
    return result
```

- [ ] **Step 4: Write `components/bayesian_predictor.py`**

Copy `bayesian_predictor.py` entirely, but:
- Remove constants (import from `core.types`)
- Remove `compute_cell_context` (import from `core.grid`)
- Keep `DirichletCell` and `BayesianGridPredictor` classes

- [ ] **Step 5: Write `components/markov_predictor.py`**

Copy `markov_predictor.py` entirely, replace constants with `core.types` imports.

- [ ] **Step 6: Write `components/viewport_planning.py`**

Copy `viewport_planner.py`, replace imports from `bayesian_predictor` with:
- Constants from `core.types`
- `compute_cell_context` from `core.grid`

- [ ] **Step 7: Run all tests**

Run: `pytest tests/test_components_post_processing.py -v`
Expected: All 3 tests PASS

Run: `python -c "from components.bayesian_predictor import DirichletCell, BayesianGridPredictor; print('OK')"`
Expected: `OK`

Run: `python -c "from components.viewport_planning import compute_importance_map, greedy_viewport_placement; print('OK')"`
Expected: `OK`

- [ ] **Step 8: Commit**

```bash
git add components/post_processing.py components/bayesian_predictor.py components/markov_predictor.py components/viewport_planning.py tests/test_components_post_processing.py
git commit -m "feat(components): add bayesian_predictor, markov, viewport_planning, post_processing"
```

---

## Task 10: `strategies/base.py` — Strategy ABC

**Files:**
- Create: `strategies/base.py`
- Test: `tests/test_strategy_interface.py`

- [ ] **Step 1: Write tests**

```python
# tests/test_strategy_interface.py
import numpy as np
import pytest
from strategies.base import Strategy
from core.types import MapAnalysis, PredictionResult


class MockStrategy(Strategy):
    name = "mock"
    description = "Test strategy"

    def recommended_for(self, map_analysis):
        return 0.5

    def query_budget(self):
        return (5, 10)

    def predict(self, round_id, initial_states, query_fn, budget):
        preds = [np.ones((40, 40, 6)) / 6 for _ in initial_states]
        return PredictionResult(predictions=preds, queries_used=0)


def test_strategy_init_defaults():
    s = MockStrategy()
    assert s.cache_path == "data/ground_truth/cache.json"
    assert s.replay_dir == "data/replays"
    assert s.train_round_ids is None


def test_strategy_init_with_train_round_ids():
    s = MockStrategy(train_round_ids=["round-1", "round-2"])
    assert s.train_round_ids == ["round-1", "round-2"]


def test_strategy_predict_returns_prediction_result():
    s = MockStrategy()
    result = s.predict("r1", [{"grid": [[0]*40]*40}], lambda *a: {}, 50)
    assert isinstance(result, PredictionResult)
    assert len(result.predictions) == 1


def test_strategy_abc_requires_abstract_methods():
    with pytest.raises(TypeError):
        Strategy()  # Can't instantiate abstract class
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_strategy_interface.py -v`
Expected: FAIL

- [ ] **Step 3: Write `strategies/base.py`**

```python
# strategies/base.py
"""Strategy abstract base class for Astar Island competition."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

from core.types import MapAnalysis, PredictionResult


class Strategy(ABC):
    """Abstract base for prediction strategies.

    Strategies load training data internally using self.cache_path and
    self.replay_dir. When self.train_round_ids is set (by the backtest
    framework), strategies filter to only those rounds to avoid data leakage.
    """
    name: str
    description: str

    def __init__(self, cache_path: str = "data/ground_truth/cache.json",
                 replay_dir: str = "data/replays",
                 train_round_ids: list[str] | None = None):
        self.cache_path = cache_path
        self.replay_dir = replay_dir
        self.train_round_ids = train_round_ids

    @abstractmethod
    def recommended_for(self, map_analysis: MapAnalysis) -> float:
        """Confidence 0-1 that this strategy is best for this map."""

    @abstractmethod
    def query_budget(self) -> tuple[int, int]:
        """(min_queries, max_queries) needed across all seeds."""

    @abstractmethod
    def predict(self, round_id: str, initial_states: list,
                query_fn: Callable, budget: int) -> PredictionResult:
        """Run full prediction pipeline.

        Args:
            round_id: Competition round ID.
            initial_states: List of seed dicts with 'grid' key.
            query_fn: Callable(round_id, seed_index, vx, vy, vw, vh) -> dict
                      Returns {'grid': [[int]]} viewport observation.
            budget: Total query budget available.

        Returns:
            PredictionResult with predictions and metadata.
        """
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_strategy_interface.py -v`
Expected: All 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add strategies/base.py tests/test_strategy_interface.py
git commit -m "feat(strategies): add Strategy ABC with training data protocol"
```

---

## Task 11: `strategies/v3_regime.py` — V3 Strategy

**Files:**
- Create: `strategies/v3_regime.py`
- Test: `tests/test_strategy_v3.py`
- Source: `solve_v2_r13.py:100-221`

- [ ] **Step 1: Write tests**

```python
# tests/test_strategy_v3.py
import numpy as np
import pytest
from core.types import SETTLEMENT, EMPTY, OCEAN, H, W, NUM_CLASSES, PredictionResult
from strategies.v3_regime import V3Strategy


@pytest.mark.skipif(
    not __import__("os").path.exists("data/ground_truth/cache.json"),
    reason="No ground truth cache available"
)
def test_v3_predict_shape():
    s = V3Strategy()
    grid = np.full((H, W), EMPTY, dtype=int).tolist()
    grid[5][5] = SETTLEMENT
    initial_states = [{"grid": grid}] * 5

    queries = []
    def mock_query(round_id, seed_index, vx, vy, vw, vh):
        queries.append((seed_index, vx, vy))
        # Return empty viewport (all settlements dead)
        return {"grid": [[EMPTY] * vw for _ in range(vh)]}

    result = s.predict("test-round", initial_states, mock_query, 50)
    assert isinstance(result, PredictionResult)
    assert len(result.predictions) == 5
    for pred in result.predictions:
        assert pred.shape == (H, W, NUM_CLASSES)
        np.testing.assert_allclose(pred.sum(axis=-1), 1.0, atol=1e-4)


def test_v3_query_budget():
    s = V3Strategy()
    min_q, max_q = s.query_budget()
    assert min_q == 5
    assert max_q == 10


def test_v3_recommended_for_isolated():
    from core.grid import analyze_map
    grid = np.full((H, W), EMPTY)
    grid[5, 5] = SETTLEMENT
    grid[35, 35] = SETTLEMENT
    ma = analyze_map(grid)
    s = V3Strategy()
    confidence = s.recommended_for(ma)
    assert confidence >= 0.7  # High for isolated settlements
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_strategy_v3.py -v`
Expected: FAIL

- [ ] **Step 3: Write `strategies/v3_regime.py`**

Wrap `solve_v2_r13.py:100-221` logic. Key changes:
- Import from `components.feature_lookup` instead of `feature_predictor`
- Import from `components.regime_detection` instead of `regime_predictor`
- Import `regime_adjust.adjust_prior_to_regime` for the adjustment step (keep importing from root `regime_adjust.py` — it's a small file not worth extracting since only v3 uses it)
- Use `query_fn` parameter instead of direct API calls
- Filter training data by `self.train_round_ids` when set
- Return `PredictionResult` instead of calling API submit

```python
# strategies/v3_regime.py
"""V3 Strategy: Regime detection + feature lookup + regime adjustment.

Proven at 79.5 mean backtest. Uses only 5-10 queries for regime detection,
then applies regime-specific feature lookup for all seeds.
"""
from __future__ import annotations

import numpy as np
from collections import defaultdict

from strategies.base import Strategy
from core.types import MapAnalysis, PredictionResult, H, W
from components.feature_lookup import (
    load_cache, extract_seeds,
    build_feature_lookup, build_terrain_baseline, predict_feature_lookup,
)
from components.regime_detection import (
    classify_round_regime, detect_regime_from_observations,
    select_regime_detection_viewports,
)


class V3Strategy(Strategy):
    name = "v3_regime"
    description = "Regime detection + feature lookup. Fast (5-10 queries). Proven 79.5 avg."

    def __init__(self, detection_queries: int = 10, **kwargs):
        super().__init__(**kwargs)
        self.detection_queries = detection_queries

    def recommended_for(self, map_analysis: MapAnalysis) -> float:
        if map_analysis.all_isolated and map_analysis.n_ports == 0:
            return 0.8
        if map_analysis.all_isolated:
            return 0.7
        return 0.5

    def query_budget(self) -> tuple[int, int]:
        return (5, self.detection_queries)

    def predict(self, round_id, initial_states, query_fn, budget):
        # Build regime-specific models from training data
        models, fallback = self._build_regime_models()

        # Regime detection on seed 0
        seed0_grid = initial_states[0]["grid"]
        viewports = select_regime_detection_viewports(
            np.asarray(seed0_grid), n_viewports=self.detection_queries
        )

        detection_obs = []
        queries_used = 0
        for vx, vy, vw, vh in viewports[:self.detection_queries]:
            vw = min(vw, W - vx)
            vh = min(vh, H - vy)
            result = query_fn(round_id, 0, vx, vy, vw, vh)
            detection_obs.append({
                "vx": vx, "vy": vy, "vw": vw, "vh": vh,
                "grid": result["grid"],
            })
            queries_used += 1

        regime, confidence, stats = detect_regime_from_observations(
            detection_obs, seed0_grid
        )

        # Select model
        if regime in models and confidence >= 0.5:
            model = models[regime]
        elif "survival" in models:
            model = models["survival"]
        else:
            model = fallback

        # Generate predictions for all seeds
        predictions = []
        for seed_idx in range(len(initial_states)):
            grid = initial_states[seed_idx]["grid"]
            prior = predict_feature_lookup(grid, model["lookup"], model["baseline"])

            # Import regime adjustment (stays in root as only v3 uses it)
            try:
                from regime_adjust import adjust_prior_to_regime
                adjusted = adjust_prior_to_regime(prior, grid, stats)
            except ImportError:
                adjusted = prior

            predictions.append(adjusted)

        return PredictionResult(
            predictions=predictions,
            regime_detected=regime,
            survival_rate_observed=stats.get("survival_rate"),
            queries_used=queries_used,
            metadata={"confidence": confidence, "stats": stats},
        )

    def _build_regime_models(self):
        """Build regime-specific feature lookups from cached ground truth."""
        cache = load_cache(self.cache_path)
        seeds = extract_seeds(cache)

        # Filter by train_round_ids if set
        if self.train_round_ids is not None:
            seeds = [s for s in seeds if s["round_id"] in self.train_round_ids]

        if not seeds:
            return {}, {"lookup": {}, "baseline": {}, "n_seeds": 0}

        rounds = defaultdict(list)
        for s in seeds:
            rounds[s["round_id"]].append(s)

        # Classify each round once, then group seeds by regime
        round_regimes = {}
        for rid, rs in rounds.items():
            round_regimes[rid] = classify_round_regime(rs)[0]

        models = {}
        for regime_type in ["survival", "collapse"]:
            regime_seeds = [
                s for rid, rs in rounds.items() for s in rs
                if round_regimes[rid] == regime_type
            ]
            if regime_seeds:
                models[regime_type] = {
                    "lookup": build_feature_lookup(regime_seeds),
                    "baseline": build_terrain_baseline(regime_seeds),
                    "n_seeds": len(regime_seeds),
                }

        fallback = {
            "lookup": build_feature_lookup(seeds),
            "baseline": build_terrain_baseline(seeds),
            "n_seeds": len(seeds),
        }

        return models, fallback
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_strategy_v3.py -v`
Expected: All 3 tests PASS

- [ ] **Step 5: Commit**

```bash
git add strategies/v3_regime.py tests/test_strategy_v3.py
git commit -m "feat(strategies): add V3Strategy wrapping regime detection + feature lookup"
```

---

## Task 11.5: `simulation/` — Simulator Files

**Files:**
- Create: `simulation/local_sim.py`, `simulation/local_sim_jax.py`
- Source: `local_sim.py`, `local_sim_jax.py`

These are large files (19K and 49K). The restructure is minimal — replace local constant definitions with imports from `core.types` and `core.grid`.

- [ ] **Step 1: Copy and clean `simulation/local_sim.py`**

Copy `local_sim.py` to `simulation/local_sim.py`. Replace local terrain constant definitions with `from core.types import OCEAN, SETTLEMENT, ...` etc. Verify no circular imports.

- [ ] **Step 2: Copy and clean `simulation/local_sim_jax.py`**

Copy `local_sim_jax.py` to `simulation/local_sim_jax.py`. Replace local constant definitions with core imports. JAX import stays optional (graceful skip if JAX not installed).

- [ ] **Step 3: Verify imports**

```bash
python -c "from simulation.local_sim import *; print('local_sim OK')"
python -c "
try:
    from simulation.local_sim_jax import *; print('local_sim_jax OK')
except ImportError as e:
    if 'jax' in str(e).lower(): print('JAX not installed — OK')
    else: raise
"
```

- [ ] **Step 4: Commit**

```bash
git add simulation/local_sim.py simulation/local_sim_jax.py
git commit -m "feat(simulation): add local_sim and local_sim_jax with cleaned imports"
```

---

## Task 12: `strategies/v7/` — V7 Strategy Sub-Package

**Files:**
- Create: `strategies/v7/strategy.py`, `strategies/v7/scenario_scorer.py`, `strategies/v7/ensemble_blender.py`, `strategies/v7/replay_scenarios.py`, `strategies/v7/adaptive_planner.py`
- Create: `simulation/replay_db.py`
- Test: `tests/test_strategy_v7.py`
- Source: `pipeline_v7.py`, `scenario_scorer.py`, `ensemble_blender.py`, `replay_scenarios.py`, `adaptive_planner.py`

- [ ] **Step 1: Write tests**

```python
# tests/test_strategy_v7.py
import numpy as np
import pytest
from core.types import SETTLEMENT, EMPTY, H, W, NUM_CLASSES, PredictionResult


@pytest.mark.skipif(
    not __import__("os").path.exists("data/ground_truth/cache.json"),
    reason="No ground truth cache available"
)
def test_v7_predict_shape():
    from strategies.v7.strategy import V7Strategy
    s = V7Strategy()
    grid = np.full((H, W), EMPTY, dtype=int).tolist()
    grid[5][5] = SETTLEMENT
    initial_states = [{"grid": grid}] * 5

    def mock_query(round_id, seed_index, vx, vy, vw, vh):
        return {"grid": [[EMPTY] * vw for _ in range(vh)]}

    result = s.predict("test-round", initial_states, mock_query, 50)
    assert isinstance(result, PredictionResult)
    assert len(result.predictions) == 5
    for pred in result.predictions:
        assert pred.shape == (H, W, NUM_CLASSES)


def test_v7_query_budget():
    from strategies.v7.strategy import V7Strategy
    s = V7Strategy()
    min_q, max_q = s.query_budget()
    assert min_q >= 10
    assert max_q <= 50


def test_v7_imports():
    """Verify all v7 sub-modules import cleanly."""
    from strategies.v7.scenario_scorer import ScenarioScorer
    from strategies.v7.ensemble_blender import blend_scenarios
    from strategies.v7.adaptive_planner import AdaptiveViewportPlanner
    from strategies.v7.replay_scenarios import generate_all_scenarios
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_strategy_v7.py -v`
Expected: FAIL

- [ ] **Step 3: Write `simulation/replay_db.py`**

Extract `build_replay_transition_table()` from `replay_scenarios.py:23-65`. This is the raw data layer — reads JSON files from `data/replays/`.

```python
# simulation/replay_db.py
"""Raw replay data access — builds transition tables from replay JSON files."""
import json
import os
from collections import defaultdict
import numpy as np
from core.types import NUM_CLASSES, TERRAIN_TO_CLASS
from core.grid import extract_context, is_dynamic


def build_replay_transition_table(replay_dir, round_id, n_seeds=5):
    """Build context -> year-50 distribution from replay files for one round."""
    counts = defaultdict(lambda: np.zeros(NUM_CLASSES, dtype=np.float64))

    for seed_idx in range(n_seeds):
        seed_dir = os.path.join(replay_dir, round_id, f"seed_{seed_idx}")
        if not os.path.isdir(seed_dir):
            continue

        for fname in sorted(os.listdir(seed_dir)):
            if not fname.endswith(".json"):
                continue
            with open(os.path.join(seed_dir, fname)) as f:
                replay = json.load(f)

            frames = replay.get("frames", [])
            if len(frames) < 2:
                continue

            initial_grid = np.asarray(frames[0]["grid"])
            final_grid = np.asarray(frames[-1]["grid"])
            h, w = initial_grid.shape

            for y in range(h):
                for x in range(w):
                    terrain = int(initial_grid[y, x])
                    if not is_dynamic(terrain):
                        continue
                    ctx = extract_context(initial_grid, x, y)
                    outcome = TERRAIN_TO_CLASS.get(int(final_grid[y, x]), 0)
                    counts[ctx][outcome] += 1

    table = {}
    for ctx, c in counts.items():
        total = c.sum()
        if total > 0:
            table[ctx] = c / total

    return table
```

- [ ] **Step 4: Write `strategies/v7/scenario_scorer.py`**

Copy `scenario_scorer.py` (74 lines). Replace `shared_types` imports with `core.types` and `core.grid`. Keep `Scenario` and `ScoredEnsemble` types in this file (they're v7-specific).

- [ ] **Step 5: Write `strategies/v7/ensemble_blender.py`**

Copy `ensemble_blender.py`. Remove `_enforce_floor` (now in `components.post_processing`). Import `enforce_floor` from `components.post_processing`. Keep v7-specific: `blend_scenarios`, `apply_observations`, `compute_observed_regime_stats`, `blend_and_finalize`.

- [ ] **Step 6: Write `strategies/v7/replay_scenarios.py`**

Copy scenario generation from `replay_scenarios.py:68-313`. Change `build_replay_transition_table` import to come from `simulation.replay_db`. Keep: `build_replay_scenario_library`, `generate_all_scenarios`, `predict_from_round_scenario`, fingerprint functions.

- [ ] **Step 7: Write `strategies/v7/adaptive_planner.py`**

Copy `adaptive_planner.py` (57 lines). Replace `shared_types` imports with `core.types` and `core.grid`.

- [ ] **Step 8: Write `strategies/v7/strategy.py`**

Wrap `pipeline_v7.py:112-276` logic into V7Strategy class. Same pattern as V3: use `query_fn`, filter training data, return `PredictionResult`.

- [ ] **Step 9: Update `strategies/v7/__init__.py`**

```python
from strategies.v7.strategy import V7Strategy
```

- [ ] **Step 10: Run tests**

Run: `pytest tests/test_strategy_v7.py -v`
Expected: All 3 tests PASS

- [ ] **Step 11: Commit**

```bash
git add simulation/replay_db.py strategies/v7/ tests/test_strategy_v7.py
git commit -m "feat(strategies): add V7Strategy with scenario scorer, blender, replay scenarios"
```

---

## Task 13: `strategies/v5_bayesian.py` — V5 Strategy

**Files:**
- Create: `strategies/v5_bayesian.py`
- Source: `pipeline.py:1-834`

This is the largest extraction. V5 uses the most components: bayesian_predictor, markov, regime_detection (BetaRegimeEstimator), viewport_planning, feature_lookup (v1+v2), post_processing.

- [ ] **Step 1: Write tests**

```python
# tests/test_strategy_v5.py
import numpy as np
import pytest
from core.types import SETTLEMENT, EMPTY, H, W, NUM_CLASSES, PredictionResult


@pytest.mark.skipif(
    not __import__("os").path.exists("data/ground_truth/cache.json"),
    reason="No ground truth cache available"
)
def test_v5_predict_shape():
    from strategies.v5_bayesian import V5Strategy
    s = V5Strategy()
    grid = np.full((H, W), EMPTY, dtype=int).tolist()
    grid[5][5] = SETTLEMENT
    initial_states = [{"grid": grid}] * 5

    def mock_query(round_id, seed_index, vx, vy, vw, vh):
        return {"grid": [[EMPTY] * vw for _ in range(vh)]}

    result = s.predict("test-round", initial_states, mock_query, 50)
    assert isinstance(result, PredictionResult)
    assert len(result.predictions) == 5
    for pred in result.predictions:
        assert pred.shape == (H, W, NUM_CLASSES)
        np.testing.assert_allclose(pred.sum(axis=-1), 1.0, atol=1e-4)


def test_v5_query_budget():
    from strategies.v5_bayesian import V5Strategy
    s = V5Strategy()
    min_q, max_q = s.query_budget()
    assert min_q >= 30
    assert max_q <= 50


def test_v5_recommended_for():
    from strategies.v5_bayesian import V5Strategy
    from core.grid import analyze_map
    grid = np.full((H, W), EMPTY)
    grid[5, 5] = SETTLEMENT
    ma = analyze_map(grid)
    s = V5Strategy()
    c = s.recommended_for(ma)
    assert 0.0 <= c <= 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_strategy_v5.py -v`
Expected: FAIL

- [ ] **Step 3: Write `strategies/v5_bayesian.py`**

Wrap `pipeline.py` logic into V5Strategy class. The 834-line file compresses significantly since API code, constants, and component internals now live elsewhere.

Key mapping:
- API calls → `query_fn` parameter
- `build_endpoint_prior()` → uses `components.feature_lookup` (v1+v2)
- `BetaRegimeEstimator` → from `components.regime_detection`
- `BayesianGridPredictor` → from `components.bayesian_predictor`
- `MarkovPredictor` → from `components.markov_predictor`
- Viewport planning → from `components.viewport_planning`
- Smoothing/floor → from `components.post_processing`

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_strategy_v5.py -v`
Expected: All 3 tests PASS

- [ ] **Step 5: Commit**

```bash
git add strategies/v5_bayesian.py tests/test_strategy_v5.py
git commit -m "feat(strategies): add V5Strategy wrapping Bayesian dual-prior pipeline"
```

---

## Task 14: `strategies/registry.py` — Strategy Discovery

**Files:**
- Create: `strategies/registry.py`
- Test: `tests/test_registry.py`

- [ ] **Step 1: Write tests**

```python
# tests/test_registry.py
import numpy as np
from strategies.registry import list_strategies, get_strategy, rank_strategies
from strategies.base import Strategy
from core.grid import analyze_map
from core.types import EMPTY, SETTLEMENT, H, W


def test_list_strategies_returns_all():
    strategies = list_strategies()
    names = {s.name for s in strategies}
    assert "v3_regime" in names
    assert "v7_ensemble" in names or "v7" in names


def test_get_strategy_by_name():
    s = get_strategy("v3_regime")
    assert isinstance(s, Strategy)
    assert s.name == "v3_regime"


def test_get_strategy_unknown_raises():
    import pytest
    with pytest.raises(KeyError):
        get_strategy("nonexistent")


def test_rank_strategies():
    grid = np.full((H, W), EMPTY)
    grid[5, 5] = SETTLEMENT
    ma = analyze_map(grid)
    ranked = rank_strategies(ma)
    assert len(ranked) >= 2
    # Should be sorted by confidence descending
    confidences = [c for _, c in ranked]
    assert confidences == sorted(confidences, reverse=True)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_registry.py -v`
Expected: FAIL

- [ ] **Step 3: Write `strategies/registry.py`**

```python
# strategies/registry.py
"""Strategy registry — discovery, lookup, and ranking."""
from __future__ import annotations

from core.types import MapAnalysis
from strategies.base import Strategy
from strategies.v3_regime import V3Strategy
from strategies.v7 import V7Strategy


def _all_strategy_classes() -> list[type[Strategy]]:
    """Return all known strategy classes."""
    classes = [V3Strategy, V7Strategy]
    try:
        from strategies.v5_bayesian import V5Strategy
        classes.append(V5Strategy)
    except ImportError:
        pass  # v5 has heavier deps (scipy), optional
    return classes


def list_strategies(**kwargs) -> list[Strategy]:
    """Instantiate and return all registered strategies."""
    return [cls(**kwargs) for cls in _all_strategy_classes()]


def get_strategy(name: str, **kwargs) -> Strategy:
    """Get a strategy instance by name."""
    for cls in _all_strategy_classes():
        s = cls(**kwargs)
        if s.name == name:
            return s
    raise KeyError(f"Unknown strategy: {name}")


def rank_strategies(map_analysis: MapAnalysis, **kwargs) -> list[tuple[Strategy, float]]:
    """Rank strategies by recommended_for() score, descending."""
    strategies = list_strategies(**kwargs)
    ranked = [(s, s.recommended_for(map_analysis)) for s in strategies]
    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked
```

- [ ] **Step 4: Update `strategies/__init__.py`**

```python
from strategies.base import Strategy
from strategies.registry import list_strategies, get_strategy, rank_strategies
```

- [ ] **Step 5: Run tests**

Run: `pytest tests/test_registry.py -v`
Expected: All 4 tests PASS

- [ ] **Step 6: Commit**

```bash
git add strategies/registry.py strategies/__init__.py tests/test_registry.py
git commit -m "feat(strategies): add registry with strategy discovery and ranking"
```

---

## Task 15: `evaluation/backtest.py` — Unified Backtest Framework

**Files:**
- Create: `evaluation/backtest.py`
- Test: `tests/test_evaluation_backtest.py`

- [ ] **Step 1: Write tests**

```python
# tests/test_evaluation_backtest.py
import numpy as np
import pytest
from evaluation.backtest import backtest_strategy, BacktestResult, make_mock_query_fn
from strategies.base import Strategy
from core.types import PredictionResult, H, W, NUM_CLASSES


class UniformStrategy(Strategy):
    """Always predicts uniform — useful for testing the framework."""
    name = "uniform"
    description = "Always predicts uniform distribution"

    def recommended_for(self, ma): return 0.1
    def query_budget(self): return (0, 0)

    def predict(self, round_id, initial_states, query_fn, budget):
        preds = [np.ones((H, W, NUM_CLASSES)) / NUM_CLASSES for _ in initial_states]
        return PredictionResult(predictions=preds, queries_used=0)


@pytest.mark.skipif(
    not __import__("os").path.exists("data/ground_truth/cache.json"),
    reason="No ground truth cache available"
)
def test_backtest_uniform_strategy():
    result = backtest_strategy(
        UniformStrategy,
        cache_path="data/ground_truth/cache.json",
    )
    assert isinstance(result, BacktestResult)
    assert result.strategy_name == "uniform"
    assert len(result.per_round) > 0
    assert result.overall_mean > 0
    assert result.worst_fold >= 0


def test_mock_query_fn():
    gt = np.random.dirichlet([1]*6, size=(H, W))
    grid = np.zeros((H, W), dtype=int).tolist()
    fn = make_mock_query_fn([gt], [grid], seed=42)
    result = fn("r1", 0, 0, 0, 15, 15)
    assert "grid" in result
    assert len(result["grid"]) == 15
    assert len(result["grid"][0]) == 15
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_evaluation_backtest.py -v`
Expected: FAIL

- [ ] **Step 3: Write `evaluation/backtest.py`**

```python
# evaluation/backtest.py
"""Unified leave-one-round-out backtest framework."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from core.types import H, W, NUM_CLASSES, OCEAN, MOUNTAIN, TERRAIN_TO_CLASS
from core.scoring import weighted_kl_score
from core.grid import is_dynamic
from components.feature_lookup import load_cache, extract_seeds
from components.regime_detection import classify_round_regime
from strategies.base import Strategy


@dataclass
class BacktestResult:
    strategy_name: str
    per_round: dict             # round_id -> score
    per_regime: dict            # regime -> mean score
    overall_mean: float
    worst_fold: float


def make_mock_query_fn(ground_truths: list[np.ndarray],
                       initial_grids: list,
                       seed: int = 42):
    """Create a mock query_fn that simulates API queries from ground truth.

    Args:
        ground_truths: List of (H, W, NUM_CLASSES) arrays, one per seed.
        initial_grids: List of initial grids, one per seed.
        seed: RNG seed for stochastic sampling.

    Returns a callable with signature (round_id, seed_index, vx, vy, vw, vh) -> dict.
    Samples stochastically from the correct seed's ground truth distribution.
    Static cells (ocean/mountain) return their deterministic value.
    """
    rng = np.random.default_rng(seed)
    class_to_terrain = {0: 11, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}
    grids = [np.asarray(g) for g in initial_grids]

    def query_fn(round_id, seed_index, vx, vy, vw, vh):
        gt = ground_truths[seed_index]
        grid = grids[seed_index]
        observed = []
        for dy in range(vh):
            row = []
            y = vy + dy
            for dx in range(vw):
                x = vx + dx
                if y >= H or x >= W:
                    row.append(0)
                    continue
                init = int(grid[y, x])
                if init == OCEAN:
                    row.append(OCEAN)
                elif init == MOUNTAIN:
                    row.append(MOUNTAIN)
                else:
                    cls = rng.choice(NUM_CLASSES, p=gt[y, x])
                    row.append(class_to_terrain[cls])
            observed.append(row)
        return {"grid": observed}

    return query_fn


def backtest_strategy(strategy_cls: type[Strategy],
                      cache_path: str = "data/ground_truth/cache.json",
                      replay_dir: str = "data/replays",
                      n_folds: int | None = None,
                      **strategy_kwargs) -> BacktestResult:
    """Leave-one-round-out backtest through the Strategy interface.

    Accepts a strategy CLASS. For each held-out round, constructs
    a fresh strategy with train_round_ids excluding the held-out round.
    """
    cache = load_cache(cache_path)
    all_seeds = extract_seeds(cache)
    round_ids = sorted(set(s["round_id"] for s in all_seeds))

    if n_folds is not None:
        round_ids = round_ids[:n_folds]

    per_round = {}
    per_regime = {}

    for held_out_id in round_ids:
        train_ids = [rid for rid in round_ids if rid != held_out_id]
        test_seeds = [s for s in all_seeds if s["round_id"] == held_out_id]

        # Construct strategy with training data excluding held-out
        strategy = strategy_cls(
            cache_path=cache_path,
            replay_dir=replay_dir,
            train_round_ids=train_ids,
            **strategy_kwargs,
        )

        # Build initial_states from test seeds
        initial_states = [{"grid": s["initial_grid"]} for s in test_seeds]

        # Build mock query_fn with per-seed ground truth
        ground_truths = [s["ground_truth"] for s in test_seeds]
        initial_grids = [s["initial_grid"] for s in test_seeds]
        mock_fn = make_mock_query_fn(ground_truths, initial_grids, seed=42)

        # Run strategy
        result = strategy.predict(held_out_id, initial_states, mock_fn, 50)

        # Score each seed
        seed_scores = []
        for i, seed in enumerate(test_seeds):
            gt = seed["ground_truth"]
            pred = result.predictions[i]
            score = weighted_kl_score(gt, pred)
            seed_scores.append(score)

        round_score = float(np.mean(seed_scores))
        per_round[held_out_id] = round_score

        # Classify regime for per-regime tracking
        regime, _ = classify_round_regime(test_seeds)
        if regime not in per_regime:
            per_regime[regime] = []
        per_regime[regime].append(round_score)

    # Aggregate
    per_regime_mean = {r: float(np.mean(scores)) for r, scores in per_regime.items()}
    overall_mean = float(np.mean(list(per_round.values()))) if per_round else 0.0
    worst_fold = float(min(per_round.values())) if per_round else 0.0

    return BacktestResult(
        strategy_name=strategy_cls.name if hasattr(strategy_cls, 'name') else strategy_cls.__name__,
        per_round=per_round,
        per_regime=per_regime_mean,
        overall_mean=overall_mean,
        worst_fold=worst_fold,
    )
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_evaluation_backtest.py -v`
Expected: All tests PASS

- [ ] **Step 5: Commit**

```bash
git add evaluation/backtest.py tests/test_evaluation_backtest.py
git commit -m "feat(evaluation): add unified backtest framework with mock query_fn"
```

---

## Task 16: `evaluation/compare.py` — Strategy Comparison

**Files:**
- Create: `evaluation/compare.py`

- [ ] **Step 1: Write `evaluation/compare.py`**

```python
# evaluation/compare.py
"""Head-to-head strategy comparison."""
from __future__ import annotations

from evaluation.backtest import BacktestResult


def compare_strategies(results: list[BacktestResult]) -> str:
    """Format head-to-head comparison table."""
    lines = []

    # Collect all regimes
    regimes = set()
    for r in results:
        regimes.update(r.per_regime.keys())
    regimes = sorted(regimes)

    header = f"{'Strategy':<20} {'Overall':>8} {'Worst':>8}"
    for regime in regimes:
        header += f" {regime:>10}"
    lines.append(header)
    lines.append("-" * len(header))

    for r in sorted(results, key=lambda x: x.overall_mean, reverse=True):
        row = f"{r.strategy_name:<20} {r.overall_mean:>8.1f} {r.worst_fold:>8.1f}"
        for regime in regimes:
            score = r.per_regime.get(regime, 0)
            row += f" {score:>10.1f}"
        lines.append(row)

    return "\n".join(lines)
```

- [ ] **Step 2: Commit**

```bash
git add evaluation/compare.py
git commit -m "feat(evaluation): add compare.py for head-to-head strategy tables"
```

---

## Task 17: Verification — Backtest Score Matching

This is the critical gate. Run backtests through the new Strategy interface and verify scores match known baselines.

**Files:** None (verification only)

- [ ] **Step 1: Run V3 backtest**

```bash
python -c "
from evaluation.backtest import backtest_strategy
from strategies.v3_regime import V3Strategy
result = backtest_strategy(V3Strategy)
print(f'V3 overall: {result.overall_mean:.1f}')
print(f'V3 worst:   {result.worst_fold:.1f}')
print(f'V3 rounds:  {result.per_round}')
print(f'V3 regimes: {result.per_regime}')
"
```
Expected: overall_mean ~79.5 (±0.5)

- [ ] **Step 2: Run V7 backtest**

```bash
python -c "
from evaluation.backtest import backtest_strategy
from strategies.v7.strategy import V7Strategy
result = backtest_strategy(V7Strategy)
print(f'V7 overall: {result.overall_mean:.1f}')
print(f'V7 worst:   {result.worst_fold:.1f}')
print(f'V7 rounds:  {result.per_round}')
"
```
Expected: overall_mean ~79.5 (±0.5)

- [ ] **Step 3: Run full comparison**

```bash
python -c "
from evaluation.backtest import backtest_strategy
from evaluation.compare import compare_strategies
from strategies.v3_regime import V3Strategy
from strategies.v7.strategy import V7Strategy
results = [
    backtest_strategy(V3Strategy),
    backtest_strategy(V7Strategy),
]
print(compare_strategies(results))
"
```

- [ ] **Step 4: Verify registry**

```bash
python -c "
from strategies.registry import list_strategies, rank_strategies
from core.grid import analyze_map
import numpy as np
from core.types import EMPTY, SETTLEMENT

strategies = list_strategies()
print(f'Registered: {[s.name for s in strategies]}')

grid = np.full((40, 40), EMPTY)
grid[5, 5] = SETTLEMENT
ma = analyze_map(grid)
ranked = rank_strategies(ma)
for s, c in ranked:
    print(f'  {s.name}: {c:.2f}')
"
```
Expected: All strategies listed and ranked

- [ ] **Step 5: Verify no import cycles**

```bash
python -c "
# core imports nothing internal
import core.types
import core.grid
import core.scoring
import core.api

# components import only core
import components.feature_lookup
import components.regime_detection
import components.post_processing

# strategies import core + components
import strategies.v3_regime
import strategies.v7.strategy

# evaluation imports core + strategies
import evaluation.backtest

print('All imports clean — no cycles')
"
```

- [ ] **Step 6: Commit verification results as ADR**

Write `docs/adr/0002-modular-restructure-verification.md` with the backtest results.

```bash
git add docs/adr/0002-modular-restructure-verification.md
git commit -m "docs: add ADR 0002 with modular restructure verification results"
```

---

## Task 18: Final Cleanup and Full Test Suite

- [ ] **Step 1: Run full test suite**

```bash
pytest tests/ -v
```
Expected: All tests PASS

- [ ] **Step 2: Verify old root files still work**

```bash
python -c "from feature_predictor import load_cache, extract_seeds; print(f'{len(extract_seeds(load_cache()))} seeds')"
```
Expected: Prints seed count (old imports still work since we didn't modify root files)

- [ ] **Step 3: Final commit**

```bash
git add -A
git commit -m "chore: finalize modular restructure — all tests passing, backtest verified"
```

- [ ] **Step 4: Summary**

Print final structure and test results to confirm the restructure is complete and correct.

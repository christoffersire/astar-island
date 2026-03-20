#!/usr/bin/env python3
"""Tests for viewport_planner.py — Task 4."""

import numpy as np
import pytest
import sys
import os

# Ensure project root is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from bayesian_predictor import (
    OCEAN,
    PLAINS,
    EMPTY,
    SETTLEMENT,
    PORT,
    RUIN,
    FOREST,
    MOUNTAIN,
    W,
    H,
)
from viewport_planner import (
    VP_SIZE,
    identify_dynamic_cells,
    compute_importance_map,
    greedy_viewport_placement,
    adaptive_viewport_placement,
    allocate_budget,
)


# ── Helper ───────────────────────────────────────────────────────────────────

def _make_grid(fill=OCEAN, w=W, h=H):
    """Create a grid filled with a single terrain type."""
    return np.full((h, w), fill, dtype=int)


def _place(grid, y, x, terrain):
    """Place a terrain value at (y, x)."""
    grid[y, x] = terrain
    return grid


# ══════════════════════════════════════════════════════════════════════════════
# TestImportanceMap
# ══════════════════════════════════════════════════════════════════════════════

class TestImportanceMap:

    def test_ocean_zero_importance(self):
        """Ocean cells should have 0.0 importance."""
        grid = _make_grid(fill=OCEAN)
        imp = compute_importance_map(grid)
        assert imp[0, 0] == 0.0
        assert imp[20, 20] == 0.0

    def test_mountain_zero_importance(self):
        """Mountain cells should have 0.0 importance."""
        grid = _make_grid(fill=MOUNTAIN)
        imp = compute_importance_map(grid)
        assert imp[0, 0] == 0.0
        assert imp[10, 10] == 0.0

    def test_settlement_high_importance(self):
        """Settlement importance should be > 1.0 and > a random plains cell."""
        grid = _make_grid(fill=PLAINS)
        _place(grid, 20, 20, SETTLEMENT)
        imp = compute_importance_map(grid)
        assert imp[20, 20] > 1.0
        # A far-away plains cell should have lower importance
        assert imp[20, 20] > imp[0, 0]

    def test_plains_near_settlement_moderate(self):
        """Plains near a settlement should have higher importance than far ones."""
        grid = _make_grid(fill=PLAINS)
        _place(grid, 20, 20, SETTLEMENT)
        imp = compute_importance_map(grid)
        near_val = imp[21, 21]  # Chebyshev dist 1 from settlement
        far_val = imp[0, 0]    # Chebyshev dist 20 from settlement
        assert near_val > far_val


# ══════════════════════════════════════════════════════════════════════════════
# TestViewportPlacement
# ══════════════════════════════════════════════════════════════════════════════

class TestViewportPlacement:

    def test_returns_correct_count(self):
        """Should return exactly the requested number of viewports."""
        grid = _make_grid(fill=PLAINS)
        _place(grid, 10, 10, SETTLEMENT)
        imp = compute_importance_map(grid)
        vps = greedy_viewport_placement(imp, num_viewports=3)
        assert len(vps) == 3

    def test_viewports_are_valid(self):
        """All viewport coordinates should be within bounds for a 40x40 grid."""
        grid = _make_grid(fill=PLAINS)
        _place(grid, 10, 10, SETTLEMENT)
        _place(grid, 30, 30, SETTLEMENT)
        imp = compute_importance_map(grid)
        vps = greedy_viewport_placement(imp, num_viewports=4, vp_size=VP_SIZE)
        max_coord = W - VP_SIZE  # 40 - 15 = 25
        for vp in vps:
            assert 0 <= vp['x'] <= max_coord, f"x={vp['x']} out of bounds"
            assert 0 <= vp['y'] <= max_coord, f"y={vp['y']} out of bounds"
            assert vp['w'] == VP_SIZE
            assert vp['h'] == VP_SIZE

    def test_first_viewport_covers_settlement(self):
        """At least one settlement should be in the first viewport."""
        grid = _make_grid(fill=PLAINS)
        # Place a settlement cluster in the center
        _place(grid, 20, 20, SETTLEMENT)
        _place(grid, 21, 20, SETTLEMENT)
        _place(grid, 20, 21, PORT)
        imp = compute_importance_map(grid)
        vps = greedy_viewport_placement(imp, num_viewports=3)
        vp = vps[0]
        # Check that at least one settlement/port is within the first viewport
        found = False
        for y in range(vp['y'], vp['y'] + vp['h']):
            for x in range(vp['x'], vp['x'] + vp['w']):
                if grid[y, x] in (SETTLEMENT, PORT):
                    found = True
                    break
            if found:
                break
        assert found, "First viewport should cover at least one settlement"


# ══════════════════════════════════════════════════════════════════════════════
# TestBudgetAllocation
# ══════════════════════════════════════════════════════════════════════════════

class TestBudgetAllocation:

    def test_allocates_full_budget(self):
        """Total allocation should equal total_budget, all >= min_per_seed."""
        grids = []
        for i in range(5):
            g = _make_grid(fill=PLAINS)
            _place(g, 10 + i, 10 + i, SETTLEMENT)
            grids.append(g)
        alloc = allocate_budget(grids, total_budget=45, min_per_seed=5)
        assert sum(alloc) == 45
        assert all(a >= 5 for a in alloc)

    def test_minimum_enforced(self):
        """Even all-ocean grids should get min_per_seed each."""
        grids = [_make_grid(fill=OCEAN) for _ in range(5)]
        alloc = allocate_budget(grids, total_budget=45, min_per_seed=5)
        assert all(a >= 5 for a in alloc)
        assert sum(alloc) == 45

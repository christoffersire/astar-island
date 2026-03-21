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
    grid = np.full((3, 3), EMPTY)
    grid[1, 1] = SETTLEMENT
    ctx = extract_context(grid, 1, 1)
    terrain_class, n_settl, n_forest, is_coastal = ctx
    assert terrain_class == 1
    assert n_settl == 0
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
    assert is_coastal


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
    assert result.all_isolated is True
    assert len(result.terrain_distribution) > 0
    assert result.quadrant_balance.shape == (4,)

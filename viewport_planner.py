#!/usr/bin/env python3
"""
Viewport planner for Astar Island competition.

Handles viewport placement strategy using importance maps and greedy/adaptive
convolution-based placement.  Also provides budget allocation across seeds.
"""

import numpy as np
from scipy.signal import convolve2d

from bayesian_predictor import (
    OCEAN,
    PLAINS,
    EMPTY,
    SETTLEMENT,
    PORT,
    RUIN,
    FOREST,
    MOUNTAIN,
    compute_cell_context,
    W,
    H,
)

# ── Constants ────────────────────────────────────────────────────────────────

VP_SIZE = 15


# ── Functions ────────────────────────────────────────────────────────────────

def identify_dynamic_cells(grid, influence_radius=5):
    """Boolean mask of cells within influence_radius (Manhattan distance) of a
    settlement/port that are not ocean/mountain.

    Args:
        grid: 2-D array-like, shape (H, W), raw terrain codes.
        influence_radius: int, Manhattan distance threshold.

    Returns:
        np.ndarray of bool, shape (H, W).
    """
    grid = np.asarray(grid)
    h, w = grid.shape

    # Find settlement/port positions
    settlement_mask = (grid == SETTLEMENT) | (grid == PORT)
    settlement_positions = np.argwhere(settlement_mask)  # (N, 2) — [row, col]

    # Build Manhattan distance field to nearest settlement/port
    # Start with large values
    dist = np.full((h, w), h + w, dtype=np.int32)

    for pos in settlement_positions:
        sy, sx = pos
        # Vectorized Manhattan distance from this settlement to all cells
        rows = np.arange(h)[:, None]
        cols = np.arange(w)[None, :]
        d = np.abs(rows - sy) + np.abs(cols - sx)
        dist = np.minimum(dist, d)

    # Cells within radius that are not ocean or mountain
    within_radius = dist <= influence_radius
    not_static = (grid != OCEAN) & (grid != MOUNTAIN)

    return within_radius & not_static


def compute_importance_map(grid):
    """Compute an importance map for viewport placement.

    Returns:
        np.ndarray of float, shape (H, W).

    Importance values:
        - Ocean/Mountain: 0.0
        - Settlement/Port: 2.0
        - Ruin: 1.2
        - Plains/Empty within Chebyshev dist 2 of settlement: 1.0
        - Plains/Empty within dist 5: 0.3
        - Plains/Empty far: 0.05
        - Forest within dist 2: 0.8
        - Forest within dist 5: 0.2
        - Forest far: 0.02
    """
    grid = np.asarray(grid)
    h, w = grid.shape
    importance = np.zeros((h, w), dtype=np.float64)

    # Find settlement/port positions for Chebyshev distance computation
    settlement_mask = (grid == SETTLEMENT) | (grid == PORT)
    settlement_positions = np.argwhere(settlement_mask)  # [row, col]

    # Compute Chebyshev distance to nearest settlement/port
    cheb_dist = np.full((h, w), h + w, dtype=np.int32)
    for pos in settlement_positions:
        sy, sx = pos
        rows = np.arange(h)[:, None]
        cols = np.arange(w)[None, :]
        d = np.maximum(np.abs(rows - sy), np.abs(cols - sx))
        cheb_dist = np.minimum(cheb_dist, d)

    # Assign importance values based on terrain type and distance
    for y in range(h):
        for x in range(w):
            cell = grid[y, x]
            if cell == OCEAN or cell == MOUNTAIN:
                importance[y, x] = 0.0
            elif cell == SETTLEMENT or cell == PORT:
                importance[y, x] = 2.0
            elif cell == RUIN:
                importance[y, x] = 1.2
            elif cell in (PLAINS, EMPTY):
                d = cheb_dist[y, x]
                if d <= 2:
                    importance[y, x] = 1.0
                elif d <= 5:
                    importance[y, x] = 0.3
                else:
                    importance[y, x] = 0.05
            elif cell == FOREST:
                d = cheb_dist[y, x]
                if d <= 2:
                    importance[y, x] = 0.8
                elif d <= 5:
                    importance[y, x] = 0.2
                else:
                    importance[y, x] = 0.02

    return importance


def greedy_viewport_placement(importance_map, num_viewports, vp_size=VP_SIZE):
    """Greedy viewport placement using convolution.

    1. Convolve importance map with ones(vp_size, vp_size), mode='valid'
    2. Pick position with max score
    3. Zero out covered cells in the importance map
    4. Repeat

    Args:
        importance_map: np.ndarray of float, shape (H, W).
        num_viewports: int, number of viewports to place.
        vp_size: int, viewport side length.

    Returns:
        list of dicts: [{'x': int, 'y': int, 'w': vp_size, 'h': vp_size}, ...]
    """
    imp = importance_map.copy()
    kernel = np.ones((vp_size, vp_size), dtype=np.float64)
    viewports = []

    for _ in range(num_viewports):
        scores = convolve2d(imp, kernel, mode='valid')
        # Find position with max score
        idx = np.argmax(scores)
        vy, vx = np.unravel_index(idx, scores.shape)
        viewports.append({'x': int(vx), 'y': int(vy), 'w': vp_size, 'h': vp_size})
        # Zero out covered cells
        imp[vy:vy + vp_size, vx:vx + vp_size] = 0.0

    return viewports


def adaptive_viewport_placement(uncertainty_map, num_viewports, vp_size=VP_SIZE):
    """Adaptive viewport placement — same as greedy but with 0.2x reduction
    instead of zeroing, allowing overlap for depth queries.

    Args:
        uncertainty_map: np.ndarray of float, shape (H, W).
        num_viewports: int, number of viewports to place.
        vp_size: int, viewport side length.

    Returns:
        list of dicts: [{'x': int, 'y': int, 'w': vp_size, 'h': vp_size}, ...]
    """
    unc = uncertainty_map.copy()
    kernel = np.ones((vp_size, vp_size), dtype=np.float64)
    viewports = []

    for _ in range(num_viewports):
        scores = convolve2d(unc, kernel, mode='valid')
        idx = np.argmax(scores)
        vy, vx = np.unravel_index(idx, scores.shape)
        viewports.append({'x': int(vx), 'y': int(vy), 'w': vp_size, 'h': vp_size})
        # Reduce by 0.2x instead of zeroing (allows overlap)
        unc[vy:vy + vp_size, vx:vx + vp_size] *= 0.2

    return viewports


def allocate_budget(initial_grids, total_budget=45, min_per_seed=5):
    """Allocate query budget across seeds based on dynamic cell counts.

    1. Give each seed min_per_seed
    2. Count dynamic cells per seed
    3. Greedily assign remaining queries to seed with highest marginal value
       (dynamic_count / (allocation + 1))

    Args:
        initial_grids: list of 2-D grids (one per seed).
        total_budget: int, total queries to allocate.
        min_per_seed: int, minimum queries per seed.

    Returns:
        list of ints, one per seed.
    """
    n_seeds = len(initial_grids)
    allocation = [min_per_seed] * n_seeds
    remaining = total_budget - min_per_seed * n_seeds

    # Count dynamic cells per seed
    dynamic_counts = []
    for grid in initial_grids:
        mask = identify_dynamic_cells(grid)
        dynamic_counts.append(int(mask.sum()))

    # Greedily assign remaining budget
    for _ in range(max(0, remaining)):
        # Marginal value: dynamic_count / (allocation + 1)
        marginal_values = [
            dynamic_counts[i] / (allocation[i] + 1)
            for i in range(n_seeds)
        ]
        best_seed = int(np.argmax(marginal_values))
        allocation[best_seed] += 1

    return allocation

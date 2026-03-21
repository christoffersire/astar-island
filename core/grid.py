# core/grid.py
"""Grid analysis and context extraction for the Astar Island competition.

Provides shared grid utilities used by all strategies and the coordination layer.
Imports only from core.types — no other internal dependencies.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from core.types import (
    DIRS8,
    EMPTY,
    FOREST,
    MOUNTAIN,
    OCEAN,
    PLAINS,
    PORT,
    SETTLEMENT,
    TERRAIN_TO_CLASS,
    MapAnalysis,
)

__all__ = ["is_dynamic", "extract_context", "compute_cell_context", "analyze_map"]


# ── 1. is_dynamic ─────────────────────────────────────────────────────────────

def is_dynamic(terrain_code: int) -> bool:
    """Return True if the terrain code can change (i.e. not ocean or mountain)."""
    return terrain_code not in (OCEAN, MOUNTAIN)


# ── 2. extract_context ────────────────────────────────────────────────────────

def extract_context(initial_grid, x: int, y: int) -> tuple:
    """Extract a compact context tuple for transition-table lookup.

    Args:
        initial_grid: 2-D list or numpy array indexed as grid[y, x].
        x: column index.
        y: row index.

    Returns:
        (terrain_class, n_settlement_neighbors, n_forest_neighbors, is_coastal)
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
            is_coastal = True  # map edge counts as coastal

    return (terrain_class, n_settlement, n_forest, is_coastal)


# ── 3. compute_cell_context ───────────────────────────────────────────────────

def compute_cell_context(grid, x: int, y: int) -> dict:
    """Compute rich contextual features for cell (x, y) on the initial grid.

    Args:
        grid: 2-D list or numpy array, indexed as grid[y][x].
        x: column index.
        y: row index.

    Returns:
        dict with keys:
            adjacent_forests, adjacent_ocean, adjacent_settlements,
            adjacent_mountains, is_coastal, dist_to_nearest_settlement,
            nearby_settlement_count, is_isolated.
    """
    if isinstance(grid, np.ndarray):
        h, w = grid.shape
        def cell(cy, cx):
            return int(grid[cy, cx])
    else:
        h = len(grid)
        w = len(grid[0]) if h > 0 else 0
        def cell(cy, cx):
            return int(grid[cy][cx])

    adj_forests = 0
    adj_ocean = 0
    adj_settlements = 0
    adj_mountains = 0

    for dy, dx in DIRS8:
        ny, nx = y + dy, x + dx
        if 0 <= ny < h and 0 <= nx < w:
            v = cell(ny, nx)
            if v == FOREST:
                adj_forests += 1
            elif v == OCEAN:
                adj_ocean += 1
            elif v in (SETTLEMENT, PORT):
                adj_settlements += 1
            elif v == MOUNTAIN:
                adj_mountains += 1

    is_coastal = adj_ocean > 0

    # Chebyshev distance to nearest settlement/port and count within radius 3
    dist_to_nearest = max(w, h)  # large sentinel when no settlement exists
    nearby_count = 0
    radius = 3

    for sy in range(h):
        for sx in range(w):
            if (sx, sy) == (x, y):
                continue
            if cell(sy, sx) in (SETTLEMENT, PORT):
                d = max(abs(sx - x), abs(sy - y))  # Chebyshev distance
                if d < dist_to_nearest:
                    dist_to_nearest = d
                if d <= radius:
                    nearby_count += 1

    is_isolated = nearby_count <= 1

    return {
        "adjacent_forests": adj_forests,
        "adjacent_ocean": adj_ocean,
        "adjacent_settlements": adj_settlements,
        "adjacent_mountains": adj_mountains,
        "is_coastal": is_coastal,
        "dist_to_nearest_settlement": dist_to_nearest,
        "nearby_settlement_count": nearby_count,
        "is_isolated": is_isolated,
    }


# ── 4. analyze_map ────────────────────────────────────────────────────────────

def analyze_map(grid) -> MapAnalysis:
    """Analyse an initial grid and return a MapAnalysis dataclass.

    Counts terrain types, performs BFS settlement clustering, detects coastal
    settlements, and computes settlement balance across the four quadrants
    (top-left, top-right, bottom-left, bottom-right).

    Args:
        grid: 2-D numpy array of terrain codes, shape (H, W).

    Returns:
        MapAnalysis dataclass instance.
    """
    arr = grid if isinstance(grid, np.ndarray) else np.asarray(grid)
    h, w = arr.shape

    # ── Terrain counts & distribution ─────────────────────────────────────────
    n_settlements = int(np.sum(arr == SETTLEMENT))
    n_ports = int(np.sum(arr == PORT))
    n_forests = int(np.sum(arr == FOREST))

    unique, counts = np.unique(arr, return_counts=True)
    terrain_distribution = {int(u): int(c) for u, c in zip(unique, counts)}

    # ── BFS settlement clustering (8-connected) ────────────────────────────────
    settlement_positions = list(zip(*np.where(arr == SETTLEMENT)))  # (y, x) pairs
    visited = set()
    clusters = []

    for pos in settlement_positions:
        if pos in visited:
            continue
        # BFS from this settlement
        cluster = []
        queue = deque([pos])
        visited.add(pos)
        while queue:
            cy, cx = queue.popleft()
            cluster.append((cy, cx))
            for dy, dx in DIRS8:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w:
                    nb_pos = (ny, nx)
                    if nb_pos not in visited and arr[ny, nx] == SETTLEMENT:
                        visited.add(nb_pos)
                        queue.append(nb_pos)
        clusters.append(cluster)

    all_isolated = all(len(c) == 1 for c in clusters) if clusters else True

    # ── Coastal settlement detection ───────────────────────────────────────────
    coastal_count = 0
    for sy, sx in settlement_positions:
        for dy, dx in DIRS8:
            ny, nx = sy + dy, sx + dx
            if 0 <= ny < h and 0 <= nx < w:
                if arr[ny, nx] == OCEAN:
                    coastal_count += 1
                    break
            else:
                coastal_count += 1
                break

    # ── Quadrant balance: TL / TR / BL / BR ───────────────────────────────────
    mid_y, mid_x = h // 2, w // 2
    quadrant_balance = np.array([
        int(np.sum(arr[:mid_y, :mid_x] == SETTLEMENT)),   # TL
        int(np.sum(arr[:mid_y, mid_x:] == SETTLEMENT)),   # TR
        int(np.sum(arr[mid_y:, :mid_x] == SETTLEMENT)),   # BL
        int(np.sum(arr[mid_y:, mid_x:] == SETTLEMENT)),   # BR
    ], dtype=float)

    return MapAnalysis(
        n_settlements=n_settlements,
        n_ports=n_ports,
        n_forests=n_forests,
        settlement_clusters=clusters,
        all_isolated=all_isolated,
        coastal_settlements=coastal_count,
        terrain_distribution=terrain_distribution,
        quadrant_balance=quadrant_balance,
    )

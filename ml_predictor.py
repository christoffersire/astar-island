#!/usr/bin/env python3
"""
ML-based terrain predictor with relational features.
Track A3: LightGBM multi-class model.
"""

import numpy as np
from collections import deque

# Terrain codes
OCEAN = 10
PLAINS = 11
EMPTY = 0
SETTLEMENT = 1
PORT = 2
RUIN = 3
FOREST = 4
MOUNTAIN = 5

W, H = 40, 40
NUM_CLASSES = 6

_DIRS8 = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]
_DIRS4 = [(-1,0),(1,0),(0,-1),(0,1)]


def _neighbors(x, y, w=W, h=H, diag=True):
    dirs = _DIRS8 if diag else _DIRS4
    for dy, dx in dirs:
        nx, ny = x + dx, y + dy
        if 0 <= nx < w and 0 <= ny < h:
            yield nx, ny


def _count_adjacent(x, y, grid, code_set, radius=1):
    """Count cells matching code_set within Chebyshev distance radius."""
    count = 0
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx == 0 and dy == 0:
                continue
            nx, ny = x + dx, y + dy
            if 0 <= nx < W and 0 <= ny < H:
                if grid[ny][nx] in code_set:
                    count += 1
    return count


def _distance_to_nearest(x, y, grid, code_set):
    """BFS distance to nearest cell in code_set. Returns W+H if not found."""
    visited = set()
    queue = deque([(x, y, 0)])
    visited.add((x, y))
    while queue:
        cx, cy, dist = queue.popleft()
        if dist > 0 and grid[cy][cx] in code_set:
            return dist
        if dist > 15:  # cap search
            break
        for nx, ny in _neighbors(cx, cy, diag=False):
            if (nx, ny) not in visited:
                visited.add((nx, ny))
                queue.append((nx, ny, dist + 1))
    return 20  # not found


def _coastal_bfs_distance(x, y, grid, target_set):
    """BFS along coastal cells to find nearest cell in target_set."""
    visited = set()
    queue = deque([(x, y, 0)])
    visited.add((x, y))
    while queue:
        cx, cy, dist = queue.popleft()
        if dist > 0 and grid[cy][cx] in target_set:
            return dist
        if dist > 20:
            break
        for nx, ny in _neighbors(cx, cy, diag=True):
            if (nx, ny) not in visited:
                # Only traverse along coastal cells
                is_coastal = any(grid[nny][nnx] == OCEAN
                                for nnx, nny in _neighbors(nx, ny))
                if is_coastal or grid[ny][nx] == OCEAN:
                    visited.add((nx, ny))
                    queue.append((nx, ny, dist + 1))
    return 30  # not reachable


def _forest_cluster_size(x, y, grid):
    """BFS to find connected forest cluster size."""
    if grid[y][x] != FOREST:
        return 0
    visited = set()
    queue = deque([(x, y)])
    visited.add((x, y))
    while queue:
        cx, cy = queue.popleft()
        if len(visited) > 50:  # cap
            return 50
        for nx, ny in _neighbors(cx, cy, diag=False):
            if (nx, ny) not in visited and grid[ny][nx] == FOREST:
                visited.add((nx, ny))
                queue.append((nx, ny))
    return len(visited)


def _settlement_influence(x, y, settlement_positions):
    """Sum of 1/distance^2 from all initial settlements."""
    total = 0.0
    for sx, sy in settlement_positions:
        dist_sq = (x - sx) ** 2 + (y - sy) ** 2
        if dist_sq == 0:
            total += 10.0  # self
        else:
            total += 1.0 / dist_sq
    return total


def precompute_map_features(grid):
    """Precompute map-level features used by all cells."""
    grid_arr = np.array(grid)

    # Find all initial settlement/port positions
    settlement_positions = []
    port_positions = []
    for y in range(H):
        for x in range(W):
            if grid[y][x] == SETTLEMENT:
                settlement_positions.append((x, y))
            elif grid[y][x] == PORT:
                port_positions.append((x, y))

    total_settlements = len(settlement_positions) + len(port_positions)
    all_settl_positions = settlement_positions + port_positions

    return {
        "settlement_positions": settlement_positions,
        "port_positions": port_positions,
        "all_settl_positions": all_settl_positions,
        "total_settlements": total_settlements,
        "settlement_density": total_settlements / (W * H),
    }


def extract_features(x, y, grid, map_features):
    """Extract full feature vector for a single cell."""
    terrain = grid[y][x]
    settl_pos = map_features["all_settl_positions"]

    # One-hot terrain (4 dynamic types)
    is_plains = 1.0 if terrain in (PLAINS, EMPTY) else 0.0
    is_settlement = 1.0 if terrain == SETTLEMENT else 0.0
    is_port = 1.0 if terrain == PORT else 0.0
    is_forest = 1.0 if terrain == FOREST else 0.0
    is_ocean = 1.0 if terrain == OCEAN else 0.0
    is_mountain = 1.0 if terrain == MOUNTAIN else 0.0

    # Adjacent counts r=1
    adj_settlement_r1 = _count_adjacent(x, y, grid, {SETTLEMENT, PORT}, radius=1)
    adj_forest_r1 = _count_adjacent(x, y, grid, {FOREST}, radius=1)
    adj_plains_r1 = _count_adjacent(x, y, grid, {PLAINS, EMPTY}, radius=1)
    adj_ocean_r1 = _count_adjacent(x, y, grid, {OCEAN}, radius=1)
    adj_mountain_r1 = _count_adjacent(x, y, grid, {MOUNTAIN}, radius=1)

    # Adjacent counts r=2
    adj_settlement_r2 = _count_adjacent(x, y, grid, {SETTLEMENT, PORT}, radius=2)
    adj_forest_r2 = _count_adjacent(x, y, grid, {FOREST}, radius=2)

    # Coastal / peninsula
    coastal = 1.0 if adj_ocean_r1 > 0 else 0.0
    peninsula = 1.0 if adj_ocean_r1 >= 3 else 0.0

    # Distance to nearest settlement
    dist_nearest_settlement = _distance_to_nearest(x, y, grid, {SETTLEMENT, PORT})

    # Settlement influence field
    influence = _settlement_influence(x, y, settl_pos)

    # Competition pressure: settlements within r=3, r=5, r=8
    settl_r3 = _count_adjacent(x, y, grid, {SETTLEMENT, PORT}, radius=3)
    settl_r5 = _count_adjacent(x, y, grid, {SETTLEMENT, PORT}, radius=5)
    settl_r8 = _count_adjacent(x, y, grid, {SETTLEMENT, PORT}, radius=8)

    # Port connectivity: ports within coastal BFS distance
    if map_features["port_positions"]:
        dist_nearest_port = _distance_to_nearest(x, y, grid, {PORT})
        # Multi-scale coastal connectivity
        coast_port_d4 = 0
        coast_port_d8 = 0
        coast_port_d12 = 0
        for px, py in map_features["port_positions"]:
            cdist = abs(x - px) + abs(y - py)  # Manhattan as proxy
            if cdist <= 4:
                coast_port_d4 += 1
            if cdist <= 8:
                coast_port_d8 += 1
            if cdist <= 12:
                coast_port_d12 += 1
    else:
        dist_nearest_port = 20
        coast_port_d4 = 0
        coast_port_d8 = 0
        coast_port_d12 = 0

    # Forest cluster size
    forest_cluster = _forest_cluster_size(x, y, grid)

    # Fjord proximity (nearest ocean cell surrounded by land on 2+ sides)
    # Approximated as: distance to ocean through non-ocean cells
    dist_ocean = _distance_to_nearest(x, y, grid, {OCEAN})

    # Map-level
    settlement_density = map_features["settlement_density"]
    total_settlements = map_features["total_settlements"]

    return [
        # One-hot terrain (6)
        is_plains, is_settlement, is_port, is_forest, is_ocean, is_mountain,
        # Adjacent r=1 (5)
        adj_settlement_r1, adj_forest_r1, adj_plains_r1, adj_ocean_r1, adj_mountain_r1,
        # Adjacent r=2 (2)
        adj_settlement_r2, adj_forest_r2,
        # Coastal (2)
        coastal, peninsula,
        # Distance (2)
        dist_nearest_settlement, dist_nearest_port,
        # Influence (1)
        influence,
        # Competition pressure (3)
        settl_r3, settl_r5, settl_r8,
        # Port connectivity multi-scale (3)
        coast_port_d4, coast_port_d8, coast_port_d12,
        # Forest (1)
        forest_cluster,
        # Distance to ocean (1)
        dist_ocean,
        # Map-level (2)
        settlement_density, total_settlements,
    ]


FEATURE_NAMES = [
    "is_plains", "is_settlement", "is_port", "is_forest", "is_ocean", "is_mountain",
    "adj_settlement_r1", "adj_forest_r1", "adj_plains_r1", "adj_ocean_r1", "adj_mountain_r1",
    "adj_settlement_r2", "adj_forest_r2",
    "coastal", "peninsula",
    "dist_nearest_settlement", "dist_nearest_port",
    "influence",
    "settl_r3", "settl_r5", "settl_r8",
    "coast_port_d4", "coast_port_d8", "coast_port_d12",
    "forest_cluster",
    "dist_ocean",
    "settlement_density", "total_settlements",
]


def extract_all_features(grid):
    """Extract features for entire 40x40 grid. Returns (H*W, n_features) array."""
    map_features = precompute_map_features(grid)
    features = []
    for y in range(H):
        for x in range(W):
            features.append(extract_features(x, y, grid, map_features))
    return np.array(features)


def predict_from_model(grid, model):
    """Predict probabilities for entire grid using trained model."""
    X = extract_all_features(grid)
    probs = model.predict(X)  # (H*W, 6)
    pred = probs.reshape(H, W, NUM_CLASSES)
    # Apply floor and normalize
    pred = np.maximum(pred, 0.01)
    pred /= pred.sum(axis=-1, keepdims=True)
    return pred

"""
Feature-based terrain prediction — v1 and v2 feature tables.

Extracted from feature_predictor.py and feature_predictor_v2.py.
Provides:
  - load_cache / extract_seeds: data loading helpers
  - normalize_pred: floor + renormalize probability arrays
  - build_terrain_baseline / predict_terrain_baseline: A1 terrain-type means
  - build_feature_lookup / predict_feature_lookup: A2 feature lookup (v1)
  - build_feature_lookup_v2 / predict_feature_lookup_v2: enhanced features (v2)
"""

import json
import numpy as np
from collections import defaultdict, deque

from core.types import (
    NUM_CLASSES, W, H, DIRS8,
    OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN,
)

MIN_PROB = 0.01


# ── Data loading ─────────────────────────────────────────────────────────────

def load_cache(path="data/ground_truth/cache.json"):
    with open(path) as f:
        return json.load(f)


def extract_seeds(cache):
    """Flatten cache into list of dicts with initial_grid, ground_truth, round_id."""
    seeds = []
    for rnd in cache["rounds"]:
        for seed in rnd["seeds"]:
            if seed.get("ground_truth") is None or seed.get("initial_grid") is None:
                continue
            ig = seed["initial_grid"]
            if isinstance(ig, dict) and "grid" in ig:
                ig = ig["grid"]
            seeds.append({
                "initial_grid": ig,
                "ground_truth": np.array(seed["ground_truth"]),
                "round_id": rnd["round_id"],
            })
    return seeds


# ── Shared helpers ────────────────────────────────────────────────────────────

def normalize_pred(pred):
    """Renormalize pred so every class >= MIN_PROB and each row sums to 1.

    Algorithm:
    1. Normalize the raw values to a valid probability distribution
       (treating all-zero rows as uniform).
    2. Clamp to MIN_PROB from below.
    3. Scale the above-floor mass to fill 1 - n*MIN_PROB, then add floor
       back. This guarantees all values >= MIN_PROB and rows sum to 1.
    """
    n = pred.shape[-1]
    # Step 1: make a valid distribution (handle all-zero rows as uniform)
    row_sum = pred.sum(axis=-1, keepdims=True)
    safe_sum = np.where(row_sum > 0, row_sum, 1.0)
    prob = pred / safe_sum
    # Replace all-zero rows with uniform
    is_zero_row = (row_sum == 0)[..., 0]
    prob[is_zero_row] = 1.0 / n

    # Step 2+3: floor and rescale
    floor_budget = n * MIN_PROB          # e.g. 6 * 0.01 = 0.06
    excess = np.maximum(prob - MIN_PROB, 0.0)
    excess_sum = excess.sum(axis=-1, keepdims=True)
    # When all classes were already at or below floor (rare edge case),
    # just return uniform-ish: distribute evenly at MIN_PROB
    safe_excess = np.where(excess_sum > 0, excess_sum, 1.0)
    scaled_excess = excess / safe_excess * (1.0 - floor_budget)
    result = MIN_PROB + scaled_excess
    return result


def _neighbors(x, y, w=W, h=H):
    for dy, dx in DIRS8:
        nx, ny = x + dx, y + dy
        if 0 <= nx < w and 0 <= ny < h:
            yield nx, ny


def _is_coastal(x, y, grid):
    return any(grid[ny][nx] == OCEAN for nx, ny in _neighbors(x, y))


# ── A1: Terrain-type baseline ─────────────────────────────────────────────────

def build_terrain_baseline(seeds):
    """Compute mean GT distribution per initial terrain type."""
    accum = defaultdict(lambda: np.zeros(NUM_CLASSES))
    counts = defaultdict(int)

    for seed in seeds:
        grid = np.array(seed["initial_grid"])
        gt = seed["ground_truth"]
        for y in range(H):
            for x in range(W):
                terrain = grid[y, x]
                accum[terrain] += gt[y, x]
                counts[terrain] += 1

    baseline = {}
    for terrain in accum:
        baseline[terrain] = accum[terrain] / counts[terrain]
    return baseline


def predict_terrain_baseline(initial_grid, baseline):
    """Predict using terrain-type means only."""
    grid = np.array(initial_grid)
    pred = np.zeros((H, W, NUM_CLASSES))
    for y in range(H):
        for x in range(W):
            terrain = grid[y, x]
            if terrain in baseline:
                pred[y, x] = baseline[terrain]
            else:
                pred[y, x] = 1.0 / NUM_CLASSES
    return normalize_pred(pred)


# ── A2: Feature lookup (v1) ───────────────────────────────────────────────────

def extract_cell_features(x, y, grid):
    """Extract features for a single cell: terrain type + adjacency + coastal."""
    terrain = grid[y][x]

    adj_settlement = 0
    adj_forest = 0
    adj_ocean = 0
    adj_mountain = 0
    adj_plains = 0

    for nx, ny in _neighbors(x, y):
        c = grid[ny][nx]
        if c == SETTLEMENT or c == PORT:
            adj_settlement += 1
        elif c == FOREST:
            adj_forest += 1
        elif c == OCEAN:
            adj_ocean += 1
        elif c == MOUNTAIN:
            adj_mountain += 1
        elif c in (PLAINS, EMPTY):
            adj_plains += 1

    coastal = 1 if adj_ocean > 0 else 0

    # Bin adjacency counts to avoid too-sparse bins
    adj_settlement_bin = min(adj_settlement, 3)  # 0, 1, 2, 3+
    adj_forest_bin = min(adj_forest, 4)          # 0, 1, 2, 3, 4+

    return (terrain, adj_settlement_bin, adj_forest_bin, coastal)


def build_feature_lookup(seeds):
    """Build lookup table: feature_key -> mean GT distribution."""
    accum = defaultdict(lambda: np.zeros(NUM_CLASSES))
    counts = defaultdict(int)

    for seed in seeds:
        grid = seed["initial_grid"]
        gt = seed["ground_truth"]
        for y in range(H):
            for x in range(W):
                key = extract_cell_features(x, y, grid)
                accum[key] += gt[y, x]
                counts[key] += 1

    lookup = {}
    for key in accum:
        lookup[key] = accum[key] / counts[key]
    return lookup


def predict_feature_lookup(initial_grid, lookup, terrain_baseline):
    """Predict using feature lookup with hierarchical fallback."""
    grid = initial_grid
    pred = np.zeros((H, W, NUM_CLASSES))

    for y in range(H):
        for x in range(W):
            key = extract_cell_features(x, y, grid)

            if key in lookup:
                pred[y, x] = lookup[key]
            else:
                # Fallback 1: drop coastal
                terrain, adj_s, adj_f, coastal = key
                fallback1 = (terrain, adj_s, adj_f, 0)
                if fallback1 in lookup:
                    pred[y, x] = lookup[fallback1]
                else:
                    # Fallback 2: drop forest adjacency
                    fallback2 = (terrain, adj_s, 0, 0)
                    if fallback2 in lookup:
                        pred[y, x] = lookup[fallback2]
                    else:
                        # Fallback 3: terrain only
                        t = grid[y][x]
                        if t in terrain_baseline:
                            pred[y, x] = terrain_baseline[t]
                        else:
                            pred[y, x] = 1.0 / NUM_CLASSES

    return normalize_pred(pred)


# ── A3: Feature lookup v2 (enhanced features) ────────────────────────────────

def compute_settlement_distance(grid):
    """BFS distance to nearest settlement/port for each cell."""
    dist = np.full((H, W), 99, dtype=np.int32)
    queue = deque()

    for y in range(H):
        for x in range(W):
            if grid[y][x] in (SETTLEMENT, PORT):
                dist[y, x] = 0
                queue.append((x, y))

    while queue:
        x, y = queue.popleft()
        for nx, ny in _neighbors(x, y):
            if dist[ny, nx] > dist[y, x] + 1:
                dist[ny, nx] = dist[y, x] + 1
                queue.append((nx, ny))

    return dist


def compute_settlement_clusters(grid):
    """Assign cluster IDs and sizes to settlements. Returns cluster_size[y][x]."""
    cluster_size = np.zeros((H, W), dtype=np.int32)
    visited = np.zeros((H, W), dtype=bool)

    for y in range(H):
        for x in range(W):
            if grid[y][x] not in (SETTLEMENT, PORT) or visited[y, x]:
                continue

            # BFS to find cluster
            cluster = []
            queue = deque([(x, y)])
            visited[y, x] = True
            while queue:
                cx, cy = queue.popleft()
                cluster.append((cx, cy))
                for nx, ny in _neighbors(cx, cy):
                    if not visited[ny, nx] and grid[ny][nx] in (SETTLEMENT, PORT):
                        visited[ny, nx] = True
                        queue.append((nx, ny))

            size = len(cluster)
            for cx, cy in cluster:
                cluster_size[cy, cx] = size

    return cluster_size


def _extract_features_v2(x, y, grid, dist_map, cluster_map):
    """Extract enhanced features for a single cell."""
    terrain = grid[y][x]

    adj_settlement = 0
    adj_forest = 0
    adj_ocean = 0
    adj_mountain = 0
    adj_plains = 0

    for nx, ny in _neighbors(x, y):
        c = grid[ny][nx]
        if c in (SETTLEMENT, PORT):
            adj_settlement += 1
        elif c == FOREST:
            adj_forest += 1
        elif c == OCEAN:
            adj_ocean += 1
        elif c == MOUNTAIN:
            adj_mountain += 1
        elif c in (PLAINS, EMPTY):
            adj_plains += 1

    coastal = 1 if adj_ocean > 0 else 0

    # Binned features
    adj_s_bin = min(adj_settlement, 3)  # 0, 1, 2, 3+
    adj_f_bin = min(adj_forest, 4)      # 0, 1, 2, 3, 4+
    adj_m_bin = min(adj_mountain, 2)    # 0, 1, 2+

    # Distance to nearest settlement
    dist = dist_map[y, x]
    dist_bin = min(dist, 5)  # 0, 1, 2, 3, 4, 5+

    # Cluster size (for settlements)
    cluster = cluster_map[y, x]
    if cluster == 0:
        cluster_bin = 0  # not a settlement
    elif cluster <= 2:
        cluster_bin = 1  # isolated or pair
    elif cluster <= 5:
        cluster_bin = 2  # small cluster
    else:
        cluster_bin = 3  # large cluster

    # Room to grow (relevant for expansion)
    adj_plains_bin = min(adj_plains, 3)  # 0, 1, 2, 3+

    return (terrain, adj_s_bin, adj_f_bin, coastal, dist_bin, cluster_bin, adj_plains_bin)


def _extract_features_v2_fallback(x, y, grid, dist_map, cluster_map):
    """Simpler feature set for fallback."""
    terrain = grid[y][x]

    adj_settlement = 0
    adj_forest = 0
    adj_ocean = 0

    for nx, ny in _neighbors(x, y):
        c = grid[ny][nx]
        if c in (SETTLEMENT, PORT):
            adj_settlement += 1
        elif c == FOREST:
            adj_forest += 1
        elif c == OCEAN:
            adj_ocean += 1

    coastal = 1 if adj_ocean > 0 else 0
    adj_s_bin = min(adj_settlement, 3)
    adj_f_bin = min(adj_forest, 4)

    dist = dist_map[y, x]
    dist_bin = min(dist, 5)

    return (terrain, adj_s_bin, adj_f_bin, coastal, dist_bin)


def build_feature_lookup_v2(seeds):
    """Build lookup table using enhanced features."""
    accum = defaultdict(lambda: np.zeros(NUM_CLASSES))
    counts = defaultdict(int)

    for seed in seeds:
        grid = seed["initial_grid"]
        gt = seed["ground_truth"]

        dist_map = compute_settlement_distance(grid)
        cluster_map = compute_settlement_clusters(grid)

        for y in range(H):
            for x in range(W):
                key = _extract_features_v2(x, y, grid, dist_map, cluster_map)
                accum[key] += gt[y, x]
                counts[key] += 1

    lookup = {}
    for key in accum:
        lookup[key] = accum[key] / counts[key]
    return lookup


def predict_feature_lookup_v2(initial_grid, lookup, terrain_baseline):
    """Predict using v2 features with hierarchical fallback."""
    grid = initial_grid
    dist_map = compute_settlement_distance(grid)
    cluster_map = compute_settlement_clusters(grid)

    pred = np.zeros((H, W, NUM_CLASSES))

    for y in range(H):
        for x in range(W):
            key = _extract_features_v2(x, y, grid, dist_map, cluster_map)

            if key in lookup:
                pred[y, x] = lookup[key]
            else:
                # Fallback 1: drop adj_plains_bin
                fb1 = key[:6] + (0,)
                if fb1 in lookup:
                    pred[y, x] = lookup[fb1]
                else:
                    # Fallback 2: drop cluster_bin
                    fb2 = key[:5] + (0, 0)
                    if fb2 in lookup:
                        pred[y, x] = lookup[fb2]
                    else:
                        # Fallback 3: simpler features
                        fb3 = _extract_features_v2_fallback(x, y, grid, dist_map, cluster_map)
                        if fb3 in lookup:
                            pred[y, x] = lookup[fb3]
                        else:
                            # Fallback 4: v1-style features (local to this file)
                            fb4 = extract_cell_features(x, y, grid)
                            if fb4 in lookup:
                                pred[y, x] = lookup[fb4]
                            else:
                                # Fallback 5: terrain baseline
                                t = grid[y][x]
                                if t in terrain_baseline:
                                    pred[y, x] = terrain_baseline[t]
                                else:
                                    pred[y, x] = 1.0 / NUM_CLASSES

    return normalize_pred(pred)

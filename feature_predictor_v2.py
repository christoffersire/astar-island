#!/usr/bin/env python3
"""
Enhanced feature predictor v2 — richer features for better per-cell predictions.

New features beyond v1:
- Distance to nearest settlement (not just adjacent count)
- Number of settlements within radius 2 and 3
- Settlement cluster membership (isolated, small cluster, large cluster)
- Adjacent empty/plains count (room to grow)
- Total land neighbors (non-ocean, non-mountain)
"""

import numpy as np
from collections import defaultdict, deque

from feature_predictor import (
    load_cache, extract_seeds, normalize_pred, weighted_kl_score,
    build_terrain_baseline, predict_terrain_baseline,
    NUM_CLASSES, W, H, MIN_PROB,
    OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN,
    _neighbors, _DIRS8,
)

# ── Distance map computation ────────────────────────────────────────────────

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


def count_settlements_in_radius(x, y, grid, radius):
    """Count settlements within Manhattan distance 'radius'."""
    count = 0
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if abs(dx) + abs(dy) > radius or (dx == 0 and dy == 0):
                continue
            nx, ny = x + dx, y + dy
            if 0 <= nx < W and 0 <= ny < H:
                if grid[ny][nx] in (SETTLEMENT, PORT):
                    count += 1
    return count


# ── Feature extraction ──────────────────────────────────────────────────────

def extract_features_v2(x, y, grid, dist_map, cluster_map):
    """Extract enhanced features for a single cell."""
    terrain = grid[y][x]

    adj_settlement = 0
    adj_forest = 0
    adj_ocean = 0
    adj_mountain = 0
    adj_plains = 0
    adj_land = 0  # non-ocean non-mountain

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

        if c not in (OCEAN, MOUNTAIN):
            adj_land += 1

    coastal = 1 if adj_ocean > 0 else 0

    # Binned features
    adj_s_bin = min(adj_settlement, 3)  # 0, 1, 2, 3+
    adj_f_bin = min(adj_forest, 4)  # 0, 1, 2, 3, 4+
    adj_m_bin = min(adj_mountain, 2)  # 0, 1, 2+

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


def extract_features_v2_fallback(x, y, grid, dist_map, cluster_map):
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


# ── Build and predict ────────────────────────────────────────────────────────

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
                key = extract_features_v2(x, y, grid, dist_map, cluster_map)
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
            key = extract_features_v2(x, y, grid, dist_map, cluster_map)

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
                        fb3 = extract_features_v2_fallback(x, y, grid, dist_map, cluster_map)
                        if fb3 in lookup:
                            pred[y, x] = lookup[fb3]
                        else:
                            # Fallback 4: v1-style features
                            from feature_predictor import extract_cell_features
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


# ── Evaluation ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from feature_predictor import (
        build_feature_lookup, predict_feature_lookup,
        evaluate_round_held_out,
    )

    cache = load_cache()
    all_seeds = extract_seeds(cache)
    print(f"Loaded {len(all_seeds)} seeds from {len(cache['rounds'])} rounds\n")

    # v1 baseline
    print("=" * 60)
    print("v1: Original features")
    print("=" * 60)

    def v1_factory(train_seeds):
        lookup = build_feature_lookup(train_seeds)
        baseline = build_terrain_baseline(train_seeds)
        return lambda grid: predict_feature_lookup(grid, lookup, baseline)

    results_v1 = evaluate_round_held_out(all_seeds, v1_factory)
    for round_id, res in results_v1.items():
        print(f"  {round_id[:8]}: {res['mean_score']:.2f}")
    overall_v1 = np.mean([r["mean_score"] for r in results_v1.values()])
    print(f"  OVERALL: {overall_v1:.2f}\n")

    # v2 enhanced
    print("=" * 60)
    print("v2: Enhanced features (distance, cluster, adj_plains)")
    print("=" * 60)

    def v2_factory(train_seeds):
        lookup = build_feature_lookup_v2(train_seeds)
        baseline = build_terrain_baseline(train_seeds)
        return lambda grid: predict_feature_lookup_v2(grid, lookup, baseline)

    results_v2 = evaluate_round_held_out(all_seeds, v2_factory)
    for round_id, res in results_v2.items():
        print(f"  {round_id[:8]}: {res['mean_score']:.2f}")
    overall_v2 = np.mean([r["mean_score"] for r in results_v2.values()])
    print(f"  OVERALL: {overall_v2:.2f}\n")

    print(f"v1={overall_v1:.2f} → v2={overall_v2:.2f} ({overall_v2 - overall_v1:+.2f})")

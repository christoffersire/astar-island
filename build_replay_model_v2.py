#!/usr/bin/env python3
"""
Build combined GT + replay v2 feature model.

Processes replay data (from GCS or local) to create a feature lookup table
using v2 features (7-tuple: terrain, adj_s, adj_f, coastal, dist, cluster, adj_plains).

Outputs: data/replay_model_v2.json — a serialized lookup table loadable by solve_v6.

Usage:
  python build_replay_model_v2.py                   # build from local data/replays/
  python build_replay_model_v2.py --replay-dir PATH  # custom replay dir
"""

import json
import os
import sys
import numpy as np
from collections import defaultdict, deque
from glob import glob

NUM_CLASSES = 6
MIN_PROB = 0.01
W, H = 40, 40

OCEAN, PLAINS, EMPTY = 10, 11, 0
SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN = 1, 2, 3, 4, 5

_DIRS8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _neighbors(x, y):
    for dy, dx in _DIRS8:
        nx, ny = x + dx, y + dy
        if 0 <= nx < W and 0 <= ny < H:
            yield nx, ny


def map_to_class(v):
    if v in (EMPTY, OCEAN, PLAINS):
        return 0
    return {SETTLEMENT: 1, PORT: 2, RUIN: 3, FOREST: 4, MOUNTAIN: 5}.get(v, 0)


TERRAIN_TO_CLASS = {}
for _t in (EMPTY, OCEAN, PLAINS):
    TERRAIN_TO_CLASS[_t] = 0
for _t, _c in [(SETTLEMENT, 1), (PORT, 2), (RUIN, 3), (FOREST, 4), (MOUNTAIN, 5)]:
    TERRAIN_TO_CLASS[_t] = _c


# ── V2 feature extraction (same as feature_predictor_v2.py) ──────────────────

def compute_settlement_distance(grid):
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
    cluster_size = np.zeros((H, W), dtype=np.int32)
    visited = np.zeros((H, W), dtype=bool)
    for y in range(H):
        for x in range(W):
            if grid[y][x] not in (SETTLEMENT, PORT) or visited[y, x]:
                continue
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
            for cx, cy in cluster:
                cluster_size[cy, cx] = len(cluster)
    return cluster_size


def extract_features_v2(x, y, grid, dist_map, cluster_map):
    terrain = grid[y][x]
    adj_s = adj_f = adj_ocean = adj_plains = 0
    for nx, ny in _neighbors(x, y):
        c = grid[ny][nx]
        if c in (SETTLEMENT, PORT):
            adj_s += 1
        elif c == FOREST:
            adj_f += 1
        elif c == OCEAN:
            adj_ocean += 1
        elif c in (PLAINS, EMPTY):
            adj_plains += 1

    coastal = 1 if adj_ocean > 0 else 0
    adj_s_bin = min(adj_s, 3)
    adj_f_bin = min(adj_f, 4)
    dist_bin = min(int(dist_map[y, x]), 5)

    cluster = cluster_map[y, x]
    if cluster == 0:
        cluster_bin = 0
    elif cluster <= 2:
        cluster_bin = 1
    elif cluster <= 5:
        cluster_bin = 2
    else:
        cluster_bin = 3

    adj_plains_bin = min(adj_plains, 3)
    return (terrain, adj_s_bin, adj_f_bin, coastal, dist_bin, cluster_bin, adj_plains_bin)


# ── Markov context extraction (for Markov predictor) ─────────────────────────

def cell_context_markov(grid, x, y):
    """Context key for Markov transition matrices."""
    terrain = grid[y][x]
    if terrain in (OCEAN, MOUNTAIN):
        return None
    n_s = n_f = n_ocean = 0
    for nx, ny in _neighbors(x, y):
        nb = grid[ny][nx]
        if nb in (SETTLEMENT, PORT):
            n_s += 1
        elif nb == FOREST:
            n_f += 1
        elif nb == OCEAN:
            n_ocean += 1
    terrain_cls = TERRAIN_TO_CLASS.get(terrain, 0)
    return (terrain_cls, min(n_s, 3), min(n_f, 3), int(n_ocean > 0))


# ── Build from replays ───────────────────────────────────────────────────────

def build_v2_model(replay_dir, gt_cache_path="data/ground_truth_cache.json",
                   gt_weight=1.0, replay_weight=0.1,
                   max_replays_per_seed=100):
    """Build combined GT + replay v2 feature lookup.

    Returns:
        model dict with:
        - lookup: {feature_key_str: [p0..p5]} — combined v2 feature lookup
        - baseline: {terrain_str: [p0..p5]} — terrain-only baseline
        - markov_transitions: {context_str: [[6x6]]} — Markov transition counts
        - markov_direct: {context_str: [p0..p5]} — direct year0→50 distributions
        - regime_lookups: {regime: {feature_key_str: [p0..p5]}}
        - regime_baselines: {regime: {terrain_str: [p0..p5]}}
        - stats: summary statistics
    """
    # Accumulators for v2 feature lookup
    accum = defaultdict(lambda: np.zeros(NUM_CLASSES))
    counts = defaultdict(float)
    terrain_accum = defaultdict(lambda: np.zeros(NUM_CLASSES))
    terrain_counts = defaultdict(float)

    # Per-regime accumulators
    regime_accum = defaultdict(lambda: defaultdict(lambda: np.zeros(NUM_CLASSES)))
    regime_counts = defaultdict(lambda: defaultdict(float))
    regime_terrain_accum = defaultdict(lambda: defaultdict(lambda: np.zeros(NUM_CLASSES)))
    regime_terrain_counts = defaultdict(lambda: defaultdict(float))

    # Markov transition accumulators
    markov_transitions = defaultdict(lambda: np.zeros((NUM_CLASSES, NUM_CLASSES)))
    markov_direct = defaultdict(lambda: np.zeros(NUM_CLASSES))
    markov_direct_n = defaultdict(int)

    stats = {"n_gt_seeds": 0, "n_replay_runs": 0, "n_replay_seeds": 0,
             "regime_stats": []}

    # ── Step 1: Load GT cache ────────────────────────────────────────────
    if os.path.exists(gt_cache_path):
        with open(gt_cache_path) as f:
            cache = json.load(f)

        for rnd in cache.get("rounds", []):
            for seed in rnd.get("seeds", []):
                gt = seed.get("ground_truth")
                ig = seed.get("initial_grid")
                if gt is None or ig is None:
                    continue
                if isinstance(ig, dict) and "grid" in ig:
                    ig = ig["grid"]

                gt = np.array(gt)
                dist_map = compute_settlement_distance(ig)
                cluster_map = compute_settlement_clusters(ig)

                for y in range(H):
                    for x in range(W):
                        key = extract_features_v2(x, y, ig, dist_map, cluster_map)
                        accum[key] += gt[y, x] * gt_weight
                        counts[key] += gt_weight
                        terrain_accum[ig[y][x]] += gt[y, x] * gt_weight
                        terrain_counts[ig[y][x]] += gt_weight

                stats["n_gt_seeds"] += 1

        print(f"  GT cache: {stats['n_gt_seeds']} seeds, "
              f"{len(accum)} feature keys")

    # ── Step 2: Process replays ──────────────────────────────────────────
    if os.path.exists(replay_dir):
        round_dirs = sorted([
            d for d in os.listdir(replay_dir)
            if os.path.isdir(os.path.join(replay_dir, d))
        ])

        for round_id in round_dirs:
            round_path = os.path.join(replay_dir, round_id)
            seed_dirs = sorted([
                d for d in os.listdir(round_path)
                if d.startswith("seed_") and os.path.isdir(os.path.join(round_path, d))
            ])

            for seed_dir_name in seed_dirs:
                seed_path = os.path.join(round_path, seed_dir_name)
                files = sorted([
                    f for f in os.listdir(seed_path) if f.endswith(".json")
                ])[:max_replays_per_seed]

                if not files:
                    continue

                # Load first replay to get initial grid
                with open(os.path.join(seed_path, files[0])) as f:
                    first = json.load(f)
                initial_grid = first["frames"][0]["grid"]

                # Pre-compute features for this grid
                dist_map = compute_settlement_distance(initial_grid)
                cluster_map = compute_settlement_clusters(initial_grid)

                # Detect regime from this seed's replays (sample first 20)
                sample_files = files[:20]
                survival_rates = []
                for fname in sample_files:
                    try:
                        with open(os.path.join(seed_path, fname)) as f:
                            replay = json.load(f)
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        continue
                    final_grid = replay["frames"][-1]["grid"]
                    init_pos = set()
                    for y in range(H):
                        for x in range(W):
                            if initial_grid[y][x] in (SETTLEMENT, PORT):
                                init_pos.add((x, y))
                    n_surv = sum(1 for x, y in init_pos
                                 if map_to_class(final_grid[y][x]) in (1, 2))
                    survival_rates.append(n_surv / max(len(init_pos), 1))

                avg_surv = np.mean(survival_rates)
                regime = "collapse" if avg_surv < 0.10 else "survival"

                stats["regime_stats"].append({
                    "round": round_id[:8],
                    "seed": seed_dir_name,
                    "regime": regime,
                    "survival": round(avg_surv, 3),
                    "n_runs": len(files),
                })
                stats["n_replay_seeds"] += 1

                # Process all replay runs
                for fname in files:
                    try:
                        with open(os.path.join(seed_path, fname)) as f:
                            replay = json.load(f)
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        continue

                    frames = replay["frames"]
                    final_grid = frames[-1]["grid"]

                    # V2 feature accumulation (year 0 → year 50 outcome)
                    for y in range(H):
                        for x in range(W):
                            cls = map_to_class(final_grid[y][x])
                            one_hot = np.zeros(NUM_CLASSES)
                            one_hot[cls] = 1.0

                            key = extract_features_v2(x, y, initial_grid, dist_map, cluster_map)
                            accum[key] += one_hot * replay_weight
                            counts[key] += replay_weight
                            terrain_accum[initial_grid[y][x]] += one_hot * replay_weight
                            terrain_counts[initial_grid[y][x]] += replay_weight

                            regime_accum[regime][key] += one_hot * replay_weight
                            regime_counts[regime][key] += replay_weight
                            regime_terrain_accum[regime][initial_grid[y][x]] += one_hot * replay_weight
                            regime_terrain_counts[regime][initial_grid[y][x]] += replay_weight

                    # Markov transitions (all frame pairs)
                    for t in range(len(frames) - 1):
                        grid_t = frames[t]["grid"]
                        grid_t1 = frames[t + 1]["grid"]
                        for y in range(H):
                            for x in range(W):
                                ctx = cell_context_markov(initial_grid, x, y)
                                if ctx is None:
                                    continue
                                cls_t = TERRAIN_TO_CLASS.get(grid_t[y][x], 0)
                                cls_t1 = TERRAIN_TO_CLASS.get(grid_t1[y][x], 0)
                                markov_transitions[ctx][cls_t, cls_t1] += 1

                    # Direct year0→50 for Markov
                    for y in range(H):
                        for x in range(W):
                            ctx = cell_context_markov(initial_grid, x, y)
                            if ctx is None:
                                continue
                            cls_50 = TERRAIN_TO_CLASS.get(final_grid[y][x], 0)
                            markov_direct[ctx][cls_50] += 1
                            markov_direct_n[ctx] += 1

                    stats["n_replay_runs"] += 1

                if stats["n_replay_runs"] % 100 == 0:
                    print(f"    Processed {stats['n_replay_runs']} replays...",
                          flush=True)

    # ── Step 3: Build lookup tables ──────────────────────────────────────
    lookup = {}
    for key in accum:
        if counts[key] > 0:
            lookup[key] = accum[key] / counts[key]

    baseline = {}
    for t in terrain_accum:
        if terrain_counts[t] > 0:
            baseline[t] = terrain_accum[t] / terrain_counts[t]

    regime_lookups = {}
    regime_baselines = {}
    for regime in regime_accum:
        rl = {}
        for key in regime_accum[regime]:
            if regime_counts[regime][key] > 0:
                rl[key] = regime_accum[regime][key] / regime_counts[regime][key]
        regime_lookups[regime] = rl

        rb = {}
        for t in regime_terrain_accum[regime]:
            if regime_terrain_counts[regime][t] > 0:
                rb[t] = regime_terrain_accum[regime][t] / regime_terrain_counts[regime][t]
        regime_baselines[regime] = rb

    # Normalize Markov transitions
    markov_matrices = {}
    for ctx, counts_mat in markov_transitions.items():
        row_sums = counts_mat.sum(axis=1, keepdims=True)
        row_sums = np.maximum(row_sums, 1)
        markov_matrices[ctx] = counts_mat / row_sums

    markov_direct_dist = {}
    for ctx in markov_direct:
        if markov_direct_n[ctx] > 0:
            markov_direct_dist[ctx] = markov_direct[ctx] / markov_direct_n[ctx]

    stats["n_feature_keys"] = len(lookup)
    stats["n_markov_contexts"] = len(markov_matrices)
    stats["n_markov_transitions"] = sum(
        int(m.sum()) for m in markov_transitions.values()
    )

    print(f"\n  Model built:")
    print(f"    GT seeds: {stats['n_gt_seeds']}")
    print(f"    Replay runs: {stats['n_replay_runs']} "
          f"from {stats['n_replay_seeds']} seeds")
    print(f"    V2 feature keys: {stats['n_feature_keys']}")
    print(f"    Markov contexts: {stats['n_markov_contexts']}")
    print(f"    Markov transitions: {stats['n_markov_transitions']:,}")
    for regime in sorted(regime_lookups.keys()):
        print(f"    Regime '{regime}': {len(regime_lookups[regime])} keys")

    return {
        "lookup": lookup,
        "baseline": baseline,
        "regime_lookups": regime_lookups,
        "regime_baselines": regime_baselines,
        "markov_matrices": markov_matrices,
        "markov_direct": markov_direct_dist,
        "stats": stats,
    }


# ── Serialization ────────────────────────────────────────────────────────────

def save_model(model, path="data/replay_model_v2.json"):
    """Serialize model to JSON."""
    def arr_to_list(d):
        out = {}
        for k, v in d.items():
            key_str = str(k)
            if isinstance(v, np.ndarray):
                out[key_str] = v.tolist()
            else:
                out[key_str] = v
        return out

    serializable = {
        "lookup": arr_to_list(model["lookup"]),
        "baseline": arr_to_list(model["baseline"]),
        "regime_lookups": {
            regime: arr_to_list(lk)
            for regime, lk in model["regime_lookups"].items()
        },
        "regime_baselines": {
            regime: arr_to_list(lk)
            for regime, lk in model["regime_baselines"].items()
        },
        "markov_matrices": {
            str(ctx): mat.tolist()
            for ctx, mat in model["markov_matrices"].items()
        },
        "markov_direct": arr_to_list(model["markov_direct"]),
        "stats": model["stats"],
    }

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(serializable, f)
    size_mb = os.path.getsize(path) / 1024 / 1024
    print(f"\n  Saved to {path} ({size_mb:.1f} MB)")


def load_model(path="data/replay_model_v2.json"):
    """Load serialized model."""
    with open(path) as f:
        data = json.load(f)

    def parse_lookup(d):
        return {eval(k): np.array(v) for k, v in d.items()}

    model = {
        "lookup": parse_lookup(data["lookup"]),
        "baseline": parse_lookup(data["baseline"]),
        "regime_lookups": {
            regime: parse_lookup(lk)
            for regime, lk in data["regime_lookups"].items()
        },
        "regime_baselines": {
            regime: parse_lookup(lk)
            for regime, lk in data["regime_baselines"].items()
        },
        "markov_matrices": {
            eval(k): np.array(v)
            for k, v in data["markov_matrices"].items()
        },
        "markov_direct": parse_lookup(data["markov_direct"]),
        "stats": data["stats"],
    }
    return model


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay-dir", default="data/replays")
    parser.add_argument("--gt-cache", default="data/ground_truth_cache.json")
    parser.add_argument("--output", default="data/replay_model_v2.json")
    parser.add_argument("--gt-weight", type=float, default=1.0)
    parser.add_argument("--replay-weight", type=float, default=0.1)
    parser.add_argument("--max-replays", type=int, default=100)
    args = parser.parse_args()

    print("=" * 60)
    print("BUILD REPLAY MODEL V2")
    print("=" * 60)
    print(f"  Replay dir: {args.replay_dir}")
    print(f"  GT cache: {args.gt_cache}")
    print(f"  GT weight: {args.gt_weight}, Replay weight: {args.replay_weight}")
    print()

    model = build_v2_model(
        replay_dir=args.replay_dir,
        gt_cache_path=args.gt_cache,
        gt_weight=args.gt_weight,
        replay_weight=args.replay_weight,
        max_replays_per_seed=args.max_replays,
    )
    save_model(model, args.output)

#!/usr/bin/env python3
"""
Feature-based terrain predictor — replaces the hand-coded simulator.

A1: Terrain-type baseline (mean GT per terrain type)
A2: Feature lookup (terrain + adjacency + coastal)
"""

import json
import numpy as np
from collections import defaultdict

NUM_CLASSES = 6
MIN_PROB = 0.01
W, H = 40, 40

# Terrain codes
OCEAN = 10
PLAINS = 11
EMPTY = 0
SETTLEMENT = 1
PORT = 2
RUIN = 3
FOREST = 4
MOUNTAIN = 5

TERRAIN_CODES = {OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN}

_DIRS8 = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]


def load_cache(path="data/ground_truth_cache.json"):
    with open(path) as f:
        return json.load(f)


def extract_seeds(cache):
    """Flatten cache into list of (initial_grid, ground_truth, round_id) tuples."""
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


def normalize_pred(pred):
    pred = np.maximum(pred, MIN_PROB)
    pred /= pred.sum(axis=-1, keepdims=True)
    return pred


def _neighbors(x, y, w=W, h=H):
    for dy, dx in _DIRS8:
        nx, ny = x + dx, y + dy
        if 0 <= nx < w and 0 <= ny < h:
            yield nx, ny


def _is_coastal(x, y, grid):
    return any(grid[ny][nx] == OCEAN for nx, ny in _neighbors(x, y))


# ── Scoring ──────────────────────────────────────────────────────────────────

def entropy(p):
    p_safe = np.maximum(p, 1e-10)
    return -np.sum(p_safe * np.log(p_safe), axis=-1)


def kl_divergence(p, q):
    p_safe = np.maximum(p, 1e-10)
    q_safe = np.maximum(q, 1e-10)
    return np.sum(p_safe * np.log(p_safe / q_safe), axis=-1)


def weighted_kl_score(ground_truth, prediction):
    """Competition score: 0-100, higher is better."""
    kl = kl_divergence(ground_truth, prediction)
    ent = entropy(ground_truth)
    mask = ent > 0.01
    if mask.sum() == 0:
        return 100.0
    weighted_kl = np.average(kl[mask], weights=ent[mask])
    return max(0, min(100, 100 * np.exp(-3 * weighted_kl)))


# ── A1: Terrain-type baseline ────────────────────────────────────────────────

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


# ── A2: Feature lookup ───────────────────────────────────────────────────────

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
    adj_forest_bin = min(adj_forest, 4)  # 0, 1, 2, 3, 4+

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


# ── Evaluation ───────────────────────────────────────────────────────────────

def evaluate_round_held_out(seeds, predictor_fn):
    """Leave-one-round-out evaluation. Returns per-round scores."""
    round_ids = list(set(s["round_id"] for s in seeds))
    results = {}

    for held_out_round in round_ids:
        train_seeds = [s for s in seeds if s["round_id"] != held_out_round]
        test_seeds = [s for s in seeds if s["round_id"] == held_out_round]

        # Build model on train
        model = predictor_fn(train_seeds)

        # Evaluate on test
        scores = []
        dynamic_scores = []
        for seed in test_seeds:
            pred = model(seed["initial_grid"])
            gt = seed["ground_truth"]

            score = weighted_kl_score(gt, pred)
            scores.append(score)

            # Dynamic cells only (near initial settlements/ports)
            grid = np.array(seed["initial_grid"])
            dynamic_mask = (grid == SETTLEMENT) | (grid == PORT)
            # Expand to include neighbors
            expanded = np.zeros_like(dynamic_mask)
            for y in range(H):
                for x in range(W):
                    if dynamic_mask[y, x]:
                        expanded[y, x] = True
                        for nx, ny in _neighbors(x, y):
                            expanded[ny, nx] = True
            ent = entropy(gt)
            dynamic_cells = expanded & (ent > 0.01)
            if dynamic_cells.sum() > 0:
                kl = kl_divergence(gt, pred)
                wkl = np.average(kl[dynamic_cells], weights=ent[dynamic_cells])
                dscore = max(0, min(100, 100 * np.exp(-3 * wkl)))
                dynamic_scores.append(dscore)

        results[held_out_round] = {
            "mean_score": np.mean(scores),
            "per_seed": scores,
            "dynamic_cell_score": np.mean(dynamic_scores) if dynamic_scores else None,
        }

    return results


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    cache = load_cache()
    all_seeds = extract_seeds(cache)
    print(f"Loaded {len(all_seeds)} seeds from {len(cache['rounds'])} rounds\n")

    # ── A1: Terrain baseline ─────────────────────────────────────────────────
    print("=" * 60)
    print("A1: TERRAIN-TYPE BASELINE")
    print("=" * 60)

    def terrain_predictor_factory(train_seeds):
        baseline = build_terrain_baseline(train_seeds)
        return lambda grid: predict_terrain_baseline(grid, baseline)

    results_a1 = evaluate_round_held_out(all_seeds, terrain_predictor_factory)
    for round_id, res in results_a1.items():
        ds = res['dynamic_cell_score']
        ds_str = f"{ds:.2f}" if ds is not None else "N/A"
        print(f"  Round {round_id[:8]}: mean={res['mean_score']:.2f} dynamic={ds_str}")
        print(f"    Per-seed: {[f'{s:.2f}' for s in res['per_seed']]}")
    overall_a1 = np.mean([r["mean_score"] for r in results_a1.values()])
    print(f"  OVERALL: {overall_a1:.2f}/100\n")

    # ── A2: Feature lookup ───────────────────────────────────────────────────
    print("=" * 60)
    print("A2: FEATURE LOOKUP (terrain + adjacency + coastal)")
    print("=" * 60)

    def feature_predictor_factory(train_seeds):
        lookup = build_feature_lookup(train_seeds)
        baseline = build_terrain_baseline(train_seeds)
        return lambda grid: predict_feature_lookup(grid, lookup, baseline)

    results_a2 = evaluate_round_held_out(all_seeds, feature_predictor_factory)
    for round_id, res in results_a2.items():
        ds = res['dynamic_cell_score']
        ds_str = f"{ds:.2f}" if ds is not None else "N/A"
        print(f"  Round {round_id[:8]}: mean={res['mean_score']:.2f} dynamic={ds_str}")
        print(f"    Per-seed: {[f'{s:.2f}' for s in res['per_seed']]}")
    overall_a2 = np.mean([r["mean_score"] for r in results_a2.values()])
    print(f"  OVERALL: {overall_a2:.2f}/100\n")

    print("=" * 60)
    print(f"Summary: A1={overall_a1:.2f}  A2={overall_a2:.2f}")
    print("=" * 60)

#!/usr/bin/env python3
"""
Test: Can replay data from rounds 1-5 predict round 6?

1. Build per-cell distributions from replay final frames (rounds 1-5)
2. Train feature lookup on these replay-derived distributions
3. Score against R6 ground truth from /analysis
4. Compare to solve_v2 baseline
"""

import json
import os
import numpy as np
from collections import defaultdict
from glob import glob

from feature_predictor import (
    load_cache, extract_seeds, weighted_kl_score,
    build_feature_lookup, build_terrain_baseline, predict_feature_lookup,
    extract_cell_features, normalize_pred,
    NUM_CLASSES, W, H, MIN_PROB,
)
from regime_predictor import classify_round_regime

R6_ID = "ae78003a-4efe-425a-881a-d16a39bca0ad"


def map_to_class(cell_value):
    if cell_value in (0, 10, 11):
        return 0
    return {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}.get(cell_value, 0)


def load_replay_distributions(replay_dir):
    """Load all replay runs from a directory, build per-cell distribution."""
    runs = sorted(glob(os.path.join(replay_dir, "run_*.json")))
    if not runs:
        return None, None

    counts = np.zeros((H, W, NUM_CLASSES), dtype=np.float64)
    initial_grid = None

    for run_path in runs:
        with open(run_path) as f:
            data = json.load(f)
        if initial_grid is None:
            initial_grid = data["frames"][0]["grid"]
        final_grid = data["frames"][-1]["grid"]
        for y in range(H):
            for x in range(W):
                cls = map_to_class(final_grid[y][x])
                counts[y, x, cls] += 1

    total = counts.sum(axis=-1, keepdims=True)
    prob = np.where(total > 0, counts / total, 1.0 / NUM_CLASSES)
    prob = np.maximum(prob, MIN_PROB)
    prob /= prob.sum(axis=-1, keepdims=True)
    return initial_grid, prob


def build_feature_lookup_from_replays(replay_seeds):
    """Build feature lookup from replay-derived distributions."""
    accum = defaultdict(lambda: np.zeros(NUM_CLASSES))
    counts = defaultdict(int)

    for initial_grid, distribution in replay_seeds:
        for y in range(H):
            for x in range(W):
                key = extract_cell_features(x, y, initial_grid)
                accum[key] += distribution[y, x]
                counts[key] += 1

    lookup = {}
    for key in accum:
        lookup[key] = accum[key] / counts[key]
    return lookup


def build_terrain_baseline_from_replays(replay_seeds):
    """Build terrain baseline from replay-derived distributions."""
    accum = defaultdict(lambda: np.zeros(NUM_CLASSES))
    counts = defaultdict(int)

    for initial_grid, distribution in replay_seeds:
        for y in range(H):
            for x in range(W):
                terrain = initial_grid[y][x]
                accum[terrain] += distribution[y, x]
                counts[terrain] += 1

    baseline = {}
    for terrain in accum:
        baseline[terrain] = accum[terrain] / counts[terrain]
    return baseline


def main():
    # Load R6 ground truth for scoring
    cache = load_cache()
    all_seeds = extract_seeds(cache)
    r6_seeds = [s for s in all_seeds if s["round_id"] == R6_ID]

    if not r6_seeds:
        print("R6 not in cache, running cache_ground_truth.py first...")
        os.system(f'AINM_TOKEN="{os.environ["AINM_TOKEN"]}" python3 cache_ground_truth.py')
        cache = load_cache()
        all_seeds = extract_seeds(cache)
        r6_seeds = [s for s in all_seeds if s["round_id"] == R6_ID]

    print(f"R6 ground truth: {len(r6_seeds)} seeds")

    # Load replay data from R1-R5 (excluding R6)
    print("\nLoading replay distributions from R1-R5...")
    replay_seeds = []
    replay_dirs = glob("data/replays/*/seed_*")
    for replay_dir in sorted(replay_dirs):
        round_prefix = os.path.basename(os.path.dirname(replay_dir))
        # Skip R6
        if round_prefix.startswith("ae78003a"):
            continue
        initial_grid, distribution = load_replay_distributions(replay_dir)
        if initial_grid is not None:
            n_runs = len(glob(os.path.join(replay_dir, "run_*.json")))
            print(f"  {round_prefix}/seed_{os.path.basename(replay_dir)[-1]}: "
                  f"{n_runs} runs")
            replay_seeds.append((initial_grid, distribution))

    if not replay_seeds:
        print("No replay data found!")
        return

    print(f"\nTotal replay-trained seeds: {len(replay_seeds)}")

    # Build models from replay data
    replay_lookup = build_feature_lookup_from_replays(replay_seeds)
    replay_baseline = build_terrain_baseline_from_replays(replay_seeds)

    # Also build solve_v2 baseline for comparison
    non_r6_seeds = [s for s in all_seeds if s["round_id"] != R6_ID]
    regime_r6, surv_r6 = classify_round_regime(r6_seeds)
    same_regime = [s for s in non_r6_seeds
                   if classify_round_regime([s])[0] == regime_r6]
    if not same_regime:
        same_regime = non_r6_seeds
    v2_lookup = build_feature_lookup(same_regime)
    v2_baseline = build_terrain_baseline(same_regime)

    # Score both on R6
    print(f"\nR6 regime: {regime_r6} (survival={surv_r6:.3f})")
    print(f"\n{'='*60}")
    print("SCORING ON R6")
    print(f"{'='*60}\n")

    replay_scores = []
    v2_scores = []

    for seed_idx, seed in enumerate(r6_seeds):
        grid = seed["initial_grid"]
        gt = seed["ground_truth"]

        # Replay-trained prediction
        replay_pred = predict_feature_lookup(grid, replay_lookup, replay_baseline)
        replay_score = weighted_kl_score(gt, replay_pred)
        replay_scores.append(replay_score)

        # solve_v2 prediction
        v2_pred = predict_feature_lookup(grid, v2_lookup, v2_baseline)
        v2_score = weighted_kl_score(gt, v2_pred)
        v2_scores.append(v2_score)

        print(f"  Seed {seed_idx}: replay={replay_score:.2f}  solve_v2={v2_score:.2f}  "
              f"diff={replay_score - v2_score:+.2f}")

    print(f"\n  Average: replay={np.mean(replay_scores):.2f}  "
          f"solve_v2={np.mean(v2_scores):.2f}  "
          f"diff={np.mean(replay_scores) - np.mean(v2_scores):+.2f}")

    # What score did we actually submit?
    print(f"\n  Our actual R6 submission: check /analysis endpoint")


if __name__ == "__main__":
    main()

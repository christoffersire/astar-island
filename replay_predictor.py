#!/usr/bin/env python3
"""
Use replay data directly: aggregate many replay final frames into
per-cell probability distributions. Test whether replay-derived
distributions from one round can predict another round.

Key insight: 500 replays of R6 gives us R6's ground truth at ~95+ accuracy.
But we can't replay the active round. So the question is:
can R6's replay-derived ground truth help predict R7?

Test: use replay ground truth from rounds 1-5 to predict round 6.
"""

import json
import os
import numpy as np
from glob import glob
from collections import defaultdict

from feature_predictor import (
    load_cache, extract_seeds, weighted_kl_score,
    build_feature_lookup, build_terrain_baseline, predict_feature_lookup,
    extract_cell_features, normalize_pred,
    NUM_CLASSES, W, H, MIN_PROB,
)
from regime_predictor import classify_round_regime

R6_ID = "ae78003a-4efe-425a-881a-d16a39bca0ad"

def map_to_class(v):
    if v in (0, 10, 11): return 0
    return {1:1, 2:2, 3:3, 4:4, 5:5}.get(v, 0)


def load_replay_final_frames(replay_dir):
    """Load final-frame terrain from all replay runs in a directory."""
    runs = sorted(glob(os.path.join(replay_dir, "run_*.json")))
    grids = []
    initial_grid = None
    for path in runs:
        with open(path) as f:
            data = json.load(f)
        if initial_grid is None:
            initial_grid = data["frames"][0]["grid"]
        grids.append(data["frames"][-1]["grid"])
    return initial_grid, grids


def build_replay_gt(initial_grid, final_grids):
    """Build per-cell distribution from many replay final frames."""
    counts = np.zeros((H, W, NUM_CLASSES), dtype=np.float64)
    for grid in final_grids:
        for y in range(H):
            for x in range(W):
                counts[y, x, map_to_class(grid[y][x])] += 1
    total = counts.sum(axis=-1, keepdims=True)
    prob = np.where(total > 0, counts / total, 1.0/6)
    prob = np.maximum(prob, MIN_PROB)
    prob /= prob.sum(axis=-1, keepdims=True)
    return prob


def main():
    cache = load_cache()
    all_seeds = extract_seeds(cache)

    # Load all available replay data
    print("Loading replay data...\n")
    replay_data = {}  # round_prefix -> {seed_idx: (initial_grid, gt_tensor, n_runs)}

    for replay_dir in sorted(glob("data/replays/*/seed_*")):
        round_prefix = os.path.basename(os.path.dirname(replay_dir))
        seed_str = os.path.basename(replay_dir)
        seed_idx = int(seed_str.split("_")[1])

        initial_grid, final_grids = load_replay_final_frames(replay_dir)
        if not final_grids:
            continue
        gt = build_replay_gt(initial_grid, final_grids)

        if round_prefix not in replay_data:
            replay_data[round_prefix] = {}
        replay_data[round_prefix][seed_idx] = {
            "initial_grid": initial_grid,
            "ground_truth": gt,
            "n_runs": len(final_grids),
        }
        print(f"  {round_prefix}/seed_{seed_idx}: {len(final_grids)} runs")

    # Approach 1: Use replay GT instead of /analysis GT for training
    # Test: predict R6 from replay-trained feature lookup (R1-R5 data)
    print(f"\n{'='*60}")
    print("TEST: Predict R6 using replay-derived training data")
    print(f"{'='*60}\n")

    r6_seeds = [s for s in all_seeds if s["round_id"] == R6_ID]
    if not r6_seeds:
        print("R6 not in cache!")
        return

    # Build training data from replay (excluding R6)
    replay_train_seeds = []
    for rp, seeds_dict in replay_data.items():
        if rp.startswith("ae78003a"):  # skip R6
            continue
        for sid, data in seeds_dict.items():
            replay_train_seeds.append(data)

    # Build feature lookup from replay training data
    replay_accum = defaultdict(lambda: np.zeros(NUM_CLASSES))
    replay_counts = defaultdict(int)
    replay_terrain_accum = defaultdict(lambda: np.zeros(NUM_CLASSES))
    replay_terrain_counts = defaultdict(int)

    for seed_data in replay_train_seeds:
        grid = seed_data["initial_grid"]
        gt = seed_data["ground_truth"]
        for y in range(H):
            for x in range(W):
                key = extract_cell_features(x, y, grid)
                replay_accum[key] += gt[y, x]
                replay_counts[key] += 1
                t = grid[y][x]
                replay_terrain_accum[t] += gt[y, x]
                replay_terrain_counts[t] += 1

    replay_lookup = {k: replay_accum[k] / replay_counts[k] for k in replay_accum}
    replay_baseline = {t: replay_terrain_accum[t] / replay_terrain_counts[t] for t in replay_terrain_accum}

    # Also build /analysis-based lookup for comparison (same seeds, same regime filtering)
    non_r6 = [s for s in all_seeds if s["round_id"] != R6_ID]
    r6_regime, _ = classify_round_regime(r6_seeds)
    same_regime = [s for s in non_r6 if classify_round_regime([s])[0] == r6_regime]
    if not same_regime:
        same_regime = non_r6

    analysis_lookup = build_feature_lookup(same_regime)
    analysis_baseline = build_terrain_baseline(same_regime)

    print(f"R6 regime: {r6_regime}")
    print(f"Replay training seeds: {len(replay_train_seeds)} (from {len([r for r in replay_data if not r.startswith('ae')])} rounds)")
    print(f"Analysis training seeds: {len(same_regime)}")

    # Score both
    print(f"\n{'Seed':>6s} {'Replay':>10s} {'Analysis':>10s} {'Diff':>10s}")
    replay_scores = []
    analysis_scores = []
    for i, seed in enumerate(r6_seeds):
        grid = seed["initial_grid"]
        gt = seed["ground_truth"]

        rp = predict_feature_lookup(grid, replay_lookup, replay_baseline)
        rs = weighted_kl_score(gt, rp)
        replay_scores.append(rs)

        ap = predict_feature_lookup(grid, analysis_lookup, analysis_baseline)
        ascore = weighted_kl_score(gt, ap)
        analysis_scores.append(ascore)

        print(f"  {i:>4d} {rs:>10.2f} {ascore:>10.2f} {rs-ascore:>+10.2f}")

    print(f"\n  {'Avg':>4s} {np.mean(replay_scores):>10.2f} {np.mean(analysis_scores):>10.2f} "
          f"{np.mean(replay_scores)-np.mean(analysis_scores):>+10.2f}")

    # Approach 2: What if we had replay data for ALL seeds (not just seed 0)?
    # Simulate by using /analysis GT for the missing seeds
    print(f"\n{'='*60}")
    print("WHAT-IF: Replay for available seeds + /analysis for rest")
    print(f"{'='*60}\n")

    # Combine replay GT (high accuracy) with /analysis GT (more seeds)
    combined_accum = defaultdict(lambda: np.zeros(NUM_CLASSES))
    combined_counts = defaultdict(int)
    combined_terrain_accum = defaultdict(lambda: np.zeros(NUM_CLASSES))
    combined_terrain_counts = defaultdict(int)

    # Add replay data (weighted by quality: 100 runs = 100 weight)
    for seed_data in replay_train_seeds:
        grid = seed_data["initial_grid"]
        gt = seed_data["ground_truth"]
        weight = seed_data["n_runs"] / 10  # each replay run counts as 1/10 of a GT seed
        for y in range(H):
            for x in range(W):
                key = extract_cell_features(x, y, grid)
                combined_accum[key] += gt[y, x] * weight
                combined_counts[key] += weight
                t = grid[y][x]
                combined_terrain_accum[t] += gt[y, x] * weight
                combined_terrain_counts[t] += weight

    # Add /analysis GT for same-regime seeds (including those without replay)
    for seed in same_regime:
        grid = seed["initial_grid"]
        gt = seed["ground_truth"]
        for y in range(H):
            for x in range(W):
                key = extract_cell_features(x, y, grid)
                combined_accum[key] += gt[y, x]
                combined_counts[key] += 1
                t = grid[y][x]
                combined_terrain_accum[t] += gt[y, x]
                combined_terrain_counts[t] += 1

    combined_lookup = {k: combined_accum[k] / combined_counts[k] for k in combined_accum}
    combined_baseline = {t: combined_terrain_accum[t] / combined_terrain_counts[t] for t in combined_terrain_accum}

    print(f"{'Seed':>6s} {'Combined':>10s} {'Analysis':>10s} {'Diff':>10s}")
    combined_scores = []
    for i, seed in enumerate(r6_seeds):
        grid = seed["initial_grid"]
        gt = seed["ground_truth"]
        cp = predict_feature_lookup(grid, combined_lookup, combined_baseline)
        cs = weighted_kl_score(gt, cp)
        combined_scores.append(cs)
        print(f"  {i:>4d} {cs:>10.2f} {analysis_scores[i]:>10.2f} {cs-analysis_scores[i]:>+10.2f}")
    print(f"\n  {'Avg':>4s} {np.mean(combined_scores):>10.2f} {np.mean(analysis_scores):>10.2f} "
          f"{np.mean(combined_scores)-np.mean(analysis_scores):>+10.2f}")


if __name__ == "__main__":
    main()

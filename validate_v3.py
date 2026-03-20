#!/usr/bin/env python3
"""
Decision experiment: does replay-trained lookup beat analysis-trained lookup?

Test A:  Replay vs analysis (same architecture, different targets)
Test A2: Replay 10 vs 30 vs 100 runs (label quality ablation)
Test B:  + regime conditioning (only if A passes)
Test C:  Oracle vs predicted regime (only if B passes)

All tests use leave-one-round-out cross-validation.
All results include per-round breakdown.
"""

import json
import os
import numpy as np
from glob import glob
from collections import defaultdict

from feature_predictor import (
    load_cache, extract_seeds, weighted_kl_score, entropy, kl_divergence,
    build_feature_lookup, build_terrain_baseline, predict_feature_lookup,
    extract_cell_features, normalize_pred,
    NUM_CLASSES, W, H, MIN_PROB,
)
from regime_predictor import (
    classify_round_regime, detect_regime_from_observations,
    select_regime_detection_viewports, simulate_query_from_gt,
)
from regime_adjust import adjust_prior_to_regime
from build_replay_db import load_db, map_to_class


def build_lookup_from_replay_seeds(replay_seeds):
    """Build feature lookup from replay-derived tensors."""
    accum = defaultdict(lambda: np.zeros(NUM_CLASSES))
    counts = defaultdict(int)
    terrain_accum = defaultdict(lambda: np.zeros(NUM_CLASSES))
    terrain_counts = defaultdict(int)

    for seed in replay_seeds:
        grid = seed["initial_grid"]
        tensor = np.array(seed["replay_tensor"])
        for y in range(H):
            for x in range(W):
                key = extract_cell_features(x, y, grid)
                accum[key] += tensor[y, x]
                counts[key] += 1
                t = grid[y][x]
                terrain_accum[t] += tensor[y, x]
                terrain_counts[t] += 1

    lookup = {k: accum[k] / counts[k] for k in accum}
    baseline = {t: terrain_accum[t] / terrain_counts[t] for t in terrain_accum}
    return lookup, baseline


def build_lookup_from_replay_subset(replay_dir, n_runs, seed_dirs):
    """Build replay tensor using only first n_runs replays per seed."""
    seeds = []
    for seed_dir in seed_dirs:
        runs = sorted(glob(os.path.join(seed_dir, "run_*.json")))[:n_runs]
        if not runs:
            continue

        counts = np.zeros((H, W, NUM_CLASSES), dtype=np.float64)
        initial_grid = None
        for path in runs:
            with open(path) as f:
                data = json.load(f)
            if initial_grid is None:
                initial_grid = data["frames"][0]["grid"]
            final = data["frames"][-1]["grid"]
            for y in range(H):
                for x in range(W):
                    counts[y, x, map_to_class(final[y][x])] += 1

        total = counts.sum(axis=-1, keepdims=True)
        tensor = np.where(total > 0, counts / total, 1.0 / NUM_CLASSES)
        tensor = np.maximum(tensor, MIN_PROB)
        tensor /= tensor.sum(axis=-1, keepdims=True)

        seeds.append({"initial_grid": initial_grid, "replay_tensor": tensor})

    return build_lookup_from_replay_seeds(seeds)


def score_lookup(lookup, baseline, test_seeds):
    """Score a feature lookup on test seeds. Returns per-seed scores and details."""
    scores = []
    details = []
    for seed in test_seeds:
        grid = seed["initial_grid"]
        gt = seed["ground_truth"]
        pred = predict_feature_lookup(grid, lookup, baseline)
        score = weighted_kl_score(gt, pred)
        scores.append(score)

        # Per-class KL
        kl = kl_divergence(gt, pred)
        ent = entropy(gt)
        per_class = {}
        grid_arr = np.array(grid)
        for cls, name in [(1, 'Settlement'), (4, 'Forest')]:
            if cls == 1:
                mask = (grid_arr == 1) | (grid_arr == 2)
            else:
                mask = grid_arr == cls
            if mask.sum() > 0:
                per_class[name] = float(kl[mask].mean())

        # High-entropy cells
        high_ent = ent > np.percentile(ent[ent > 0.01], 75) if (ent > 0.01).sum() > 0 else np.zeros_like(ent, dtype=bool)
        high_ent_kl = float(kl[high_ent].mean()) if high_ent.sum() > 0 else 0

        details.append({"score": score, "per_class": per_class, "high_ent_kl": high_ent_kl})

    return scores, details


def main():
    # Load analysis ground truth
    cache = load_cache()
    analysis_seeds = extract_seeds(cache)
    analysis_rounds = defaultdict(list)
    for s in analysis_seeds:
        analysis_rounds[s["round_id"]].append(s)

    round_ids = sorted(analysis_rounds.keys())
    print(f"Analysis data: {len(analysis_seeds)} seeds from {len(round_ids)} rounds")

    # Load replay DB
    try:
        db = load_db()
        replay_seeds = db["seeds"]
        replay_rounds = defaultdict(list)
        for s in replay_seeds:
            replay_rounds[s["round_id"]].append(s)
        print(f"Replay data: {len(replay_seeds)} seeds from {len(replay_rounds)} rounds")
    except FileNotFoundError:
        print("No replay DB found! Run build_replay_db.py first.")
        return

    # Find rounds that have BOTH replay and analysis data
    common_rounds = [r for r in round_ids if any(
        s["round_id"][:8] == r[:8] for s in replay_seeds
    )]
    print(f"Rounds with both sources: {len(common_rounds)}")
    print()

    # ══════════════════════════════════════════════════════════════════════
    # TEST A: Replay-trained vs analysis-trained lookup
    # ══════════════════════════════════════════════════════════════════════
    print("=" * 70)
    print("TEST A: Replay-trained vs Analysis-trained lookup")
    print("  Same architecture, same features, different training targets")
    print("=" * 70)

    a_replay_scores = {}
    a_analysis_scores = {}

    for held_out in round_ids:
        test_seeds = analysis_rounds[held_out]

        # Analysis-trained (regime-specific)
        regime_test, _ = classify_round_regime(test_seeds)
        analysis_train = [s for rid, rs in analysis_rounds.items()
                         if rid != held_out for s in rs
                         if classify_round_regime(rs)[0] == regime_test]
        if not analysis_train:
            analysis_train = [s for rid, rs in analysis_rounds.items()
                             if rid != held_out for s in rs]

        a_lookup, a_baseline = build_feature_lookup(analysis_train), build_terrain_baseline(analysis_train)
        a_scores, a_details = score_lookup(a_lookup, a_baseline, test_seeds)
        a_analysis_scores[held_out] = a_scores

        # Replay-trained (regime-specific)
        replay_train = [s for s in replay_seeds
                       if s["round_id"][:8] != held_out[:8]]
        if replay_train:
            # Filter same regime
            replay_same_regime = [s for s in replay_train
                                 if classify_round_regime([{
                                     "round_id": s["round_id"],
                                     "initial_grid": s["initial_grid"],
                                     "ground_truth": np.array(s["replay_tensor"]),
                                 }])[0] == regime_test]
            if not replay_same_regime:
                replay_same_regime = replay_train

            r_lookup, r_baseline = build_lookup_from_replay_seeds(replay_same_regime)
            r_scores, r_details = score_lookup(r_lookup, r_baseline, test_seeds)
            a_replay_scores[held_out] = r_scores
        else:
            a_replay_scores[held_out] = None

        regime, surv = classify_round_regime(test_seeds)
        r_avg = np.mean(a_replay_scores[held_out]) if a_replay_scores[held_out] else "N/A"
        a_avg = np.mean(a_scores)
        diff = (np.mean(a_replay_scores[held_out]) - a_avg) if a_replay_scores[held_out] else "N/A"

        print(f"\n  {held_out[:8]} ({regime}, surv={surv:.3f}):")
        print(f"    Analysis:  {a_avg:.2f}  seeds: {[f'{s:.1f}' for s in a_scores]}")
        r_str = f"{r_avg:.2f}" if isinstance(r_avg, float) else r_avg
        d_str = f"{diff:+.2f}" if isinstance(diff, float) else diff
        print(f"    Replay:    {r_str}  {'seeds: ' + str([f'{s:.1f}' for s in a_replay_scores[held_out]]) if a_replay_scores[held_out] else ''}")
        print(f"    Diff:      {d_str}")

        if a_replay_scores[held_out] and a_details and r_details:
            print(f"    Per-class KL (analysis): {a_details[0]['per_class']}")
            print(f"    Per-class KL (replay):   {r_details[0]['per_class']}")

    # Summary
    all_a = [s for scores in a_analysis_scores.values() for s in scores]
    all_r = [s for scores in a_replay_scores.values() if scores for s in scores]
    print(f"\n  SUMMARY: Analysis avg={np.mean(all_a):.2f}  Replay avg={np.mean(all_r):.2f}  "
          f"Diff={np.mean(all_r)-np.mean(all_a):+.2f}")

    # ══════════════════════════════════════════════════════════════════════
    # TEST A2: Replay label quality ablation (10 vs 30 vs 100 runs)
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n\n{'='*70}")
    print("TEST A2: Replay label quality ablation (10 / 30 / 100 runs)")
    print("=" * 70)

    # Find all seed directories
    replay_root = "data/replays"
    all_seed_dirs = {}
    for round_dir in sorted(glob(os.path.join(replay_root, "*"))):
        if not os.path.isdir(round_dir):
            continue
        rp = os.path.basename(round_dir)
        for sd in sorted(glob(os.path.join(round_dir, "seed_*"))):
            n = len(glob(os.path.join(sd, "run_*.json")))
            if n >= 10:
                all_seed_dirs.setdefault(rp, []).append((sd, n))

    for n_runs in [10, 30, 100]:
        scores_all = []
        for held_out in round_ids:
            test_seeds = analysis_rounds[held_out]
            # Use replay dirs from other rounds
            train_dirs = []
            for rp, dirs in all_seed_dirs.items():
                if rp == held_out[:8]:
                    continue
                for sd, n_avail in dirs:
                    if n_avail >= n_runs:
                        train_dirs.append(sd)

            if not train_dirs:
                continue

            lookup, baseline = build_lookup_from_replay_subset(replay_root, n_runs, train_dirs)
            scores, _ = score_lookup(lookup, baseline, test_seeds)
            scores_all.extend(scores)

        if scores_all:
            print(f"  {n_runs:3d} runs: avg={np.mean(scores_all):.2f}  "
                  f"per-round: {[f'{np.mean([scores_all[i] for i in range(j*5, min(j*5+5, len(scores_all)))]):.1f}' for j in range(len(round_ids)) if j*5 < len(scores_all)]}")


if __name__ == "__main__":
    main()

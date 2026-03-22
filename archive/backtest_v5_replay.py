#!/usr/bin/env python3
"""
Backtest v5 using replay-based model instead of GT cache.

Uses replay_feature_predictor for the base model, then applies
the same rescaling + observation blending from backtest_v5.
"""

import json
import numpy as np
from collections import defaultdict

from feature_predictor import (
    load_cache, extract_seeds, normalize_pred, weighted_kl_score,
    NUM_CLASSES, W, H, MIN_PROB,
    OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN,
)
from replay_feature_predictor import (
    build_replay_lookup, predict_from_replay_lookup, predict_with_regime,
    load_replays_for_seed, classify_regime_from_replays, map_to_class,
)
from backtest_v5 import (
    simulate_observations, estimate_rates_from_observations,
    rescale_prediction, blend_with_observations, plan_viewports,
    compute_model_averages,
)
from regime_predictor import classify_round_regime
from glob import glob
import os


def backtest_replay(n_queries_per_seed=10, n_trials=20, replay_root="data/replays"):
    # Load ground truth for scoring
    cache = load_cache()
    all_seeds = extract_seeds(cache)
    rounds_dict = defaultdict(list)
    for s in all_seeds:
        rounds_dict[s["round_id"]].append(s)

    # Discover replay rounds
    replay_rounds = sorted([
        os.path.basename(d) for d in glob(os.path.join(replay_root, "*"))
        if os.path.isdir(d)
    ])

    print(f"Replay rounds: {replay_rounds}")
    print(f"GT rounds: {list(rounds_dict.keys())}")
    print(f"Queries per seed: {n_queries_per_seed}, Trials: {n_trials}")
    print()

    # Match replay prefixes to GT round IDs
    gt_by_prefix = {}
    for rid, seeds in rounds_dict.items():
        gt_by_prefix[rid[:8]] = seeds

    all_scores = []

    for held_out_prefix in replay_rounds:
        if held_out_prefix not in gt_by_prefix:
            print(f"  Skipping {held_out_prefix} — no ground truth")
            continue

        test_seeds = gt_by_prefix[held_out_prefix]

        # Build replay model from all OTHER rounds
        print(f"  Building replay model (excluding {held_out_prefix})...")

        # Manually build lookup excluding held-out round
        from replay_feature_predictor import (
            extract_cell_features, NUM_CLASSES as RC, H as RH, W as RW,
        )

        all_counts = defaultdict(lambda: np.zeros(NUM_CLASSES))
        all_terrain_counts = defaultdict(lambda: np.zeros(NUM_CLASSES))
        all_feature_n = defaultdict(int)
        all_terrain_n = defaultdict(int)

        for round_dir in sorted(glob(os.path.join(replay_root, "*"))):
            if not os.path.isdir(round_dir):
                continue
            round_prefix = os.path.basename(round_dir)
            if round_prefix == held_out_prefix:
                continue  # skip held-out

            for seed_dir in sorted(glob(os.path.join(round_dir, "seed_*"))):
                runs = load_replays_for_seed(seed_dir)
                if not runs:
                    continue

                initial_grid = runs[0]["frames"][0]["grid"]

                for run in runs:
                    final_grid = run["frames"][-1]["grid"]
                    for y in range(H):
                        for x in range(W):
                            cls = map_to_class(final_grid[y][x])
                            feature_key = extract_cell_features(x, y, initial_grid)
                            terrain = initial_grid[y][x]

                            all_counts[feature_key][cls] += 1
                            all_feature_n[feature_key] += 1
                            all_terrain_counts[terrain][cls] += 1
                            all_terrain_n[terrain] += 1

        # Convert to lookups
        replay_lookup = {}
        for key in all_counts:
            if all_feature_n[key] > 0:
                replay_lookup[key] = all_counts[key] / all_feature_n[key]

        replay_baseline = {}
        for key in all_terrain_counts:
            if all_terrain_n[key] > 0:
                replay_baseline[key] = all_terrain_counts[key] / all_terrain_n[key]

        # Also build GT-based model for comparison
        from feature_predictor import build_feature_lookup, build_terrain_baseline, predict_feature_lookup
        gt_train = [s for s in all_seeds if s["round_id"][:8] != held_out_prefix]
        gt_lookup = build_feature_lookup(gt_train)
        gt_baseline = build_terrain_baseline(gt_train)

        # Score
        seed_scores_gt = []
        seed_scores_replay = []
        seed_scores_gt_rescale = []
        seed_scores_replay_rescale = []

        # Pre-compute predictions
        gt_preds = []
        replay_preds = []
        for seed in test_seeds:
            grid = seed["initial_grid"]
            gt_pred = predict_feature_lookup(grid, gt_lookup, gt_baseline)
            gt_preds.append(gt_pred)

            replay_pred = predict_from_replay_lookup(grid, replay_lookup, replay_baseline)
            replay_preds.append(replay_pred)

            seed_scores_gt.append(weighted_kl_score(seed["ground_truth"], gt_pred))
            seed_scores_replay.append(weighted_kl_score(seed["ground_truth"], replay_pred))

        # Trials with rescaling
        trial_gt_rescale = [[] for _ in test_seeds]
        trial_replay_rescale = [[] for _ in test_seeds]

        for trial in range(n_trials):
            rng = np.random.default_rng(trial * 1000 + 42)

            all_obs = []
            for seed in test_seeds:
                obs = simulate_observations(seed["ground_truth"], seed["initial_grid"],
                                          n_queries_per_seed, rng)
                all_obs.append(obs)

            # Pool rates
            n_surv_total = n_settl_total = n_exp_total = n_plains_total = 0
            for i, seed in enumerate(test_seeds):
                rates = estimate_rates_from_observations(all_obs[i], seed["initial_grid"])
                n_surv_total += rates["survival_rate"] * rates["n_settlements_observed"]
                n_settl_total += rates["n_settlements_observed"]
                n_exp_total += rates["expansion_rate"] * rates["n_plains_observed"]
                n_plains_total += rates["n_plains_observed"]

            pooled = {
                "survival_rate": n_surv_total / max(n_settl_total, 1),
                "expansion_rate": n_exp_total / max(n_plains_total, 1),
            }

            for i, seed in enumerate(test_seeds):
                grid = seed["initial_grid"]
                gt = seed["ground_truth"]

                gt_rescaled = rescale_prediction(gt_preds[i], grid, pooled)
                gt_rescaled = blend_with_observations(gt_rescaled, all_obs[i], grid)
                trial_gt_rescale[i].append(weighted_kl_score(gt, gt_rescaled))

                replay_rescaled = rescale_prediction(replay_preds[i], grid, pooled)
                replay_rescaled = blend_with_observations(replay_rescaled, all_obs[i], grid)
                trial_replay_rescale[i].append(weighted_kl_score(gt, replay_rescaled))

        for i in range(len(test_seeds)):
            seed_scores_gt_rescale.append(np.mean(trial_gt_rescale[i]))
            seed_scores_replay_rescale.append(np.mean(trial_replay_rescale[i]))

        regime, surv = classify_round_regime(test_seeds)
        print(f"  {held_out_prefix} ({regime}, surv={surv:.3f}):")
        print(f"    GT model:           {np.mean(seed_scores_gt):.2f}")
        print(f"    Replay model:       {np.mean(seed_scores_replay):.2f}")
        print(f"    GT + rescale+obs:   {np.mean(seed_scores_gt_rescale):.2f}")
        print(f"    Replay + resc+obs:  {np.mean(seed_scores_replay_rescale):.2f}")
        for i in range(len(test_seeds)):
            print(f"      seed {i}: gt={seed_scores_gt[i]:.2f} "
                  f"replay={seed_scores_replay[i]:.2f} "
                  f"gt_resc={seed_scores_gt_rescale[i]:.2f} "
                  f"replay_resc={seed_scores_replay_rescale[i]:.2f}")
        print()

        all_scores.append({
            "round": held_out_prefix,
            "gt": np.mean(seed_scores_gt),
            "replay": np.mean(seed_scores_replay),
            "gt_rescale": np.mean(seed_scores_gt_rescale),
            "replay_rescale": np.mean(seed_scores_replay_rescale),
        })

    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for key in ["gt", "replay", "gt_rescale", "replay_rescale"]:
        avg = np.mean([r[key] for r in all_scores])
        label = {
            "gt": "GT model only",
            "replay": "Replay model only",
            "gt_rescale": "GT + rescale+obs",
            "replay_rescale": "Replay + rescale+obs",
        }[key]
        print(f"  {label:25s}: {avg:.2f}")


if __name__ == "__main__":
    import sys
    n_q = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    n_t = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    print("=" * 60)
    print("BACKTEST v5: GT vs Replay base model comparison")
    print("=" * 60)
    print()
    backtest_replay(n_queries_per_seed=n_q, n_trials=n_t)

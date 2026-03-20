#!/usr/bin/env python3
"""Dry-run test of solve_v2 logic against cached ground truth.
Simulates the full pipeline without making any API calls."""

import numpy as np
from collections import defaultdict
from feature_predictor import (
    load_cache, extract_seeds, weighted_kl_score,
    build_feature_lookup, build_terrain_baseline, predict_feature_lookup,
    normalize_pred, NUM_CLASSES, W, H, MIN_PROB,
)
from regime_predictor import (
    classify_round_regime, detect_regime_from_observations,
    select_regime_detection_viewports, simulate_query_from_gt,
)
from solve_v2 import compute_tiles, map_to_class, blend_observations, OBS_BLEND_WEIGHT


def test_full_pipeline():
    cache = load_cache()
    seeds = extract_seeds(cache)
    rounds = defaultdict(list)
    for s in seeds:
        rounds[s["round_id"]].append(s)

    round_ids = list(rounds.keys())

    print("=" * 70)
    print("DRY RUN: solve_v2 pipeline against cached ground truth")
    print("=" * 70)

    for held_out in round_ids:
        test_seeds = rounds[held_out]
        train_seeds = [s for rid, rs in rounds.items() if rid != held_out for s in rs]

        test_regime, test_surv = classify_round_regime(test_seeds)

        # Build regime models from training data
        train_rounds = defaultdict(list)
        for s in train_seeds:
            train_rounds[s["round_id"]].append(s)

        collapse_train = []
        survival_train = []
        for rid, rs in train_rounds.items():
            regime, _ = classify_round_regime(rs)
            if regime == "collapse":
                collapse_train.extend(rs)
            else:
                survival_train.extend(rs)

        models = {}
        if survival_train:
            models["survival"] = {
                "lookup": build_feature_lookup(survival_train),
                "baseline": build_terrain_baseline(survival_train),
            }
        if collapse_train:
            models["collapse"] = {
                "lookup": build_feature_lookup(collapse_train),
                "baseline": build_terrain_baseline(collapse_train),
            }

        print(f"\n  Held out: {held_out[:8]} ({test_regime}, survival={test_surv:.3f})")
        print(f"  Training: collapse={len(collapse_train)}, survival={len(survival_train)} seeds")

        seed_scores_prior = []
        seed_scores_blended = []

        for seed in test_seeds:
            grid = seed["initial_grid"]
            gt = seed["ground_truth"]
            rng = np.random.default_rng(42)

            # Step 1: Regime detection (3 simulated queries)
            viewports = select_regime_detection_viewports(grid, n_viewports=3)
            detection_obs = []
            for vx, vy, vw, vh in viewports:
                obs_grid = simulate_query_from_gt(gt, grid, vx, vy, vw, vh, rng)
                detection_obs.append({
                    "vx": vx, "vy": vy, "vw": vw, "vh": vh, "grid": obs_grid,
                })

            regime, confidence, stats = detect_regime_from_observations(detection_obs, grid)

            # Step 2: Select model
            if regime in models and confidence >= 0.5:
                model = models[regime]
            elif "survival" in models:
                model = models["survival"]
            else:
                model = {"lookup": build_feature_lookup(train_seeds),
                         "baseline": build_terrain_baseline(train_seeds)}

            # Step 3: Generate prior
            prior = predict_feature_lookup(grid, model["lookup"], model["baseline"])
            prior_score = weighted_kl_score(gt, prior)
            seed_scores_prior.append(prior_score)

            # Step 4: Simulate full-map observation (9 tiles)
            tiles = compute_tiles()
            obs_counts = np.zeros((H, W, NUM_CLASSES), dtype=np.float64)
            for vx, vy, vw, vh in tiles:
                obs_grid = simulate_query_from_gt(gt, grid, vx, vy, vw, vh, rng)
                for dy, row in enumerate(obs_grid):
                    for dx, cell in enumerate(row):
                        y, x = vy + dy, vx + dx
                        if y < H and x < W:
                            cls = map_to_class(cell)
                            obs_counts[y, x, cls] += 1

            # Step 5: Blend (selective)
            blended = blend_observations(prior, obs_counts, grid)
            blended_score = weighted_kl_score(gt, blended)
            seed_scores_blended.append(blended_score)

        avg_prior = np.mean(seed_scores_prior)
        avg_blended = np.mean(seed_scores_blended)
        improvement = avg_blended - avg_prior

        print(f"  Detected regime: {regime} (conf={confidence:.2f})")
        print(f"  Prior only:    {avg_prior:.2f}  seeds: {[f'{s:.1f}' for s in seed_scores_prior]}")
        print(f"  + Blending:    {avg_blended:.2f}  seeds: {[f'{s:.1f}' for s in seed_scores_blended]}")
        print(f"  Improvement:   {improvement:+.2f}")

    # Test different blend weights
    print(f"\n{'='*70}")
    print("BLEND WEIGHT SWEEP (on all rounds)")
    print(f"{'='*70}\n")

    for weight in [0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
        all_scores = []
        for held_out in round_ids:
            test_seeds = rounds[held_out]
            train_seeds_list = [s for rid, rs in rounds.items() if rid != held_out for s in rs]

            # Quick regime-specific model
            test_regime, _ = classify_round_regime(test_seeds)
            same_regime_train = [s for s in train_seeds_list
                                if classify_round_regime([s])[0] == test_regime]
            if not same_regime_train:
                same_regime_train = train_seeds_list

            lookup = build_feature_lookup(same_regime_train)
            baseline = build_terrain_baseline(same_regime_train)

            for seed in test_seeds:
                grid = seed["initial_grid"]
                gt = seed["ground_truth"]
                rng = np.random.default_rng(42)

                prior = predict_feature_lookup(grid, lookup, baseline)

                if weight == 0.0:
                    all_scores.append(weighted_kl_score(gt, prior))
                else:
                    obs_counts = np.zeros((H, W, NUM_CLASSES), dtype=np.float64)
                    for vx, vy, vw, vh in compute_tiles():
                        obs_grid = simulate_query_from_gt(gt, grid, vx, vy, vw, vh, rng)
                        for dy, row in enumerate(obs_grid):
                            for dx, cell in enumerate(row):
                                y, x = vy + dy, vx + dx
                                if y < H and x < W:
                                    obs_counts[y, x, map_to_class(cell)] += 1
                    blended = blend_observations(prior, obs_counts, seed["initial_grid"], blend_weight=weight)
                    all_scores.append(weighted_kl_score(gt, blended))

        print(f"  weight={weight:.2f}: avg={np.mean(all_scores):.2f}  "
              f"per-round: {[f'{np.mean([all_scores[i] for i in range(j*5, j*5+5)]):.1f}' for j in range(len(round_ids))]}")


if __name__ == "__main__":
    test_full_pipeline()

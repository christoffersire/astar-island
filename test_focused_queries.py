#!/usr/bin/env python3
"""Test focused multi-query strategy: query same viewports multiple times."""

import numpy as np
from collections import defaultdict
from feature_predictor import (
    load_cache, extract_seeds, weighted_kl_score,
    build_feature_lookup, build_terrain_baseline, predict_feature_lookup,
    normalize_pred, NUM_CLASSES, W, H, MIN_PROB,
)
from regime_predictor import (
    classify_round_regime, select_regime_detection_viewports,
    simulate_query_from_gt,
)

OCEAN, MOUNTAIN = 10, 5

def map_to_class(cell_value):
    if cell_value in (0, 10, 11):
        return 0
    return {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}.get(cell_value, 0)


def find_settlement_viewports(grid, n=2):
    grid_arr = np.array(grid)
    selected = []
    used = np.zeros((H, W), dtype=bool)
    for _ in range(n):
        best_score, best = -1, (0, 0, 15, 15)
        for vy in range(0, H - 14, 2):
            for vx in range(0, W - 14, 2):
                vw = min(15, W - vx)
                vh = min(15, H - vy)
                window = grid_arr[vy:vy+vh, vx:vx+vw]
                fresh = ~used[vy:vy+vh, vx:vx+vw]
                score = float(np.sum(((window == 1) | (window == 2)) & fresh) * 3
                             + np.sum((window == 11) & fresh))
                if score > best_score:
                    best_score = score
                    best = (vx, vy, vw, vh)
        vx, vy, vw, vh = best
        selected.append(best)
        used[vy:vy+vh, vx:vx+vw] = True
    return selected


def focused_multi_query(prior, initial_grid, ground_truth, rng,
                        n_viewports=2, repeats_per_viewport=5):
    viewports = find_settlement_viewports(initial_grid, n=n_viewports)

    obs_counts = np.zeros((H, W, NUM_CLASSES), dtype=np.float64)
    total_queries = 0

    for vx, vy, vw, vh in viewports:
        for _ in range(repeats_per_viewport):
            obs_grid = simulate_query_from_gt(ground_truth, initial_grid, vx, vy, vw, vh, rng)
            for dy, row in enumerate(obs_grid):
                for dx, cell in enumerate(row):
                    y, x = vy + dy, vx + dx
                    if y < H and x < W:
                        obs_counts[y, x, map_to_class(cell)] += 1
            total_queries += 1

    result = prior.copy()
    grid_arr = np.array(initial_grid)

    n_replaced = 0
    for y in range(H):
        for x in range(W):
            n_obs = obs_counts[y, x].sum()
            if n_obs < 3:
                continue
            if grid_arr[y, x] in (OCEAN, MOUNTAIN):
                continue

            empirical = obs_counts[y, x] / n_obs
            trust = n_obs / (n_obs + 4)
            result[y, x] = (1 - trust) * prior[y, x] + trust * empirical
            n_replaced += 1

    result = np.maximum(result, MIN_PROB)
    result /= result.sum(axis=-1, keepdims=True)
    return result, total_queries, n_replaced


def main():
    cache = load_cache()
    seeds = extract_seeds(cache)
    rounds = defaultdict(list)
    for s in seeds:
        rounds[s["round_id"]].append(s)

    configs = [
        ("Prior only", 0, 0),
        ("2 vp × 5 reps  (10q)", 2, 5),
        ("2 vp × 10 reps (20q)", 2, 10),
        ("3 vp × 5 reps  (15q)", 3, 5),
        ("3 vp × 7 reps  (21q)", 3, 7),
        ("2 vp × 20 reps (40q)", 2, 20),
    ]

    print("=" * 70)
    print("FOCUSED MULTI-QUERY: Build real distributions for key cells")
    print("=" * 70)

    for held_out in sorted(rounds.keys()):
        test_seeds = rounds[held_out]
        _, test_surv = classify_round_regime(test_seeds)

        same = [s for rid, rs in rounds.items() if rid != held_out
                for s in rs if classify_round_regime(rs)[0] == classify_round_regime(test_seeds)[0]]
        if not same:
            same = [s for rid, rs in rounds.items() if rid != held_out for s in rs]

        lookup = build_feature_lookup(same)
        baseline = build_terrain_baseline(same)

        print(f"\n  {held_out[:8]} (surv={test_surv:.3f}):")

        for name, n_vp, repeats in configs:
            all_scores = []
            for run in range(10):
                rng = np.random.default_rng(run * 100 + 42)
                run_scores = []
                for seed in test_seeds:
                    grid = seed["initial_grid"]
                    gt = seed["ground_truth"]
                    prior = predict_feature_lookup(grid, lookup, baseline)

                    if n_vp == 0:
                        run_scores.append(weighted_kl_score(gt, prior))
                    else:
                        pred, nq, nr = focused_multi_query(prior, grid, gt, rng,
                                                            n_viewports=n_vp,
                                                            repeats_per_viewport=repeats)
                        run_scores.append(weighted_kl_score(gt, pred))
                all_scores.append(np.mean(run_scores))

            avg = np.mean(all_scores)
            std = np.std(all_scores)
            print(f"    {name:30s}: {avg:.2f} ± {std:.2f}")


if __name__ == "__main__":
    main()

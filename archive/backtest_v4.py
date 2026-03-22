#!/usr/bin/env python3
"""
Backtest solve_v4 logic against completed rounds.

Simulates the observe-first strategy by sampling from ground truth
to create fake observations, then scores the combined predictions.
"""

import json
import numpy as np
from collections import defaultdict

from feature_predictor import (
    load_cache, extract_seeds, build_feature_lookup, build_terrain_baseline,
    predict_feature_lookup, normalize_pred, weighted_kl_score,
    NUM_CLASSES, W, H, MIN_PROB,
    OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN,
)
from regime_predictor import classify_round_regime

# Map internal terrain codes to class indices
CLASS_TO_TERRAIN = {0: PLAINS, 1: SETTLEMENT, 2: PORT, 3: RUIN, 4: FOREST, 5: MOUNTAIN}


def map_to_class(v):
    if v in (EMPTY, OCEAN, PLAINS):
        return 0
    return {SETTLEMENT: 1, PORT: 2, RUIN: 3, FOREST: 4, MOUNTAIN: 5}.get(v, 0)


def simulate_observations(ground_truth, initial_grid, n_queries, rng):
    """Simulate API observations by sampling from ground truth.

    Returns list of observation dicts matching solve_v4 format.
    """
    grid = np.array(initial_grid)
    observations = []

    # Plan viewports (same logic as solve_v4)
    candidates = []
    for vy in range(0, H, 3):
        for vx in range(0, W, 3):
            vw = min(15, W - vx)
            vh = min(15, H - vy)
            if vw < 5 or vh < 5:
                continue
            window = grid[vy:vy + vh, vx:vx + vw]
            n_settl = np.sum((window == SETTLEMENT) | (window == PORT))
            n_dynamic = n_settl * 10 + np.sum((window == PLAINS) | (window == EMPTY))
            candidates.append((n_dynamic, vx, vy, vw, vh))

    candidates.sort(reverse=True)

    selected = []
    covered = set()
    for score, vx, vy, vw, vh in candidates:
        if len(selected) >= n_queries:
            break
        new_cells = sum(1 for dy in range(vh) for dx in range(vw)
                        if (vx + dx, vy + dy) not in covered)
        if new_cells < vw * vh * 0.25:
            continue
        for dy in range(vh):
            for dx in range(vw):
                covered.add((vx + dx, vy + dy))
        selected.append((vx, vy, vw, vh))

    # Sample observations
    for vx, vy, vw, vh in selected:
        obs_grid = []
        for dy in range(vh):
            row = []
            y = vy + dy
            for dx in range(vw):
                x = vx + dx
                if y >= H or x >= W:
                    row.append(0)
                    continue
                init = grid[y, x]
                if init == OCEAN:
                    row.append(OCEAN)
                elif init == MOUNTAIN:
                    row.append(MOUNTAIN)
                else:
                    cls = rng.choice(6, p=ground_truth[y, x])
                    row.append(CLASS_TO_TERRAIN[cls])
            obs_grid.append(row)
        observations.append({
            "vx": vx, "vy": vy, "vw": vw, "vh": vh,
            "grid": obs_grid,
        })

    return observations


def detect_regime(observations, initial_grid):
    """Same regime detection as solve_v4."""
    grid = np.array(initial_grid)
    n_initial = 0
    n_survived = 0

    for obs in observations:
        vx, vy = obs["vx"], obs["vy"]
        for dy, row in enumerate(obs["grid"]):
            for dx, cell in enumerate(row):
                y, x = vy + dy, vx + dx
                if y >= H or x >= W:
                    continue
                if grid[y, x] in (SETTLEMENT, PORT):
                    n_initial += 1
                    if cell in (SETTLEMENT, PORT):
                        n_survived += 1

    if n_initial == 0:
        return "unknown", 0.5, 0.3

    survival_rate = n_survived / n_initial
    confidence = min(1.0, n_initial / 5)

    if survival_rate < 0.10:
        regime = "collapse"
    elif survival_rate > 0.35:
        regime = "high_expansion"
    else:
        regime = "survival"

    return regime, confidence, survival_rate


def build_prediction(initial_grid, model_pred, observations):
    """Same as solve_v4 — blend model prior with observations."""
    grid = np.array(initial_grid)
    obs_counts = np.zeros((H, W), dtype=np.float64)
    obs_dist = np.zeros((H, W, NUM_CLASSES), dtype=np.float64)

    for obs in observations:
        vx, vy = obs["vx"], obs["vy"]
        for dy, row in enumerate(obs["grid"]):
            for dx, cell in enumerate(row):
                y, x = vy + dy, vx + dx
                if y >= H or x >= W:
                    continue
                cls = map_to_class(cell)
                obs_counts[y, x] += 1
                obs_dist[y, x, cls] += 1

    pred = model_pred.copy()

    for y in range(H):
        for x in range(W):
            if obs_counts[y, x] == 0:
                continue

            terrain = grid[y, x]
            if terrain in (OCEAN, MOUNTAIN):
                continue

            obs_prob = obs_dist[y, x] / obs_counts[y, x]
            obs_prob = np.maximum(obs_prob, MIN_PROB / 2)
            obs_prob /= obs_prob.sum()

            n_obs = obs_counts[y, x]

            # n_obs=1 is very noisy — keep weight low
            # Weight grows with sqrt(n_obs) to reflect diminishing noise
            if terrain in (SETTLEMENT, PORT):
                obs_weight = min(0.8, 0.15 * np.sqrt(n_obs))
            elif terrain in (PLAINS, EMPTY):
                obs_weight = min(0.7, 0.12 * np.sqrt(n_obs))
            elif terrain == FOREST:
                obs_weight = min(0.5, 0.08 * np.sqrt(n_obs))
            elif terrain == RUIN:
                obs_weight = min(0.7, 0.12 * np.sqrt(n_obs))
            else:
                obs_weight = min(0.5, 0.10 * np.sqrt(n_obs))

            pred[y, x] = (1 - obs_weight) * model_pred[y, x] + obs_weight * obs_prob

    return normalize_pred(pred)


def backtest(n_queries_per_seed=10, n_trials=20):
    """Run leave-one-round-out backtest of v4 strategy."""
    cache = load_cache()
    all_seeds = extract_seeds(cache)

    round_ids = list(set(s["round_id"] for s in all_seeds))
    rounds_dict = defaultdict(list)
    for s in all_seeds:
        rounds_dict[s["round_id"]].append(s)

    print(f"Rounds: {len(round_ids)}, Seeds: {len(all_seeds)}")
    print(f"Queries per seed: {n_queries_per_seed}")
    print(f"Trials per seed: {n_trials} (averaging over stochastic observations)")
    print()

    all_round_scores = []

    for held_out in round_ids:
        train_seeds = [s for s in all_seeds if s["round_id"] != held_out]
        test_seeds = rounds_dict[held_out]

        # Build models
        train_rounds = defaultdict(list)
        for s in train_seeds:
            train_rounds[s["round_id"]].append(s)

        models = {}
        for regime_type in ["survival", "collapse", "high_expansion"]:
            regime_seeds = [s for rid, rs in train_rounds.items() for s in rs
                            if classify_round_regime(rs)[0] == regime_type]
            if regime_seeds:
                models[regime_type] = {
                    "lookup": build_feature_lookup(regime_seeds),
                    "baseline": build_terrain_baseline(regime_seeds),
                }

        fallback = {
            "lookup": build_feature_lookup(train_seeds),
            "baseline": build_terrain_baseline(train_seeds),
        }

        # Test each seed
        seed_scores_v4 = []
        seed_scores_model_only = []
        seed_scores_obs_only = []

        for seed in test_seeds:
            grid = seed["initial_grid"]
            gt = seed["ground_truth"]

            trial_scores_v4 = []
            trial_scores_obs = []

            for trial in range(n_trials):
                rng = np.random.default_rng(trial * 1000 + 42)

                # Simulate observations
                observations = simulate_observations(gt, grid, n_queries_per_seed, rng)

                # Detect regime
                regime, confidence, survival = detect_regime(observations, grid)

                # Select model
                if regime in models and confidence >= 0.5:
                    model = models[regime]
                else:
                    model = fallback

                # Model-only prediction
                model_pred = predict_feature_lookup(grid, model["lookup"], model["baseline"])

                # v4: model + observations
                v4_pred = build_prediction(grid, model_pred, observations)
                trial_scores_v4.append(weighted_kl_score(gt, v4_pred))

                # Observation-only baseline (just the raw samples, no model)
                obs_pred = build_prediction(
                    grid,
                    np.full((H, W, NUM_CLASSES), 1.0 / NUM_CLASSES),
                    observations,
                )
                trial_scores_obs.append(weighted_kl_score(gt, obs_pred))

            # Model-only score (deterministic, no observations)
            # Use the most common regime across trials
            model_pred = predict_feature_lookup(grid, fallback["lookup"], fallback["baseline"])
            model_score = weighted_kl_score(gt, model_pred)

            avg_v4 = np.mean(trial_scores_v4)
            avg_obs = np.mean(trial_scores_obs)

            seed_scores_v4.append(avg_v4)
            seed_scores_model_only.append(model_score)
            seed_scores_obs_only.append(avg_obs)

        round_avg_v4 = np.mean(seed_scores_v4)
        round_avg_model = np.mean(seed_scores_model_only)
        round_avg_obs = np.mean(seed_scores_obs_only)

        # Classify the round
        regime, surv = classify_round_regime(test_seeds)

        print(f"  {held_out[:8]} ({regime}, surv={surv:.3f}):")
        print(f"    Model only:    {round_avg_model:.2f}")
        print(f"    Obs only:      {round_avg_obs:.2f}")
        print(f"    v4 (combined): {round_avg_v4:.2f}  "
              f"(+{round_avg_v4 - round_avg_model:.2f} vs model)")

        for i, seed in enumerate(test_seeds):
            print(f"      seed {i}: model={seed_scores_model_only[i]:.2f} "
                  f"v4={seed_scores_v4[i]:.2f} obs={seed_scores_obs_only[i]:.2f}")

        all_round_scores.append({
            "round": held_out[:8],
            "regime": regime,
            "model": round_avg_model,
            "v4": round_avg_v4,
            "obs": round_avg_obs,
        })
        print()

    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    avg_model = np.mean([r["model"] for r in all_round_scores])
    avg_v4 = np.mean([r["v4"] for r in all_round_scores])
    avg_obs = np.mean([r["obs"] for r in all_round_scores])
    print(f"  Model only:    {avg_model:.2f}")
    print(f"  Obs only:      {avg_obs:.2f}")
    print(f"  v4 (combined): {avg_v4:.2f}  (+{avg_v4 - avg_model:.2f} vs model)")


if __name__ == "__main__":
    import sys
    n_queries = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    n_trials = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    print("=" * 60)
    print("BACKTEST v4: Observe-First Strategy")
    print("=" * 60)
    print()
    backtest(n_queries_per_seed=n_queries, n_trials=n_trials)

#!/usr/bin/env python3
"""
Backtest v5: Observe-first + regime-adjusted predictions.

Key insight: the model predicts the right "shape" (which cells are more/less
likely to change) but the wrong "scale" (overall survival/expansion rates).

Strategy:
1. Use observations to estimate survival_rate and expansion_rate
2. Use model to get base predictions (feature lookup)
3. Rescale: adjust settlement/port and expansion probabilities to match
   observed rates, keeping the relative ordering from the model
"""

import json
import numpy as np
from collections import defaultdict

from feature_predictor import (
    load_cache, extract_seeds, build_feature_lookup, build_terrain_baseline,
    predict_feature_lookup, normalize_pred, weighted_kl_score,
    NUM_CLASSES, W, H, MIN_PROB,
    OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN,
    _neighbors,
)
from feature_predictor_v2 import (
    build_feature_lookup_v2, predict_feature_lookup_v2,
)
from regime_predictor import classify_round_regime

USE_V2_FEATURES = True

CLASS_TO_TERRAIN = {0: PLAINS, 1: SETTLEMENT, 2: PORT, 3: RUIN, 4: FOREST, 5: MOUNTAIN}


def map_to_class(v):
    if v in (EMPTY, OCEAN, PLAINS):
        return 0
    return {SETTLEMENT: 1, PORT: 2, RUIN: 3, FOREST: 4, MOUNTAIN: 5}.get(v, 0)


def plan_viewports(initial_grid, n_viewports):
    grid = np.array(initial_grid)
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
        if len(selected) >= n_viewports:
            break
        new_cells = sum(1 for dy in range(vh) for dx in range(vw)
                        if (vx + dx, vy + dy) not in covered)
        if new_cells < vw * vh * 0.25:
            continue
        for dy in range(vh):
            for dx in range(vw):
                covered.add((vx + dx, vy + dy))
        selected.append((vx, vy, vw, vh))
    return selected


def simulate_observations(ground_truth, initial_grid, n_queries, rng):
    grid = np.array(initial_grid)
    viewports = plan_viewports(initial_grid, n_queries)
    observations = []
    for vx, vy, vw, vh in viewports:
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
        observations.append({"vx": vx, "vy": vy, "vw": vw, "vh": vh, "grid": obs_grid})
    return observations


def estimate_rates_from_observations(observations, initial_grid):
    """Estimate survival, expansion, and forest colonization rates from observations."""
    grid = np.array(initial_grid)
    n_initial_settl = 0
    n_survived = 0
    n_observed_plains = 0
    n_plains_to_settl = 0
    n_observed_forest = 0
    n_forest_to_settl = 0

    for obs in observations:
        vx, vy = obs["vx"], obs["vy"]
        for dy, row in enumerate(obs["grid"]):
            for dx, cell in enumerate(row):
                y, x = vy + dy, vx + dx
                if y >= H or x >= W:
                    continue
                init = grid[y, x]
                obs_cls = map_to_class(cell)

                if init in (SETTLEMENT, PORT):
                    n_initial_settl += 1
                    if obs_cls in (1, 2):
                        n_survived += 1

                if init in (PLAINS, EMPTY):
                    n_observed_plains += 1
                    if obs_cls in (1, 2):
                        n_plains_to_settl += 1

                if init == FOREST:
                    n_observed_forest += 1
                    if obs_cls in (1, 2):
                        n_forest_to_settl += 1

    survival_rate = n_survived / max(n_initial_settl, 1)
    expansion_rate = n_plains_to_settl / max(n_observed_plains, 1)
    forest_colonization = n_forest_to_settl / max(n_observed_forest, 1)

    return {
        "survival_rate": survival_rate,
        "expansion_rate": expansion_rate,
        "forest_colonization": forest_colonization,
        "n_settlements_observed": n_initial_settl,
        "n_plains_observed": n_observed_plains,
        "n_forest_observed": n_observed_forest,
    }


def compute_model_averages(model_pred, initial_grid):
    """Compute the model's predicted average survival and expansion rates."""
    grid = np.array(initial_grid)
    surv_probs = []
    exp_probs = []
    forest_to_settl = []

    for y in range(H):
        for x in range(W):
            terrain = grid[y, x]
            if terrain in (SETTLEMENT, PORT):
                surv_probs.append(model_pred[y, x, 1] + model_pred[y, x, 2])
            elif terrain in (PLAINS, EMPTY):
                exp_probs.append(model_pred[y, x, 1] + model_pred[y, x, 2])
            elif terrain == FOREST:
                forest_to_settl.append(model_pred[y, x, 1] + model_pred[y, x, 2])

    return {
        "survival": np.mean(surv_probs) if surv_probs else 0.3,
        "expansion": np.mean(exp_probs) if exp_probs else 0.1,
        "forest_to_settl": np.mean(forest_to_settl) if forest_to_settl else 0.05,
    }


def rescale_prediction(model_pred, initial_grid, observed_rates):
    """Rescale model predictions to match observed survival/expansion rates.

    Computes scale factors from the model's own predicted averages (not hardcoded).
    Also rescales forest→settlement probability.
    """
    grid = np.array(initial_grid)
    pred = model_pred.copy()

    obs_surv = observed_rates["survival_rate"]
    obs_exp = observed_rates["expansion_rate"]

    # Compute what the model currently predicts on average
    model_avgs = compute_model_averages(model_pred, grid)
    model_surv = model_avgs["survival"]
    model_exp = model_avgs["expansion"]
    model_f2s = model_avgs["forest_to_settl"]

    # Compute scale factors
    surv_scale = (obs_surv / model_surv) if model_surv > MIN_PROB else 1.0
    surv_scale = np.clip(surv_scale, 0.02, 5.0)

    exp_scale = (obs_exp / model_exp) if model_exp > MIN_PROB else 1.0
    exp_scale = np.clip(exp_scale, 0.02, 5.0)

    f2s_scale = exp_scale

    def rescale_cell(pred_cell, target_settl_prob, terrain_type):
        """Rescale a cell's settlement/port probability to target, redistribute rest."""
        p = pred_cell.copy()
        p_settl = p[1] + p[2]
        new_settl = np.clip(target_settl_prob, MIN_PROB, 1 - 4 * MIN_PROB)

        # Keep settlement/port ratio
        if p_settl > MIN_PROB:
            port_frac = p[2] / p_settl
        else:
            port_frac = 0.5 if terrain_type == PORT else 0.0

        p[1] = new_settl * (1 - port_frac)
        p[2] = new_settl * port_frac

        # Redistribute remaining probability
        remaining = 1 - new_settl
        if terrain_type in (SETTLEMENT, PORT):
            # Death: keep existing ratios or use defaults
            death = np.array([p[0], p[3], p[4]])
            death_sum = death.sum()
            if death_sum > MIN_PROB:
                death = death / death_sum * remaining
            else:
                death = np.array([remaining * 0.65, remaining * 0.04, remaining * 0.31])
            p[0], p[3], p[4] = death
            p[5] = 0
        else:
            other = np.array([p[0], p[3], p[4], p[5]])
            other_sum = other.sum()
            if other_sum > MIN_PROB:
                other = other / other_sum * remaining
            p[0], p[3], p[4], p[5] = other

        return p

    for y in range(H):
        for x in range(W):
            terrain = grid[y, x]
            p_settl = pred[y, x, 1] + pred[y, x, 2]

            if terrain in (SETTLEMENT, PORT):
                pred[y, x] = rescale_cell(pred[y, x], p_settl * surv_scale, terrain)

            elif terrain in (PLAINS, EMPTY):
                pred[y, x] = rescale_cell(pred[y, x], p_settl * exp_scale, terrain)

            elif terrain == FOREST:
                pred[y, x] = rescale_cell(pred[y, x], p_settl * f2s_scale, terrain)

    return normalize_pred(pred)


def blend_with_observations(pred, observations, initial_grid):
    """Observation blending — weight by model uncertainty (entropy)."""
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

    # Compute model entropy to decide where observations matter most
    from feature_predictor import entropy
    pred_entropy = entropy(pred)
    max_entropy = np.log(NUM_CLASSES)  # ~1.79

    result = pred.copy()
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

            # Scale weight by model uncertainty: high entropy = trust observations more
            uncertainty = pred_entropy[y, x] / max_entropy  # 0 to 1

            base_weight = 0.10 * np.sqrt(n_obs)
            obs_weight = min(0.6, base_weight * (0.3 + 1.4 * uncertainty))

            result[y, x] = (1 - obs_weight) * pred[y, x] + obs_weight * obs_prob

    return normalize_pred(result)


def backtest(n_queries_per_seed=10, n_trials=20):
    cache = load_cache()
    all_seeds = extract_seeds(cache)

    round_ids = list(set(s["round_id"] for s in all_seeds))
    rounds_dict = defaultdict(list)
    for s in all_seeds:
        rounds_dict[s["round_id"]].append(s)

    print(f"Rounds: {len(round_ids)}, Seeds: {len(all_seeds)}")
    print(f"Queries per seed: {n_queries_per_seed}, Trials: {n_trials}")
    print()

    all_round_scores = []

    for held_out in round_ids:
        train_seeds = [s for s in all_seeds if s["round_id"] != held_out]
        test_seeds = rounds_dict[held_out]

        if USE_V2_FEATURES:
            fallback = {
                "lookup": build_feature_lookup_v2(train_seeds),
                "baseline": build_terrain_baseline(train_seeds),
            }
        else:
            fallback = {
                "lookup": build_feature_lookup(train_seeds),
                "baseline": build_terrain_baseline(train_seeds),
            }

        seed_scores_v5 = []
        seed_scores_v5b = []
        seed_scores_model = []

        # Pre-compute model predictions
        model_preds = []
        for seed in test_seeds:
            grid = seed["initial_grid"]
            if USE_V2_FEATURES:
                model_pred = predict_feature_lookup_v2(grid, fallback["lookup"], fallback["baseline"])
            else:
                model_pred = predict_feature_lookup(grid, fallback["lookup"], fallback["baseline"])
            model_preds.append(model_pred)
            seed_scores_model.append(weighted_kl_score(seed["ground_truth"], model_pred))

        # Run trials — pool observations across ALL seeds for rate estimation
        trial_v5_all = [[] for _ in test_seeds]
        trial_v5b_all = [[] for _ in test_seeds]

        for trial in range(n_trials):
            rng = np.random.default_rng(trial * 1000 + 42)

            # Collect observations for all seeds
            all_observations = []
            for seed in test_seeds:
                obs = simulate_observations(seed["ground_truth"], seed["initial_grid"],
                                           n_queries_per_seed, rng)
                all_observations.append(obs)

            # Pool all observations to estimate rates (same hidden params for all seeds)
            pooled_rates = {"survival_rate": 0, "expansion_rate": 0,
                           "n_settlements_observed": 0, "n_plains_observed": 0}
            n_surv_total = 0
            n_settl_total = 0
            n_exp_total = 0
            n_plains_total = 0

            for i, seed in enumerate(test_seeds):
                rates = estimate_rates_from_observations(all_observations[i], seed["initial_grid"])
                n_surv_total += rates["survival_rate"] * rates["n_settlements_observed"]
                n_settl_total += rates["n_settlements_observed"]
                n_exp_total += rates["expansion_rate"] * rates["n_plains_observed"]
                n_plains_total += rates["n_plains_observed"]

            pooled_rates["survival_rate"] = n_surv_total / max(n_settl_total, 1)
            pooled_rates["expansion_rate"] = n_exp_total / max(n_plains_total, 1)

            # Apply rescaling using pooled rates
            for i, seed in enumerate(test_seeds):
                grid = seed["initial_grid"]
                gt = seed["ground_truth"]

                v5_pred = rescale_prediction(model_preds[i], grid, pooled_rates)
                trial_v5_all[i].append(weighted_kl_score(gt, v5_pred))

                v5b_pred = blend_with_observations(v5_pred, all_observations[i], grid)
                trial_v5b_all[i].append(weighted_kl_score(gt, v5b_pred))

        for i in range(len(test_seeds)):
            seed_scores_v5.append(np.mean(trial_v5_all[i]))
            seed_scores_v5b.append(np.mean(trial_v5b_all[i]))

        round_avg_v5 = np.mean(seed_scores_v5)
        round_avg_v5b = np.mean(seed_scores_v5b)
        round_avg_model = np.mean(seed_scores_model)
        regime, surv = classify_round_regime(test_seeds)

        gt0 = test_seeds[0]["ground_truth"]
        grid0 = np.array(test_seeds[0]["initial_grid"])
        settl_mask = (grid0 == SETTLEMENT) | (grid0 == PORT)
        plains_mask = (grid0 == PLAINS) | (grid0 == EMPTY)
        true_surv = (gt0[settl_mask, 1] + gt0[settl_mask, 2]).mean() if settl_mask.sum() > 0 else 0
        true_exp = (gt0[plains_mask, 1] + gt0[plains_mask, 2]).mean() if plains_mask.sum() > 0 else 0

        print(f"  {held_out[:8]} ({regime}, surv={true_surv:.3f}, exp={true_exp:.3f}):")
        print(f"    Model only:      {round_avg_model:.2f}")
        print(f"    v5 rescale:      {round_avg_v5:.2f}  ({round_avg_v5 - round_avg_model:+.2f})")
        print(f"    v5b rescale+obs: {round_avg_v5b:.2f}  ({round_avg_v5b - round_avg_model:+.2f})")
        for i in range(len(test_seeds)):
            print(f"      seed {i}: model={seed_scores_model[i]:.2f} "
                  f"v5={seed_scores_v5[i]:.2f} v5b={seed_scores_v5b[i]:.2f}")
        print()

        all_round_scores.append({
            "round": held_out[:8],
            "model": round_avg_model,
            "v5": round_avg_v5,
            "v5b": round_avg_v5b,
        })

    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    avg_model = np.mean([r["model"] for r in all_round_scores])
    avg_v5 = np.mean([r["v5"] for r in all_round_scores])
    avg_v5b = np.mean([r["v5b"] for r in all_round_scores])
    print(f"  Model only:      {avg_model:.2f}")
    print(f"  v5 rescale:      {avg_v5:.2f}  ({avg_v5 - avg_model:+.2f})")
    print(f"  v5b rescale+obs: {avg_v5b:.2f}  ({avg_v5b - avg_model:+.2f})")


if __name__ == "__main__":
    import sys
    n_q = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    n_t = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    print("=" * 60)
    print("BACKTEST v5: Observe + Regime-Rescale")
    print("=" * 60)
    print()
    backtest(n_queries_per_seed=n_q, n_trials=n_t)

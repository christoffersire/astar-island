#!/usr/bin/env python3
"""
LOO backtest for solve_v6 — compares v5 baseline against v6 improvements.

Tests each improvement incrementally:
1. GT-only v2 features (v5 baseline)
2. + per-context rescaling
3. + Markov ensemble (if model available)
4. Full v6 pipeline

Usage:
  python backtest_v6.py                    # full LOO backtest
  python backtest_v6.py --quick            # test on 2 held-out rounds
"""

import json
import os
import sys
import numpy as np
from collections import defaultdict

# Import from solve_v6 (uses same functions)
from solve_v6 import (
    NUM_CLASSES, MIN_PROB, W, H,
    OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN,
    TERRAIN_TO_CLASS, map_to_class, normalize_pred,
    compute_settlement_distance, compute_settlement_clusters,
    extract_features_v2, cell_context_markov,
    predict_v2_features, predict_markov, ensemble_predict,
    rescale_prediction_v6, bayesian_blend_observations,
    get_context_group, estimate_context_rates, estimate_global_rates,
)


def entropy(p):
    p_safe = np.maximum(p, 1e-10)
    return -np.sum(p_safe * np.log(p_safe), axis=-1)


def kl_divergence(p, q):
    p_safe = np.maximum(p, 1e-10)
    q_safe = np.maximum(q, 1e-10)
    return np.sum(p_safe * np.log(p_safe / q_safe), axis=-1)


def weighted_kl_score(ground_truth, prediction):
    kl = kl_divergence(ground_truth, prediction)
    ent = entropy(ground_truth)
    mask = ent > 0.01
    if mask.sum() == 0:
        return 100.0
    weighted_kl = np.average(kl[mask], weights=ent[mask])
    return max(0, min(100, 100 * np.exp(-3 * weighted_kl)))


def load_gt_cache(path="data/ground_truth_cache.json"):
    with open(path) as f:
        cache = json.load(f)
    rounds = {}
    for rnd in cache["rounds"]:
        rid = rnd["round_id"]
        seeds = []
        for s in rnd["seeds"]:
            if s.get("ground_truth") is None or s.get("initial_grid") is None:
                continue
            ig = s["initial_grid"]
            if isinstance(ig, dict) and "grid" in ig:
                ig = ig["grid"]
            seeds.append({
                "seed_index": s["seed_index"],
                "initial_grid": ig,
                "ground_truth": np.array(s["ground_truth"]),
            })
        if seeds:
            rounds[rid] = seeds
    return rounds


def simulate_observations(gt, initial_grid, n_viewports=10):
    """Simulate API observations by sampling from ground truth.

    Each observation is a single draw from the GT probability distribution
    (as if we made one API call that returns one stochastic outcome).
    """
    grid = np.array(initial_grid)
    from solve_v6 import plan_viewports
    viewports = plan_viewports(grid, n_viewports)

    observations = []
    for vx, vy, vw, vh in viewports:
        obs_grid = []
        for dy in range(vh):
            row = []
            for dx in range(vw):
                y, x = vy + dy, vx + dx
                if y >= H or x >= W:
                    row.append(OCEAN)
                    continue
                # Sample class from GT distribution
                probs = gt[y, x]
                cls = np.random.choice(NUM_CLASSES, p=probs)
                # Map back to terrain code
                terrain_map = {0: EMPTY, 1: SETTLEMENT, 2: PORT,
                               3: RUIN, 4: FOREST, 5: MOUNTAIN}
                row.append(terrain_map[cls])
            obs_grid.append(row)

        observations.append({
            "vx": vx, "vy": vy, "vw": vw, "vh": vh,
            "grid": obs_grid,
            "settlements": [],  # no settlement data in backtest
        })

    return observations


def build_loo_model(all_rounds, held_out_id):
    """Build v2 feature lookup from all rounds except held-out."""
    from feature_predictor_v2 import build_feature_lookup_v2
    from feature_predictor import build_terrain_baseline

    train_seeds = []
    for rid, seeds in all_rounds.items():
        if rid == held_out_id:
            continue
        train_seeds.extend(seeds)

    lookup = build_feature_lookup_v2(train_seeds)
    baseline = build_terrain_baseline(train_seeds)
    return lookup, baseline


def run_backtest(quick=False):
    print("=" * 60)
    print("BACKTEST v6 — Leave-One-Round-Out")
    print("=" * 60)

    rounds = load_gt_cache()
    round_ids = sorted(rounds.keys())
    print(f"Loaded {len(rounds)} rounds, {sum(len(s) for s in rounds.values())} seeds\n")

    if quick:
        round_ids = round_ids[:2]
        print(f"Quick mode: testing {len(round_ids)} rounds\n")

    # Check if replay model exists
    model_path = "data/replay_model_v2.json"
    has_replay_model = os.path.exists(model_path)
    if has_replay_model:
        from build_replay_model_v2 import load_model
        full_model = load_model(model_path)
        print(f"Replay model loaded: {full_model['stats']['n_feature_keys']} keys, "
              f"{full_model['stats'].get('n_markov_contexts', 0)} Markov contexts\n")
    else:
        full_model = None
        print("No replay model — testing GT-only v2 features\n")

    results = {
        "v5_baseline": [],
        "v6_context_rescale": [],
        "v6_ensemble": [],
        "v6_full": [],
    }

    n_stochastic_runs = 5  # average over multiple observation draws

    for held_out in round_ids:
        print(f"Held out: {held_out[:8]}")

        lookup, baseline = build_loo_model(rounds, held_out)
        model_loo = {
            "lookup": lookup,
            "baseline": baseline,
            "regime_lookups": full_model["regime_lookups"] if full_model else {},
            "regime_baselines": full_model["regime_baselines"] if full_model else {},
            "markov_matrices": full_model["markov_matrices"] if full_model else {},
            "markov_direct": full_model["markov_direct"] if full_model else {},
            "stats": {"n_feature_keys": len(lookup)},
        }

        has_markov = bool(model_loo["markov_matrices"])

        seed_scores = {k: [] for k in results}

        for seed in rounds[held_out]:
            gt = seed["ground_truth"]
            grid = seed["initial_grid"]

            run_scores = {k: [] for k in results}

            for run_idx in range(n_stochastic_runs):
                # Simulate observations
                obs = simulate_observations(gt, grid, n_viewports=10)

                # v5 baseline: feature model + uniform rescaling + v5 blend
                base_pred = predict_v2_features(grid, lookup, baseline)
                global_rates = estimate_global_rates(obs, grid)
                from solve_v5 import rescale_prediction, blend_observations
                v5_rescaled = rescale_prediction(base_pred, grid, global_rates)
                v5_final = blend_observations(v5_rescaled, obs, grid)
                run_scores["v5_baseline"].append(weighted_kl_score(gt, v5_final))

                # v6 rescale only (no obs blending)
                ctx_rates = estimate_context_rates(obs, grid)
                v6_rescaled = rescale_prediction_v6(base_pred, grid, ctx_rates, global_rates)
                run_scores["v6_context_rescale"].append(weighted_kl_score(gt, v6_rescaled))

                # v6 rescale + light Bayesian blend (ps=30)
                if has_markov:
                    ens_pred = ensemble_predict(grid, model_loo, regime="survival",
                                                ensemble_alpha=0.7)
                    ens_rescaled = rescale_prediction_v6(ens_pred, grid, ctx_rates, global_rates)
                    ens_blended = bayesian_blend_observations(ens_rescaled, obs, grid,
                                                              prior_strength=30.0)
                    run_scores["v6_ensemble"].append(weighted_kl_score(gt, ens_blended))
                else:
                    v6_blended = bayesian_blend_observations(v6_rescaled, obs, grid,
                                                             prior_strength=30.0)
                    run_scores["v6_ensemble"].append(weighted_kl_score(gt, v6_blended))

                # v6 full (best combo)
                if has_markov:
                    full_pred = ensemble_predict(grid, model_loo, regime="survival",
                                                 ensemble_alpha=0.7)
                else:
                    full_pred = base_pred.copy()
                full_rescaled = rescale_prediction_v6(full_pred, grid, ctx_rates, global_rates)
                full_final = bayesian_blend_observations(full_rescaled, obs, grid,
                                                         prior_strength=30.0)
                run_scores["v6_full"].append(weighted_kl_score(gt, full_final))

            for k in results:
                avg = np.mean(run_scores[k])
                seed_scores[k].append(avg)

        for k in results:
            round_avg = np.mean(seed_scores[k])
            results[k].append(round_avg)

        # Print per-round scores
        line = f"  "
        for k in results:
            line += f"{k}: {results[k][-1]:.1f}  "
        print(line)

    # Summary
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")
    for k in results:
        scores = results[k]
        if scores:
            print(f"  {k:25s}: mean={np.mean(scores):.2f}  "
                  f"worst={np.min(scores):.2f}  best={np.max(scores):.2f}")

    # Improvement over v5
    if results["v5_baseline"] and results["v6_full"]:
        v5_mean = np.mean(results["v5_baseline"])
        v6_mean = np.mean(results["v6_full"])
        print(f"\n  v5 → v6 full: {v5_mean:.2f} → {v6_mean:.2f} ({v6_mean - v5_mean:+.2f})")


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    run_backtest(quick=quick)

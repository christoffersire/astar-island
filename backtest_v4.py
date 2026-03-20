#!/usr/bin/env python3
"""
Backtest pipeline v4 against all 8 rounds using ground truth.

Simulates the full pipeline locally: regime detection from simulated
viewport queries, Bayesian updating, cross-seed pooling, spatial
smoothing, and scores against ground truth.
"""

import os
import sys
import time
import numpy as np
from collections import defaultdict

from feature_predictor import (
    load_cache, extract_seeds, weighted_kl_score, normalize_pred,
    build_feature_lookup, build_terrain_baseline, predict_feature_lookup,
    entropy, kl_divergence, NUM_CLASSES, W, H,
    OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN,
)
from bayesian_predictor import BayesianGridPredictor, TERRAIN_TO_CLASS
from viewport_planner import (
    compute_importance_map, greedy_viewport_placement,
    allocate_budget, identify_dynamic_cells,
)
from regime_predictor import (
    detect_regime_from_observations, select_regime_detection_viewports,
    RegimePredictor, simulate_query_from_gt, classify_round_regime,
)
from regime_adjust import adjust_prior_to_regime
from markov_predictor import MarkovPredictor
from pipeline import (
    build_soft_regime_prior, spatial_smooth, observe_with_propagation,
    entropy_importance_viewport, apply_cross_seed_pooling,
    POOL_WEIGHT, PRIOR_STRENGTH, COVERAGE_FRACTION, MIN_FLOOR, MAX_FLOOR,
    MARKOV_WEIGHT, SPATIAL_SMOOTH_SIGMA, COLLAPSE_FLOOR,
    DETECTION_QUERIES, SPATIAL_PROPAGATION_DISCOUNT,
)


def simulate_pipeline_on_round(train_seeds, test_seeds, round_id,
                                n_detection_queries=DETECTION_QUERIES,
                                n_mc_runs=10, verbose=True):
    """Simulate the full v4 pipeline on one held-out round.

    Returns mean score across MC runs and seeds.
    """
    # Build models from training data
    regime_predictor = RegimePredictor()
    regime_predictor.train(train_seeds)

    # Build Markov predictor from replays
    replay_dir = os.path.join("data", "replays")
    markov_pred = None
    if os.path.exists(replay_dir):
        markov_pred = MarkovPredictor()
        markov_pred.fit(replay_dir, max_replays_per_seed=30)

    # Also build v3 baseline (no Markov, no soft blend, no smoothing)
    # for comparison

    all_v4_scores = []
    all_v3_scores = []

    for run in range(n_mc_runs):
        rng = np.random.default_rng(run * 1000 + 42)
        run_v4 = []
        run_v3 = []

        for seed in test_seeds:
            grid = seed["initial_grid"]
            gt = seed["ground_truth"]
            grid_arr = np.array(grid)

            # ── Regime detection (simulated) ──
            viewports = select_regime_detection_viewports(
                grid, n_viewports=n_detection_queries
            )
            detection_obs = []
            for vx, vy, vw, vh in viewports:
                obs_grid = simulate_query_from_gt(gt, grid, vx, vy, vw, vh, rng)
                detection_obs.append({
                    "vx": vx, "vy": vy, "vw": vw, "vh": vh,
                    "grid": obs_grid,
                })

            regime, confidence, stats = detect_regime_from_observations(
                detection_obs, grid
            )

            # ── V4: soft regime + Markov + spatial ──
            prior_v4 = build_soft_regime_prior(
                grid, regime_predictor, markov_pred,
                regime, confidence, stats,
                collapse_floor=COLLAPSE_FLOOR,
            )
            pred_v4 = BayesianGridPredictor(
                grid, prior_predictions=prior_v4, prior_strength=PRIOR_STRENGTH,
            )

            # Feed detection obs with propagation
            for obs in detection_obs:
                observe_with_propagation(
                    pred_v4, obs["vx"], obs["vy"], obs["vw"], obs["vh"],
                    obs["grid"], grid,
                )

            # Simulate remaining queries (coverage + adaptive)
            remaining_budget = 45 // 5  # simplified: equal per seed
            n_coverage = max(1, int(remaining_budget * COVERAGE_FRACTION))
            n_adaptive = remaining_budget - n_coverage

            imp_map = compute_importance_map(grid)
            coverage_vps = greedy_viewport_placement(imp_map, num_viewports=n_coverage)

            for vp in coverage_vps:
                vx, vy, vw, vh = vp['x'], vp['y'], vp['w'], vp['h']
                vw = min(vw, W - vx)
                vh = min(vh, H - vy)
                obs_grid = simulate_query_from_gt(gt, grid, vx, vy, vw, vh, rng)
                observe_with_propagation(pred_v4, vx, vy, vw, vh, obs_grid, grid)

            if n_adaptive > 0:
                adaptive_vps = entropy_importance_viewport(
                    pred_v4, grid, num_viewports=n_adaptive,
                )
                for vp in adaptive_vps:
                    vx, vy, vw, vh = vp['x'], vp['y'], vp['w'], vp['h']
                    vw = min(vw, W - vx)
                    vh = min(vh, H - vy)
                    obs_grid = simulate_query_from_gt(gt, grid, vx, vy, vw, vh, rng)
                    observe_with_propagation(pred_v4, vx, vy, vw, vh, obs_grid, grid)

            prediction_v4 = pred_v4.predict_all_adaptive_floor(MIN_FLOOR, MAX_FLOOR)
            prediction_v4 = spatial_smooth(prediction_v4, grid, sigma=SPATIAL_SMOOTH_SIGMA)
            prediction_v4 = np.maximum(prediction_v4, MIN_FLOOR)
            prediction_v4 /= prediction_v4.sum(axis=-1, keepdims=True)

            score_v4 = weighted_kl_score(gt, prediction_v4)
            run_v4.append(score_v4)

            # ── V3: lookup regime + no Markov + no smoothing (baseline) ──
            if regime_predictor is not None:
                prior_v3 = regime_predictor.predict(grid, regime=regime, confidence=confidence)
                if regime in ("collapse", "survival") and confidence > 0.3:
                    prior_v3 = adjust_prior_to_regime(prior_v3, grid, stats)
            else:
                prior_v3 = None

            pred_v3 = BayesianGridPredictor(
                grid, prior_predictions=prior_v3, prior_strength=PRIOR_STRENGTH,
            )
            for obs in detection_obs:
                pred_v3.observe(obs["vx"], obs["vy"], obs["vw"], obs["vh"],
                                obs["grid"])

            # Same viewport queries but standard observe
            coverage_vps_v3 = greedy_viewport_placement(imp_map, num_viewports=n_coverage)
            for vp in coverage_vps_v3:
                vx, vy, vw, vh = vp['x'], vp['y'], vp['w'], vp['h']
                vw = min(vw, W - vx)
                vh = min(vh, H - vy)
                obs_grid = simulate_query_from_gt(gt, grid, vx, vy, vw, vh, rng)
                pred_v3.observe(vx, vy, vw, vh, obs_grid)

            prediction_v3 = pred_v3.predict_all_adaptive_floor(MIN_FLOOR, MAX_FLOOR)
            score_v3 = weighted_kl_score(gt, prediction_v3)
            run_v3.append(score_v3)

        all_v4_scores.append(np.mean(run_v4))
        all_v3_scores.append(np.mean(run_v3))

    return np.mean(all_v4_scores), np.std(all_v4_scores), np.mean(all_v3_scores)


def main():
    cache = load_cache()
    all_seeds = extract_seeds(cache)

    rounds = defaultdict(list)
    for s in all_seeds:
        rounds[s["round_id"]].append(s)
    round_ids = sorted(rounds.keys())

    print("=" * 70)
    print("PIPELINE v4 BACKTEST — Leave-One-Round-Out (8 rounds)")
    print("  v4: Markov+Lookup soft-regime + spatial smooth + propagation")
    print("  v3: Lookup regime + standard Bayesian (baseline)")
    print("=" * 70)

    n_mc = int(sys.argv[1]) if len(sys.argv) > 1 else 5

    for rid in round_ids:
        regime, surv = classify_round_regime(rounds[rid])
        print(f"  {rid[:8]}: {regime} (survival={surv:.3f})")

    v4_scores = []
    v3_scores = []
    results = []

    for held_out in round_ids:
        train = [s for s in all_seeds if s["round_id"] != held_out]
        test = rounds[held_out]
        regime, surv = classify_round_regime(test)

        print(f"\n  Held out: {held_out[:8]} ({regime}, surv={surv:.2f})")
        start = time.time()

        v4_mean, v4_std, v3_mean = simulate_pipeline_on_round(
            train, test, held_out, n_mc_runs=n_mc, verbose=False,
        )

        elapsed = time.time() - start
        delta = v4_mean - v3_mean
        print(f"    v3 (baseline): {v3_mean:.2f}")
        print(f"    v4 (new):      {v4_mean:.2f} ± {v4_std:.2f}  ({delta:+.2f})  [{elapsed:.1f}s]")

        v4_scores.append(v4_mean)
        v3_scores.append(v3_mean)
        results.append({
            "round": held_out[:8], "regime": regime,
            "v3": v3_mean, "v4": v4_mean, "delta": delta,
        })

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  {'Round':10s} {'Regime':10s} {'v3':>8s} {'v4':>8s} {'Delta':>8s}")
    print(f"  {'-'*10} {'-'*10} {'-'*8} {'-'*8} {'-'*8}")
    for r in results:
        print(f"  {r['round']:10s} {r['regime']:10s} {r['v3']:8.2f} {r['v4']:8.2f} {r['delta']:+8.2f}")
    print(f"  {'-'*10} {'-'*10} {'-'*8} {'-'*8} {'-'*8}")
    print(f"  {'MEAN':10s} {'':10s} {np.mean(v3_scores):8.2f} {np.mean(v4_scores):8.2f} {np.mean(v4_scores)-np.mean(v3_scores):+8.2f}")
    print(f"  {'WORST':10s} {'':10s} {min(v3_scores):8.2f} {min(v4_scores):8.2f}")
    print("=" * 70)


if __name__ == "__main__":
    main()

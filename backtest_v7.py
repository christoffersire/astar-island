# backtest_v7.py
"""Backtest: v7 multi-scenario ensemble vs v3 (main) vs v5 (Beta-Binomial).

Leave-one-round-out cross-validation with simulated viewport queries.
Uses viewport_masked_eval for competition-realistic evaluation.

Usage:
    python backtest_v7.py                    # all rounds
    python backtest_v7.py --n-queries 10     # 10 queries per seed
    python backtest_v7.py --n-stochastic 5   # 5 stochastic runs
"""
import argparse
import math
import os
import sys
from collections import defaultdict

import numpy as np

from shared_types import (
    Scenario, Observation, NUM_CLASSES, W, H, VP_SIZE,
    TERRAIN_TO_CLASS, OCEAN, MOUNTAIN, SETTLEMENT, PORT,
)
from feature_predictor import (
    load_cache, extract_seeds, normalize_pred, weighted_kl_score,
    build_feature_lookup, build_terrain_baseline, predict_feature_lookup,
)
from regime_predictor import classify_round_regime
from replay_scenarios import (
    build_replay_scenario_library,
    generate_all_scenarios,
)
from scenario_scorer import ScenarioScorer
from adaptive_planner import AdaptiveViewportPlanner
from ensemble_blender import blend_and_finalize, compute_observed_regime_stats
from viewport_masked_eval import sample_viewport_observation

# ── Constants ────────────────────────────────────────────────────────────────

DEFAULT_N_QUERIES = 50
DEFAULT_N_STOCHASTIC = 10
CALIBRATION_QUERIES = 2   # per-seed calibration
DECISION_GATE_THRESHOLD = 3.0


def run_v7(seed, train_seeds, replay_library_train, n_queries, rng):
    """Run v7 pipeline on one seed with simulated queries."""
    grid = seed["initial_grid"]
    gt = seed["ground_truth"]
    grid_arr = np.asarray(grid)

    # Generate scenarios from training replay library
    scenarios = generate_all_scenarios(
        grid, replay_library_train,
        include_v3=True, include_markov=False,  # skip markov for speed
        train_seeds=train_seeds,
    )

    if not scenarios:
        return weighted_kl_score(gt, np.ones((H, W, NUM_CLASSES)) / NUM_CLASSES)

    scorer = ScenarioScorer(scenarios, tau=1.0)
    planner = AdaptiveViewportPlanner(grid, vp_size=VP_SIZE)
    observed_mask = np.zeros((H, W), dtype=bool)
    observations = []

    # Phase 1: Calibration
    n_cal = min(CALIBRATION_QUERIES, n_queries)
    for q in range(n_cal):
        vx, vy, vw, vh = planner.plan_calibration_viewport(
            scenarios, scorer.get_weights(), observed_mask)
        vw = min(vw, W - vx)
        vh = min(vh, H - vy)
        obs_grid = sample_viewport_observation(gt, grid, vx, vy, vw, vh, rng)
        obs = Observation(vx=vx, vy=vy, vw=vw, vh=vh, grid=obs_grid)
        scorer.update(obs, grid)
        observations.append(obs)
        for dy in range(vh):
            for dx in range(vw):
                y, x = vy + dy, vx + dx
                if 0 <= y < H and 0 <= x < W:
                    observed_mask[y, x] = True

    # Decision gate
    eff = scorer.effective_count()
    weights = scorer.get_weights()

    if eff >= DECISION_GATE_THRESHOLD and n_queries > n_cal + 3:
        # Extra calibration
        extra = min(3, n_queries - n_cal)
        for q in range(extra):
            vx, vy, vw, vh = planner.plan_calibration_viewport(
                scenarios, scorer.get_weights(), observed_mask)
            vw = min(vw, W - vx)
            vh = min(vh, H - vy)
            obs_grid = sample_viewport_observation(gt, grid, vx, vy, vw, vh, rng)
            obs = Observation(vx=vx, vy=vy, vw=vw, vh=vh, grid=obs_grid)
            scorer.update(obs, grid)
            observations.append(obs)
            for dy in range(vh):
                for dx in range(vw):
                    y, x = vy + dy, vx + dx
                    if 0 <= y < H and 0 <= x < W:
                        observed_mask[y, x] = True
        weights = scorer.get_weights()

    # Phase 2: Targeted correction
    n_used = len(observations)
    n_remaining = n_queries - n_used
    ensemble_pred = np.tensordot(weights,
                                  np.stack([s.prediction for s in scenarios]),
                                  axes=([0], [0]))

    for q in range(n_remaining):
        vx, vy, vw, vh = planner.plan_correction_viewport(
            ensemble_pred, observed_mask)
        vw = min(vw, W - vx)
        vh = min(vh, H - vy)
        obs_grid = sample_viewport_observation(gt, grid, vx, vy, vw, vh, rng)
        obs = Observation(vx=vx, vy=vy, vw=vw, vh=vh, grid=obs_grid)
        scorer.update(obs, grid)
        observations.append(obs)
        for dy in range(vh):
            for dx in range(vw):
                y, x = vy + dy, vx + dx
                if 0 <= y < H and 0 <= x < W:
                    observed_mask[y, x] = True

    # Final blend
    weights = scorer.get_weights()
    observed_stats = compute_observed_regime_stats({0: observations}, grid)
    prediction = blend_and_finalize(
        scenarios, weights, observations, grid,
        observed_stats=observed_stats,
    )
    return weighted_kl_score(gt, prediction)


def main():
    parser = argparse.ArgumentParser(description="Backtest v7 pipeline")
    parser.add_argument("--n-queries", type=int, default=DEFAULT_N_QUERIES)
    parser.add_argument("--n-stochastic", type=int, default=DEFAULT_N_STOCHASTIC)
    args = parser.parse_args()

    print("=" * 70)
    print(f"BACKTEST: v7 multi-scenario ensemble")
    print(f"  n_queries={args.n_queries}, n_stochastic={args.n_stochastic}")
    print("=" * 70)

    cache = load_cache()
    all_seeds = extract_seeds(cache)
    print(f"\nLoaded {len(all_seeds)} seeds")

    rounds = defaultdict(list)
    for s in all_seeds:
        rounds[s["round_id"]].append(s)

    round_ids = sorted(rounds.keys())
    results = {}

    for fold_idx, held_out in enumerate(round_ids):
        train_seeds = [s for s in all_seeds if s["round_id"] != held_out]
        test_seeds = rounds[held_out]
        true_regime, true_surv = classify_round_regime(test_seeds)

        print(f"\nFold {fold_idx + 1}/{len(round_ids)}: "
              f"held out {held_out[:12]} ({true_regime}, surv={true_surv:.3f})")

        # Build replay library from training rounds only
        # (filter replay_dir to exclude held-out round)
        replay_library = build_replay_scenario_library("data/replays")
        replay_library_train = {k: v for k, v in replay_library.items()
                                 if k != held_out}

        fold_scores = []
        for run in range(args.n_stochastic):
            run_scores = []
            for seed_idx, seed in enumerate(test_seeds):
                rng_seed = hash(held_out) % (2**31) + seed_idx * 1000 + run * 100
                rng = np.random.default_rng(rng_seed)
                score = run_v7(seed, train_seeds, replay_library_train,
                               args.n_queries, rng)
                run_scores.append(score)
            fold_scores.append(np.mean(run_scores))

        mean_score = np.mean(fold_scores)
        std_score = np.std(fold_scores)
        results[held_out] = {"mean": mean_score, "std": std_score,
                              "regime": true_regime, "survival": true_surv}
        print(f"  v7: {mean_score:.2f} +/- {std_score:.2f}")

    # Summary
    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print(f"{'=' * 70}")
    print(f"{'Round':>14s}  {'Regime':>10s}  {'Surv':>6s}  {'v7 Mean':>8s}  {'Std':>6s}")
    print("-" * 50)

    for rid in round_ids:
        r = results[rid]
        print(f"  {rid[:12]:>12s}  {r['regime']:>10s}  {r['survival']:5.3f}  "
              f"{r['mean']:7.2f}  {r['std']:5.2f}")

    overall = np.mean([r["mean"] for r in results.values()])
    worst = min(results.items(), key=lambda x: x[1]["mean"])

    print("-" * 50)
    print(f"  {'OVERALL':>12s}  {'':>10s}  {'':>6s}  {overall:7.2f}")
    print(f"  {'WORST':>12s}  {worst[1]['regime']:>10s}  "
          f"{'':>6s}  {worst[1]['mean']:7.2f}  ({worst[0][:12]})")
    print()


if __name__ == "__main__":
    main()

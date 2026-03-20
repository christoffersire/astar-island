#!/usr/bin/env python3
"""
Track B4: Historical replay harness.

Simulates the full live pipeline offline:
1. Pretend a historical round is "live"
2. Train offline prior on OTHER rounds
3. Simulate API queries by sampling from ground truth distributions
4. Run regime inference on simulated observations
5. Apply gated regime conditioning
6. Score against full ground truth
7. Compare: regime-conditioned vs offline-prior-only

Repeat with multiple stochastic samplings to estimate expected value.
"""

import json
import numpy as np
from collections import defaultdict

from feature_predictor import (
    load_cache, extract_seeds, normalize_pred, weighted_kl_score,
    build_terrain_baseline, predict_terrain_baseline,
    build_feature_lookup, predict_feature_lookup,
    entropy, kl_divergence, NUM_CLASSES, W, H,
)
from regime_inference import (
    find_archetype_viewports, extract_regime_stats,
    apply_regime_conditioning, compute_historical_baselines,
    SETTLEMENT, PORT, PLAINS, EMPTY, FOREST, OCEAN, MOUNTAIN,
)


def simulate_query(ground_truth, initial_grid, vx, vy, vw, vh, rng):
    """Simulate an API query by sampling from ground truth distributions.

    For each cell in the viewport, sample one terrain outcome proportional
    to the ground truth probabilities. This mimics what a real stochastic
    simulation run would return.
    """
    gt = ground_truth
    observed_grid = []

    terrain_codes = [0, 1, 2, 3, 4, 5]  # class indices
    # Map class index back to terrain code for observation
    class_to_terrain = {0: 11, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}  # 0->plains

    for dy in range(vh):
        row = []
        y = vy + dy
        for dx in range(vw):
            x = vx + dx
            if y >= H or x >= W:
                row.append(0)
                continue

            probs = gt[y, x]
            # Handle static cells
            init = initial_grid[y][x]
            if init == OCEAN:
                row.append(OCEAN)
            elif init == MOUNTAIN:
                row.append(MOUNTAIN)
            else:
                # Sample from ground truth distribution
                cls = rng.choice(6, p=probs)
                row.append(class_to_terrain[cls])
        observed_grid.append(row)

    return observed_grid


def run_replay(cache, held_out_round_id, n_queries=12, n_replay_runs=20,
               use_ml=False, ml_model=None):
    """Run full replay for one held-out round.

    Returns dict with scores for:
    - prior_only: offline prior without regime conditioning
    - regime_conditioned: offline prior + regime conditioning
    """
    seeds = extract_seeds(cache)
    train_seeds = [s for s in seeds if s["round_id"] != held_out_round_id]
    test_seeds = [s for s in seeds if s["round_id"] == held_out_round_id]

    if not test_seeds:
        print(f"  No test seeds for round {held_out_round_id[:8]}")
        return None

    # Build offline prior from training rounds
    if use_ml and ml_model is not None:
        from ml_predictor import predict_from_model
        predict_fn = lambda grid: predict_from_model(grid, ml_model)
    else:
        lookup = build_feature_lookup(train_seeds)
        baseline = build_terrain_baseline(train_seeds)
        predict_fn = lambda grid: predict_feature_lookup(grid, lookup, baseline)

    # Compute historical baselines from training rounds only
    train_cache = {"rounds": [r for r in cache["rounds"]
                               if r["round_id"] != held_out_round_id]}
    baselines = compute_historical_baselines(train_cache)

    # Run multiple replay samplings
    prior_scores = []
    conditioned_scores = []
    regime_details = []

    for run_idx in range(n_replay_runs):
        rng = np.random.default_rng(run_idx * 1000 + 42)

        run_prior_scores = []
        run_conditioned_scores = []

        for seed in test_seeds:
            grid = seed["initial_grid"]
            gt = seed["ground_truth"]

            # Generate offline prior
            prior = predict_fn(grid)

            # Score prior only
            prior_score = weighted_kl_score(gt, prior)
            run_prior_scores.append(prior_score)

            # Simulate queries for regime inference
            viewports = find_archetype_viewports(grid)
            observations = []

            queries_used = 0
            for vp in viewports:
                if queries_used >= n_queries:
                    break
                # Query this viewport
                obs_grid = simulate_query(
                    gt, grid,
                    vp["vx"], vp["vy"], vp["vw"], vp["vh"], rng
                )
                observations.append({
                    "vx": vp["vx"], "vy": vp["vy"],
                    "vw": vp["vw"], "vh": vp["vh"],
                    "grid": obs_grid,
                    "archetype": vp["archetype"],
                    "initial_settlements": vp["settlement_positions"],
                })
                queries_used += 1

            # Extract regime stats
            regime_stats = extract_regime_stats(observations, grid)

            # Apply gated regime conditioning
            conditioned = apply_regime_conditioning(
                prior, grid, regime_stats, baselines
            )

            cond_score = weighted_kl_score(gt, conditioned)
            run_conditioned_scores.append(cond_score)

            if run_idx == 0:
                regime_details.append({
                    "regime_stats": {k: v["value"] for k, v in regime_stats.items()},
                })

        prior_scores.append(np.mean(run_prior_scores))
        conditioned_scores.append(np.mean(run_conditioned_scores))

    return {
        "prior_mean": np.mean(prior_scores),
        "prior_std": np.std(prior_scores),
        "conditioned_mean": np.mean(conditioned_scores),
        "conditioned_std": np.std(conditioned_scores),
        "improvement": np.mean(conditioned_scores) - np.mean(prior_scores),
        "worst_downside": min(np.array(conditioned_scores) - np.array(prior_scores)),
        "n_positive": sum(1 for c, p in zip(conditioned_scores, prior_scores) if c > p),
        "n_runs": n_replay_runs,
        "regime_details": regime_details,
    }


def main():
    cache = load_cache()
    seeds = extract_seeds(cache)
    round_ids = list(set(s["round_id"] for s in seeds))

    print(f"Loaded {len(seeds)} seeds from {len(round_ids)} rounds")
    print(f"Rounds: {[r[:8] for r in round_ids]}\n")

    # Try loading ML model
    ml_model = None
    try:
        from train_model import MultiClassModel
        ml_model = MultiClassModel.load("model.json")
        print("ML model loaded\n")
    except Exception as e:
        print(f"No ML model: {e}\n")

    print("=" * 70)
    print("REPLAY HARNESS: Feature Lookup Prior")
    print("=" * 70)

    for rid in round_ids:
        print(f"\n  Held out: {rid[:8]}")
        result = run_replay(cache, rid, n_queries=8, n_replay_runs=30,
                           use_ml=False)
        if result is None:
            continue

        print(f"    Prior only:       {result['prior_mean']:.2f} ± {result['prior_std']:.2f}")
        print(f"    Regime-adjusted:  {result['conditioned_mean']:.2f} ± {result['conditioned_std']:.2f}")
        print(f"    Improvement:      {result['improvement']:+.2f}")
        print(f"    Worst downside:   {result['worst_downside']:+.2f}")
        print(f"    Positive runs:    {result['n_positive']}/{result['n_runs']}")
        if result["regime_details"]:
            print(f"    Regime stats:     {result['regime_details'][0]['regime_stats']}")

    if ml_model is not None:
        print("\n" + "=" * 70)
        print("REPLAY HARNESS: ML Prior")
        print("=" * 70)

        for rid in round_ids:
            print(f"\n  Held out: {rid[:8]}")
            result = run_replay(cache, rid, n_queries=8, n_replay_runs=30,
                               use_ml=True, ml_model=ml_model)
            if result is None:
                continue

            print(f"    Prior only:       {result['prior_mean']:.2f} ± {result['prior_std']:.2f}")
            print(f"    Regime-adjusted:  {result['conditioned_mean']:.2f} ± {result['conditioned_std']:.2f}")
            print(f"    Improvement:      {result['improvement']:+.2f}")
            print(f"    Worst downside:   {result['worst_downside']:+.2f}")
            print(f"    Positive runs:    {result['n_positive']}/{result['n_runs']}")
            if result["regime_details"]:
                print(f"    Regime stats:     {result['regime_details'][0]['regime_stats']}")


if __name__ == "__main__":
    main()

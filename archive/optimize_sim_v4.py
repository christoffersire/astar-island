#!/usr/bin/env python3
"""
Overnight optimization: sweep base_death_rate and other key params
for each round to find optimal sim_v4 parameters.

Run on VM: nohup python3 optimize_sim_v4.py > optimize_v4.log 2>&1 &
"""

import json
import os
import time
import numpy as np
from itertools import product

# Import sim_v4 components
import sys
sys.path.insert(0, os.path.dirname(__file__))
from sim_v4 import monte_carlo, DEFAULT_HIDDEN, CONST, W, H, NUM_CLASSES, MIN_PROB


def weighted_kl_score(ground_truth, prediction):
    p = np.maximum(ground_truth, 1e-10)
    q = np.maximum(prediction, 1e-10)
    kl = np.sum(p * np.log(p / q), axis=-1)
    ent = -np.sum(p * np.log(p), axis=-1)
    mask = ent > 0.01
    if mask.sum() == 0:
        return 100.0
    weighted_kl = np.average(kl[mask], weights=ent[mask])
    return max(0, min(100, 100 * np.exp(-3 * weighted_kl)))


def load_gt_cache(path="data/ground_truth_cache.json"):
    with open(path) as f:
        return json.load(f)


def optimize_round(initial_grid, ground_truth, round_id, mc_runs=100):
    """Grid search over key parameters for one round/seed."""
    gt = np.array(ground_truth)

    # Parameter grid
    death_rates = [0.020, 0.025, 0.030, 0.035, 0.040, 0.045, 0.050,
                   0.055, 0.060, 0.070, 0.080, 0.100, 0.120, 0.150]
    expansion_rates = [0.06, 0.08, 0.10, 0.12, 0.14]
    food_bases = [0.10, 0.12, 0.14, 0.16]

    best_score = -1
    best_params = {}
    all_results = []

    # First pass: coarse sweep over death rate only (fast)
    print(f"    Phase 1: Death rate sweep ({mc_runs} MC runs each)...")
    for dr in death_rates:
        params = {"base_death_rate": dr}
        pred = monte_carlo(initial_grid, params, n_runs=mc_runs, years=50)
        score = weighted_kl_score(gt, pred)
        all_results.append({"base_death_rate": dr, "score": score})
        if score > best_score:
            best_score = score
            best_params = params.copy()
        print(f"      dr={dr:.3f}: {score:.2f}", flush=True)

    best_dr = best_params["base_death_rate"]
    print(f"    Best death rate: {best_dr} (score={best_score:.2f})")

    # Fine-tune death rate around best
    fine_rates = [best_dr - 0.010, best_dr - 0.005, best_dr - 0.002,
                  best_dr + 0.002, best_dr + 0.005, best_dr + 0.010]
    fine_rates = [r for r in fine_rates if 0.01 < r < 0.20]

    print(f"    Phase 2: Fine-tuning death rate...")
    for dr in fine_rates:
        params = {"base_death_rate": dr}
        pred = monte_carlo(initial_grid, params, n_runs=mc_runs, years=50)
        score = weighted_kl_score(gt, pred)
        all_results.append({"base_death_rate": dr, "score": score})
        if score > best_score:
            best_score = score
            best_params = params.copy()
        print(f"      dr={dr:.3f}: {score:.2f}", flush=True)

    best_dr = best_params["base_death_rate"]
    print(f"    Best death rate (fine): {best_dr} (score={best_score:.2f})")

    # Phase 3: sweep expansion rate with best death rate
    print(f"    Phase 3: Expansion rate sweep...")
    for er in expansion_rates:
        params = {"base_death_rate": best_dr, "expansion_rate": er}
        pred = monte_carlo(initial_grid, params, n_runs=mc_runs, years=50)
        score = weighted_kl_score(gt, pred)
        all_results.append({"base_death_rate": best_dr, "expansion_rate": er, "score": score})
        if score > best_score:
            best_score = score
            best_params = params.copy()
        print(f"      er={er:.2f}: {score:.2f}", flush=True)

    # Phase 4: sweep food base
    print(f"    Phase 4: Food base sweep...")
    for fb in food_bases:
        params = {**best_params, "food_base": fb}
        pred = monte_carlo(initial_grid, params, n_runs=mc_runs, years=50)
        score = weighted_kl_score(gt, pred)
        all_results.append({**best_params, "food_base": fb, "score": score})
        if score > best_score:
            best_score = score
            best_params = params.copy()
        print(f"      fb={fb:.2f}: {score:.2f}", flush=True)

    # Phase 5: sweep food_forest_coeff and food_plains_coeff
    print(f"    Phase 5: Food terrain coefficients...")
    for fc in [0.000, 0.002, 0.004, 0.006, 0.008, 0.010]:
        for pc in [0.000, 0.002, 0.004, 0.006]:
            params = {**best_params, "food_forest_coeff": fc, "food_plains_coeff": pc}
            pred = monte_carlo(initial_grid, params, n_runs=mc_runs, years=50)
            score = weighted_kl_score(gt, pred)
            if score > best_score:
                best_score = score
                best_params = params.copy()
                print(f"      fc={fc:.3f} pc={pc:.3f}: {score:.2f} ***", flush=True)

    # Phase 6: sweep defense_growth and food_pop_consumption
    print(f"    Phase 6: Defense growth and pop consumption...")
    for dg in [0.010, 0.015, 0.020, 0.025, 0.030]:
        params = {**best_params, "defense_growth": dg}
        pred = monte_carlo(initial_grid, params, n_runs=mc_runs, years=50)
        score = weighted_kl_score(gt, pred)
        if score > best_score:
            best_score = score
            best_params = params.copy()
            print(f"      dg={dg:.3f}: {score:.2f} ***", flush=True)

    for fpc in [-0.07, -0.08, -0.09, -0.10, -0.11, -0.12, -0.13]:
        params = {**best_params, "food_pop_consumption": fpc}
        pred = monte_carlo(initial_grid, params, n_runs=mc_runs, years=50)
        score = weighted_kl_score(gt, pred)
        if score > best_score:
            best_score = score
            best_params = params.copy()
            print(f"      fpc={fpc:.2f}: {score:.2f} ***", flush=True)

    # Phase 7: expansion distance weights
    print(f"    Phase 7: Expansion distance...")
    dist_options = [
        [0.98, 0.02, 0.00, 0.00, 0.00],
        [0.85, 0.12, 0.03, 0.00, 0.00],
        [0.70, 0.20, 0.08, 0.02, 0.00],
        [0.55, 0.30, 0.10, 0.04, 0.01],
        [0.45, 0.30, 0.15, 0.08, 0.02],
    ]
    for dw in dist_options:
        params = {**best_params, "expansion_dist_weights": dw}
        pred = monte_carlo(initial_grid, params, n_runs=mc_runs, years=50)
        score = weighted_kl_score(gt, pred)
        if score > best_score:
            best_score = score
            best_params = params.copy()
            print(f"      dist={dw}: {score:.2f} ***", flush=True)

    # Final: run with more MC runs for reliable score
    print(f"    Final: 500 MC runs with best params...")
    pred = monte_carlo(initial_grid, best_params, n_runs=500, years=50)
    final_score = weighted_kl_score(gt, pred)
    print(f"    FINAL SCORE: {final_score:.2f}")

    return {
        "best_params": {k: (v if not isinstance(v, np.floating) else float(v))
                        for k, v in best_params.items()},
        "best_score_100mc": round(best_score, 2),
        "final_score_500mc": round(final_score, 2),
        "all_results": all_results,
    }


def main():
    print("=" * 70)
    print("SIM_V4 PARAMETER OPTIMIZATION")
    print("=" * 70)
    print(f"Started: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    cache = load_gt_cache()
    all_round_results = {}

    for rnd in cache["rounds"]:
        rid = rnd["round_id"][:8]
        print(f"\n{'='*60}")
        print(f"Round: {rid}")
        print(f"{'='*60}")

        # Optimize on seed 0, validate on seed 1
        for seed_idx in [0]:
            seed = rnd["seeds"][seed_idx]
            initial_grid = seed["initial_grid"]
            if isinstance(initial_grid, dict):
                initial_grid = initial_grid["grid"]
            gt = seed["ground_truth"]

            print(f"\n  Seed {seed_idx}:")
            t0 = time.time()
            result = optimize_round(initial_grid, gt, rid, mc_runs=100)
            elapsed = time.time() - t0
            print(f"  Completed in {elapsed:.0f}s")

            all_round_results[f"{rid}_seed{seed_idx}"] = result

        # Cross-validate: use best params from seed 0 on seeds 1-4
        best_params = all_round_results[f"{rid}_seed0"]["best_params"]
        print(f"\n  Cross-validation (seeds 1-4) with best params:")
        cv_scores = []
        for seed_idx in range(1, min(5, len(rnd["seeds"]))):
            seed = rnd["seeds"][seed_idx]
            ig = seed["initial_grid"]
            if isinstance(ig, dict):
                ig = ig["grid"]
            gt_arr = np.array(seed["ground_truth"])

            pred = monte_carlo(ig, best_params, n_runs=100, years=50)
            score = weighted_kl_score(gt_arr, pred)
            cv_scores.append(score)
            print(f"    Seed {seed_idx}: {score:.2f}")

        if cv_scores:
            print(f"    CV avg: {np.mean(cv_scores):.2f}")

    # Save results
    output_path = "data/sim_v4_optimized_params.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Convert numpy types for JSON serialization
    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    serializable = {}
    for k, v in all_round_results.items():
        serializable[k] = {
            "best_params": {pk: convert(pv) for pk, pv in v["best_params"].items()},
            "best_score_100mc": v["best_score_100mc"],
            "final_score_500mc": v["final_score_500mc"],
        }

    with open(output_path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\nResults saved to {output_path}")

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for k, v in all_round_results.items():
        print(f"  {k}: score={v['final_score_500mc']:.2f} params={v['best_params']}")

    print(f"\nCompleted: {time.strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Calibrate local_sim.py parameters against replay data.

Compares local simulator trajectories (year-by-year) against real
replay trajectories from the /replay endpoint. Uses parallel parameter
sweeps to find the best match.

Strategy:
1. Load replay data → extract behavioral fingerprints per round
2. Run local_sim with candidate params → extract same fingerprints
3. Minimize fingerprint distance using parallel random search
4. Save calibrated params per regime (collapse vs survival)

Designed to run on GCP VMs with many cores for massive parallelism.

Usage:
    python calibrate_from_replays.py                  # local, 4 workers
    python calibrate_from_replays.py --workers 64     # GCP VM with 64 cores
    python calibrate_from_replays.py --candidates 5000 --workers 64
"""

import argparse
import json
import os
import time
from collections import defaultdict
from multiprocessing import Pool, cpu_count

import numpy as np

from local_sim import run_simulation, DEFAULT_PARAMS, map_to_class
from feature_predictor import (
    load_cache, extract_seeds, weighted_kl_score,
    NUM_CLASSES, W, H,
)

REPLAY_DIR = os.path.join("data", "replays")
OUTPUT_FILE = "data/calibrated_params_replay.json"

# Parameters to sweep and their ranges
SWEEP_RANGES = {
    "food_per_forest":           (0.1,  2.0),
    "food_per_plains":           (0.05, 1.0),
    "initial_food":              (1.0,  8.0),
    "initial_population":        (3.0,  15.0),
    "expansion_food_threshold":  (2.0,  10.0),
    "expansion_prob":            (0.005, 0.15),
    "port_wealth_threshold":     (2.0,  10.0),
    "raid_prob_base":            (0.01, 0.20),
    "raid_desperation_bonus":    (0.01, 0.15),
    "raid_loot_fraction":        (0.05, 0.25),
    "collapse_threshold":        (0.0,  3.0),
    "winter_food_loss_base":     (0.3,  2.0),
    "winter_severity_std":       (0.01, 0.4),
    "reclaim_prob":              (0.001, 0.1),
    "rebuild_prob":              (0.01, 0.2),
    "ruin_decay_prob":           (0.01, 0.3),
    "collapse_to_plains_prob":   (0.1,  0.6),
    "collapse_to_forest_prob":   (0.01, 0.3),
    "expansion_range":           (1, 4),
    "base_population":           (5.0,  15.0),
    "global_stress_prob":        (0.0,  0.15),
    "global_stress_severity":    (0.2,  0.7),
}

TERRAIN_TO_CLASS = {0: 0, 10: 0, 11: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}


# ── Fingerprint extraction ─────────────────────────────────────────────────

def extract_fingerprint_from_replay(replay):
    """Extract behavioral fingerprint from a replay's final state."""
    frames = replay["frames"]
    initial_grid = np.array(frames[0]["grid"])
    final_grid = np.array(frames[-1]["grid"])

    settl_mask = (initial_grid == 1) | (initial_grid == 2)
    forest_mask = initial_grid == 4
    plains_mask = (initial_grid == 11) | (initial_grid == 0)

    fp = {}

    # Settlement survival
    if settl_mask.sum() > 0:
        survived = ((final_grid == 1) | (final_grid == 2)) & settl_mask
        fp["survival_rate"] = float(survived.sum() / settl_mask.sum())
        fp["to_ruin_rate"] = float((final_grid == 3)[settl_mask].sum() / settl_mask.sum())
        fp["to_forest_rate"] = float((final_grid == 4)[settl_mask].sum() / settl_mask.sum())

    # Forest stability
    if forest_mask.sum() > 0:
        fp["forest_stability"] = float((final_grid == 4)[forest_mask].sum() / forest_mask.sum())
        fp["forest_colonized"] = float(
            ((final_grid == 1) | (final_grid == 2))[forest_mask].sum() / forest_mask.sum()
        )

    # Expansion onto plains
    if plains_mask.sum() > 0:
        fp["expansion_rate"] = float(
            ((final_grid == 1) | (final_grid == 2))[plains_mask].sum() / plains_mask.sum()
        )

    # Settlement count change
    initial_settl = settl_mask.sum()
    final_settl = ((final_grid == 1) | (final_grid == 2)).sum()
    fp["settlement_growth"] = float(final_settl / max(initial_settl, 1))

    return fp


def extract_fingerprint_from_sim(initial_grid, params, n_runs=50):
    """Run local sim and extract average fingerprint."""
    grid_np = np.array(initial_grid)
    settl_mask = (grid_np == 1) | (grid_np == 2)
    forest_mask = grid_np == 4
    plains_mask = (grid_np == 11) | (grid_np == 0)

    fps = defaultdict(list)
    for seed in range(n_runs):
        final = run_simulation(initial_grid, params, rng_seed=seed)
        final_np = np.array([[map_to_class(c) for c in row] for row in final])
        # Use same class mapping for consistency
        final_grid = np.array(final)

        if settl_mask.sum() > 0:
            survived = ((final_grid == 1) | (final_grid == 2)) & settl_mask
            fps["survival_rate"].append(survived.sum() / settl_mask.sum())
            fps["to_ruin_rate"].append((final_grid == 3)[settl_mask].sum() / settl_mask.sum())
            fps["to_forest_rate"].append((final_grid == 4)[settl_mask].sum() / settl_mask.sum())

        if forest_mask.sum() > 0:
            fps["forest_stability"].append((final_grid == 4)[forest_mask].sum() / forest_mask.sum())
            fps["forest_colonized"].append(
                ((final_grid == 1) | (final_grid == 2))[forest_mask].sum() / forest_mask.sum()
            )

        if plains_mask.sum() > 0:
            fps["expansion_rate"].append(
                ((final_grid == 1) | (final_grid == 2))[plains_mask].sum() / plains_mask.sum()
            )

        initial_settl = settl_mask.sum()
        final_settl = ((final_grid == 1) | (final_grid == 2)).sum()
        fps["settlement_growth"].append(final_settl / max(initial_settl, 1))

    return {k: float(np.mean(v)) for k, v in fps.items()}


def fingerprint_distance(fp1, fp2):
    """Euclidean distance between two fingerprints."""
    keys = set(fp1.keys()) & set(fp2.keys())
    if not keys:
        return float("inf")
    diffs = [(fp1[k] - fp2[k]) ** 2 for k in keys]
    return float(np.sqrt(np.mean(diffs)))


# ── Scoring against ground truth distributions ─────────────────────────────

def score_params_against_gt(params, round_seeds, n_runs=100):
    """Score parameter set against ground truth distributions."""
    from local_sim import monte_carlo
    scores = []
    for seed in round_seeds:
        grid = seed["initial_grid"]
        gt = seed["ground_truth"]
        pred = monte_carlo(grid, params, n_runs=n_runs, n_workers=1)
        pred = np.maximum(pred, 0.005)
        pred /= pred.sum(axis=-1, keepdims=True)
        scores.append(weighted_kl_score(gt, pred))
    return float(np.mean(scores))


# ── Loading replay data ────────────────────────────────────────────────────

def load_replays(round_id, seed_index=0, max_replays=None):
    """Load replay files for a given round and seed."""
    seed_dir = os.path.join(REPLAY_DIR, round_id, f"seed_{seed_index}")
    if not os.path.exists(seed_dir):
        return []
    files = sorted([f for f in os.listdir(seed_dir) if f.endswith(".json")])
    if max_replays:
        files = files[:max_replays]
    replays = []
    for fname in files:
        with open(os.path.join(seed_dir, fname)) as f:
            replays.append(json.load(f))
    return replays


def compute_target_fingerprint(round_id, n_seeds=5, max_replays=50):
    """Compute average fingerprint across seeds and replays for a round."""
    all_fps = defaultdict(list)
    for seed_idx in range(n_seeds):
        replays = load_replays(round_id, seed_idx, max_replays)
        for replay in replays:
            fp = extract_fingerprint_from_replay(replay)
            for k, v in fp.items():
                all_fps[k].append(v)
    return {k: float(np.mean(v)) for k, v in all_fps.items()}


# ── Parallel parameter sweep ───────────────────────────────────────────────

def _evaluate_candidate(args):
    """Worker function for parallel evaluation."""
    candidate_params, initial_grid, target_fp, n_sim_runs = args
    sim_fp = extract_fingerprint_from_sim(initial_grid, candidate_params, n_runs=n_sim_runs)
    dist = fingerprint_distance(sim_fp, target_fp)
    return dist, candidate_params, sim_fp


def random_params(rng):
    """Generate random parameter set within sweep ranges."""
    params = dict(DEFAULT_PARAMS)
    for key, (lo, hi) in SWEEP_RANGES.items():
        if isinstance(lo, int) and isinstance(hi, int):
            params[key] = int(rng.integers(lo, hi + 1))
        else:
            params[key] = float(rng.uniform(lo, hi))
    return params


def mutate_params(base_params, rng, mutation_rate=0.2):
    """Mutate a parameter set by perturbing a few parameters."""
    params = dict(base_params)
    for key, (lo, hi) in SWEEP_RANGES.items():
        if rng.random() < mutation_rate:
            if isinstance(lo, int) and isinstance(hi, int):
                params[key] = int(rng.integers(lo, hi + 1))
            else:
                current = params[key]
                delta = rng.normal(0, (hi - lo) * 0.1)
                params[key] = float(np.clip(current + delta, lo, hi))
    return params


def calibrate_round(round_id, initial_grid, n_candidates=500,
                    n_sim_runs=30, n_workers=4, top_k=10):
    """Run parallel parameter sweep for one round."""
    target_fp = compute_target_fingerprint(round_id)
    if not target_fp:
        print(f"  No replay data for {round_id[:8]}")
        return None

    print(f"  Target fingerprint: {target_fp}")
    rng = np.random.default_rng(42)

    # Phase 1: Random search
    print(f"  Phase 1: Random search ({n_candidates} candidates, "
          f"{n_sim_runs} sims each, {n_workers} workers)...")

    candidates = [random_params(rng) for _ in range(n_candidates)]
    args = [(c, initial_grid, target_fp, n_sim_runs) for c in candidates]

    start = time.time()
    if n_workers > 1:
        with Pool(n_workers) as pool:
            results = pool.map(_evaluate_candidate, args)
    else:
        results = [_evaluate_candidate(a) for a in args]
    elapsed = time.time() - start

    results.sort(key=lambda x: x[0])
    best_dist, best_params, best_fp = results[0]
    print(f"  Phase 1 done in {elapsed:.0f}s. Best distance: {best_dist:.4f}")
    print(f"  Best fingerprint: {best_fp}")

    # Phase 2: Mutation around top-k
    print(f"  Phase 2: Mutation search around top {top_k}...")
    top_params = [r[1] for r in results[:top_k]]
    mutation_candidates = []
    for base in top_params:
        for _ in range(n_candidates // top_k):
            mutation_candidates.append(mutate_params(base, rng))

    args = [(c, initial_grid, target_fp, n_sim_runs) for c in mutation_candidates]
    start = time.time()
    if n_workers > 1:
        with Pool(n_workers) as pool:
            results2 = pool.map(_evaluate_candidate, args)
    else:
        results2 = [_evaluate_candidate(a) for a in args]
    elapsed = time.time() - start

    all_results = results + results2
    all_results.sort(key=lambda x: x[0])
    best_dist, best_params, best_fp = all_results[0]
    print(f"  Phase 2 done in {elapsed:.0f}s. Best distance: {best_dist:.4f}")
    print(f"  Best fingerprint: {best_fp}")

    return {
        "params": best_params,
        "distance": best_dist,
        "fingerprint": best_fp,
        "target_fingerprint": target_fp,
    }


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Calibrate local_sim against replay data"
    )
    parser.add_argument("--workers", type=int, default=max(1, cpu_count() - 1),
                        help=f"Parallel workers (default: {max(1, cpu_count()-1)})")
    parser.add_argument("--candidates", type=int, default=500,
                        help="Candidates per phase (default: 500)")
    parser.add_argument("--sim-runs", type=int, default=30,
                        help="MC runs per candidate (default: 30)")
    parser.add_argument("--round", type=str, default=None,
                        help="Specific round ID prefix (default: all)")
    args = parser.parse_args()

    # Load ground truth cache for initial grids
    cache = load_cache("data/ground_truth_cache.json")
    seeds = extract_seeds(cache)
    round_ids = sorted(set(s["round_id"] for s in seeds))

    if args.round:
        round_ids = [r for r in round_ids if r.startswith(args.round)]

    # Check which rounds have replay data
    available = []
    for rid in round_ids:
        replay_dir = os.path.join(REPLAY_DIR, rid)
        if os.path.exists(replay_dir):
            n_files = sum(
                len([f for f in os.listdir(os.path.join(replay_dir, d))
                     if f.endswith(".json")])
                for d in os.listdir(replay_dir)
                if os.path.isdir(os.path.join(replay_dir, d))
            )
            available.append((rid, n_files))
            print(f"Round {rid[:8]}: {n_files} replay files")

    if not available:
        print("No replay data found. Run fetch_replays.py first.")
        return

    # Classify rounds by regime
    regime_rounds = defaultdict(list)
    for rid, n_files in available:
        round_seeds = [s for s in seeds if s["round_id"] == rid]
        gt0 = np.array(round_seeds[0]["ground_truth"])
        grid0 = np.array(round_seeds[0]["initial_grid"])
        settl_mask = (grid0 == 1) | (grid0 == 2)
        surv = (gt0[settl_mask, 1] + gt0[settl_mask, 2]).mean() if settl_mask.sum() > 0 else 0
        regime = "collapse" if surv < 0.10 else "survival"
        regime_rounds[regime].append((rid, round_seeds, n_files))

    print(f"\nRegimes: {dict({k: len(v) for k, v in regime_rounds.items()})}")

    # Calibrate per regime
    results = {}
    for regime, rounds in regime_rounds.items():
        print(f"\n{'='*60}")
        print(f"Calibrating {regime} regime ({len(rounds)} rounds)")
        print(f"{'='*60}")

        best_overall = None
        for rid, round_seeds, n_files in rounds:
            initial_grid = round_seeds[0]["initial_grid"]
            print(f"\nRound {rid[:8]} ({n_files} replays):")

            result = calibrate_round(
                rid, initial_grid,
                n_candidates=args.candidates,
                n_sim_runs=args.sim_runs,
                n_workers=args.workers,
            )

            if result and (best_overall is None or result["distance"] < best_overall["distance"]):
                best_overall = result

            # Also score against ground truth
            if result:
                gt_score = score_params_against_gt(
                    result["params"], round_seeds[:2], n_runs=50
                )
                print(f"  GT score: {gt_score:.2f}")
                result["gt_score"] = gt_score

        if best_overall:
            results[regime] = best_overall
            print(f"\nBest {regime} params: distance={best_overall['distance']:.4f}")

    # Save results
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    serializable = {}
    for regime, result in results.items():
        serializable[regime] = {
            "params": result["params"],
            "distance": result["distance"],
            "fingerprint": result["fingerprint"],
            "target_fingerprint": result["target_fingerprint"],
            "gt_score": result.get("gt_score"),
        }
    with open(OUTPUT_FILE, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"\nSaved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Offline parameter optimizer — tunes local_sim params against cached ground truth."""

import json
import time
import numpy as np
from local_sim import monte_carlo, DEFAULT_PARAMS

CACHE_FILE = "data/ground_truth_cache.json"
NUM_CLASSES = 6
MIN_PROB = 0.01

# Parameters to optimize and their search ranges
SEARCH_SPACE = {
    "food_per_forest":       (0.3,  2.0),
    "food_per_plains":       (0.05, 0.8),
    "initial_food":          (2.0,  8.0),
    "winter_food_loss_base": (0.2,  1.5),
    "winter_severity_std":   (0.05, 0.5),
    "raid_prob_base":        (0.01, 0.15),
    "raid_desperation_bonus": (0.02, 0.20),
    "raid_loot_fraction":    (0.05, 0.30),
    "raid_food_threshold":   (0.5,  3.0),
    "expansion_food_threshold": (2.0, 8.0),
    "expansion_prob":        (0.02, 0.20),
    "reclaim_prob":          (0.01, 0.15),
    "ruin_decay_prob":       (0.02, 0.20),
    "rebuild_food_threshold": (1.5, 6.0),
    "rebuild_prob":          (0.02, 0.15),
    "port_wealth_threshold": (1.5, 6.0),
    "collapse_threshold":    (-1.0, 1.0),
}


def load_cache():
    with open(CACHE_FILE) as f:
        return json.load(f)


def normalize_pred(pred):
    pred = np.maximum(pred, MIN_PROB)
    pred /= pred.sum(axis=-1, keepdims=True)
    return pred


def entropy(p):
    p_safe = np.maximum(p, 1e-10)
    return -np.sum(p_safe * np.log(p_safe), axis=-1)


def kl_divergence(p, q):
    p_safe = np.maximum(p, 1e-10)
    q_safe = np.maximum(q, 1e-10)
    return np.sum(p_safe * np.log(p_safe / q_safe), axis=-1)


def score_prediction(ground_truth, prediction):
    kl = kl_divergence(ground_truth, prediction)
    ent = entropy(ground_truth)
    mask = ent > 0.01
    if mask.sum() == 0:
        return 100.0
    weighted_kl = np.average(kl[mask], weights=ent[mask])
    return max(0, min(100, 100 * np.exp(-3 * weighted_kl)))


def evaluate_params(params, seeds_data, mc_runs=50):
    """Score params across all cached seeds. Returns average score."""
    scores = []
    for seed in seeds_data:
        initial_grid = seed["initial_grid"]
        ground_truth = np.array(seed["ground_truth"])

        pred = monte_carlo(initial_grid, params, n_runs=mc_runs)
        pred = normalize_pred(pred)

        score = score_prediction(ground_truth, pred)
        scores.append(score)

    return np.mean(scores)


def extract_seeds(cache):
    """Flatten all seeds from all rounds."""
    seeds = []
    for rnd in cache["rounds"]:
        for seed in rnd["seeds"]:
            if seed.get("ground_truth") is not None and seed.get("initial_grid") is not None:
                # Handle nested initial_grid structure
                ig = seed["initial_grid"]
                if isinstance(ig, dict) and "grid" in ig:
                    ig = ig["grid"]
                seeds.append({
                    "initial_grid": ig,
                    "ground_truth": seed["ground_truth"],
                })
    return seeds


def random_params(rng, base_params):
    """Generate random params within search space."""
    p = dict(base_params)
    for name, (lo, hi) in SEARCH_SPACE.items():
        p[name] = float(rng.uniform(lo, hi))
    return p


def mutate_params(rng, params, scale=0.15):
    """Mutate params by a small amount."""
    p = dict(params)
    for name, (lo, hi) in SEARCH_SPACE.items():
        if rng.random() < 0.3:  # mutate 30% of params
            current = p[name]
            delta = (hi - lo) * scale * rng.normal()
            p[name] = float(np.clip(current + delta, lo, hi))
    return p


def optimize(n_random=150, n_mutations=300, mc_runs_coarse=30, mc_runs_fine=80):
    cache = load_cache()
    all_seeds = extract_seeds(cache)
    print(f"Loaded {len(all_seeds)} seeds for optimization")

    if not all_seeds:
        print("No valid seeds found!")
        return

    # Use a subset for fast iteration, full set for final eval
    rng = np.random.default_rng(42)

    # Evaluate default params first
    print("\n── Evaluating current default params ──")
    default_score = evaluate_params(DEFAULT_PARAMS, all_seeds, mc_runs=mc_runs_coarse)
    print(f"Default params score: {default_score:.2f}/100")

    best_params = dict(DEFAULT_PARAMS)
    best_score = default_score

    # Phase 1: Random search
    print(f"\n── Phase 1: Random search ({n_random} candidates, {mc_runs_coarse} MC runs) ──")
    start = time.time()
    top_candidates = [(best_score, dict(best_params))]

    for i in range(n_random):
        candidate = random_params(rng, DEFAULT_PARAMS)
        score = evaluate_params(candidate, all_seeds, mc_runs=mc_runs_coarse)
        top_candidates.append((score, dict(candidate)))
        top_candidates.sort(key=lambda x: x[0], reverse=True)
        top_candidates = top_candidates[:20]

        if score > best_score:
            best_score = score
            best_params = dict(candidate)
            elapsed = time.time() - start
            print(f"  [{i+1}/{n_random}] New best: {best_score:.2f}/100 ({elapsed:.0f}s)")

        if (i + 1) % 25 == 0:
            elapsed = time.time() - start
            print(f"  [{i+1}/{n_random}] Best so far: {best_score:.2f}/100 ({elapsed:.0f}s)")

    # Phase 2: Mutations from top candidates
    print(f"\n── Phase 2: Mutation search ({n_mutations} candidates) ──")
    for i in range(n_mutations):
        # Pick a random top candidate to mutate
        parent_idx = int(rng.integers(min(10, len(top_candidates))))
        parent = top_candidates[parent_idx][1]
        candidate = mutate_params(rng, parent)

        score = evaluate_params(candidate, all_seeds, mc_runs=mc_runs_coarse)
        top_candidates.append((score, dict(candidate)))
        top_candidates.sort(key=lambda x: x[0], reverse=True)
        top_candidates = top_candidates[:20]

        if score > best_score:
            best_score = score
            best_params = dict(candidate)
            elapsed = time.time() - start
            print(f"  [{i+1}/{n_mutations}] New best: {best_score:.2f}/100 ({elapsed:.0f}s)")

        if (i + 1) % 50 == 0:
            elapsed = time.time() - start
            print(f"  [{i+1}/{n_mutations}] Best so far: {best_score:.2f}/100 ({elapsed:.0f}s)")

    # Phase 3: Fine evaluation of top 5 with more MC runs
    print(f"\n── Phase 3: Fine evaluation (top 5, {mc_runs_fine} MC runs) ──")
    fine_results = []
    for rank, (coarse_score, params) in enumerate(top_candidates[:5]):
        fine_score = evaluate_params(params, all_seeds, mc_runs=mc_runs_fine)
        fine_results.append((fine_score, params))
        print(f"  Rank {rank+1}: coarse={coarse_score:.2f} → fine={fine_score:.2f}")

    fine_results.sort(key=lambda x: x[0], reverse=True)
    best_score, best_params = fine_results[0]

    # Print results
    elapsed = time.time() - start
    print(f"\n{'='*60}")
    print(f"Optimization complete in {elapsed:.0f}s")
    print(f"Best score: {best_score:.2f}/100 (was {default_score:.2f})")
    print(f"\nOptimized parameters:")
    for name in sorted(SEARCH_SPACE.keys()):
        old = DEFAULT_PARAMS.get(name, "N/A")
        new = best_params[name]
        flag = " ←" if isinstance(old, (int, float)) and abs(new - old) / max(abs(old), 0.01) > 0.1 else ""
        print(f"  {name:30s} = {new:8.4f}  (was {old}){flag}")

    # Save best params
    with open("data/optimized_params.json", "w") as f:
        json.dump({"params": best_params, "score": best_score}, f, indent=2)
    print(f"\nSaved to data/optimized_params.json")

    # Also print as Python dict for easy copy-paste into DEFAULT_PARAMS
    print(f"\n# Copy-paste into DEFAULT_PARAMS:")
    for name in sorted(best_params.keys()):
        if name in SEARCH_SPACE:
            print(f'    "{name}": {best_params[name]:.4f},')

    return best_params, best_score


if __name__ == "__main__":
    optimize()

#!/usr/bin/env python3
"""Deeper optimizer v2 — starts from v1 best, uses more MC runs and finer mutations."""

import json
import time
import numpy as np
from local_sim import monte_carlo, DEFAULT_PARAMS

CACHE_FILE = "data/ground_truth_cache.json"
NUM_CLASSES = 6
MIN_PROB = 0.01

# Best from v1
V1_BEST = {
    **DEFAULT_PARAMS,
    "collapse_threshold": -0.1477,
    "expansion_food_threshold": 3.5401,
    "expansion_prob": 0.0292,
    "food_per_forest": 1.8860,
    "food_per_plains": 0.3855,
    "initial_food": 6.5723,
    "port_wealth_threshold": 2.6779,
    "raid_desperation_bonus": 0.1798,
    "raid_food_threshold": 1.8090,
    "raid_loot_fraction": 0.1686,
    "raid_prob_base": 0.1015,
    "rebuild_food_threshold": 2.4516,
    "rebuild_prob": 0.0891,
    "reclaim_prob": 0.0100,
    "ruin_decay_prob": 0.1560,
    "winter_food_loss_base": 0.9708,
    "winter_severity_std": 0.0648,
}

SEARCH_SPACE = {
    "food_per_forest":       (0.5,  3.0),
    "food_per_plains":       (0.05, 1.0),
    "initial_food":          (2.0,  10.0),
    "initial_wealth":        (0.5,  5.0),
    "initial_population":    (3.0,  20.0),
    "population_growth_food_threshold": (1.0, 6.0),
    "population_growth_rate": (0.01, 0.15),
    "winter_food_loss_base": (0.2,  2.0),
    "winter_severity_std":   (0.01, 0.5),
    "raid_prob_base":        (0.01, 0.20),
    "raid_desperation_bonus": (0.02, 0.25),
    "raid_loot_fraction":    (0.05, 0.35),
    "raid_food_threshold":   (0.5,  4.0),
    "expansion_food_threshold": (1.5, 10.0),
    "expansion_prob":        (0.01, 0.25),
    "reclaim_prob":          (0.005, 0.15),
    "ruin_decay_prob":       (0.02, 0.30),
    "rebuild_food_threshold": (1.0, 8.0),
    "rebuild_prob":          (0.01, 0.20),
    "port_wealth_threshold": (1.0, 8.0),
    "longship_wealth_threshold": (3.0, 12.0),
    "collapse_threshold":    (-2.0, 2.0),
    "trade_range":           (3, 15),
    "trade_food_gain":       (0.1, 1.5),
    "trade_wealth_gain":     (0.1, 1.0),
    "tech_diffusion_rate":   (0.01, 0.15),
    "dispersal_fraction":    (0.1, 0.9),
    "port_restore_prob":     (0.01, 0.15),
    "collapse_to_plains_prob": (0.1, 0.6),
    "collapse_to_forest_prob": (0.05, 0.4),
    "expansion_range":       (1, 5),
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
    scores = []
    for seed in seeds_data:
        pred = monte_carlo(seed["initial_grid"], params, n_runs=mc_runs)
        pred = normalize_pred(pred)
        score = score_prediction(np.array(seed["ground_truth"]), pred)
        scores.append(score)
    return np.mean(scores)


def extract_seeds(cache):
    seeds = []
    for rnd in cache["rounds"]:
        for seed in rnd["seeds"]:
            if seed.get("ground_truth") is not None and seed.get("initial_grid") is not None:
                ig = seed["initial_grid"]
                if isinstance(ig, dict) and "grid" in ig:
                    ig = ig["grid"]
                seeds.append({"initial_grid": ig, "ground_truth": seed["ground_truth"]})
    return seeds


def mutate_params(rng, params, scale=0.10, mutation_rate=0.25):
    p = dict(params)
    for name, (lo, hi) in SEARCH_SPACE.items():
        if rng.random() < mutation_rate:
            current = p.get(name, (lo + hi) / 2)
            delta = (hi - lo) * scale * rng.normal()
            p[name] = float(np.clip(current + delta, lo, hi))
    return p


def random_near(rng, base, scale=0.3):
    """Random params near a base, with controlled spread."""
    p = dict(base)
    for name, (lo, hi) in SEARCH_SPACE.items():
        center = base.get(name, (lo + hi) / 2)
        spread = (hi - lo) * scale
        p[name] = float(np.clip(rng.normal(center, spread), lo, hi))
    return p


def optimize():
    cache = load_cache()
    all_seeds = extract_seeds(cache)
    print(f"Loaded {len(all_seeds)} seeds")
    rng = np.random.default_rng(123)
    start = time.time()

    # Baseline
    mc_coarse = 60
    mc_fine = 150

    v1_score = evaluate_params(V1_BEST, all_seeds, mc_runs=mc_coarse)
    print(f"V1 best score ({mc_coarse} MC): {v1_score:.2f}/100")

    best_params = dict(V1_BEST)
    best_score = v1_score
    top = [(best_score, dict(best_params))]

    # Phase 1: explore broadly around v1 best (200 candidates)
    print(f"\n── Phase 1: Broad exploration (200 candidates, {mc_coarse} MC) ──")
    for i in range(200):
        candidate = random_near(rng, V1_BEST, scale=0.25)
        score = evaluate_params(candidate, all_seeds, mc_runs=mc_coarse)
        top.append((score, dict(candidate)))
        top.sort(key=lambda x: x[0], reverse=True)
        top = top[:30]
        if score > best_score:
            best_score = score
            best_params = dict(candidate)
            save_best(best_params, best_score)
            print(f"  [{i+1}] New best: {best_score:.2f}/100 ({time.time()-start:.0f}s)")
        if (i + 1) % 50 == 0:
            print(f"  [{i+1}] Best: {best_score:.2f}/100 ({time.time()-start:.0f}s)")

    # Phase 2: fine mutations (500 candidates)
    print(f"\n── Phase 2: Fine mutations (500 candidates, {mc_coarse} MC) ──")
    for i in range(500):
        parent_idx = int(rng.integers(min(15, len(top))))
        parent = top[parent_idx][1]
        # Alternate between small and medium mutations
        scale = 0.05 if rng.random() < 0.6 else 0.12
        candidate = mutate_params(rng, parent, scale=scale, mutation_rate=0.3)
        score = evaluate_params(candidate, all_seeds, mc_runs=mc_coarse)
        top.append((score, dict(candidate)))
        top.sort(key=lambda x: x[0], reverse=True)
        top = top[:30]
        if score > best_score:
            best_score = score
            best_params = dict(candidate)
            save_best(best_params, best_score)
            print(f"  [{i+1}] New best: {best_score:.2f}/100 ({time.time()-start:.0f}s)")
        if (i + 1) % 100 == 0:
            print(f"  [{i+1}] Best: {best_score:.2f}/100 ({time.time()-start:.0f}s)")

    # Phase 3: single-param sweeps on best
    print(f"\n── Phase 3: Single-param sweeps ──")
    base = dict(top[0][1])
    for name, (lo, hi) in SEARCH_SPACE.items():
        current = base.get(name, (lo + hi) / 2)
        for factor in np.linspace(0.7, 1.3, 7):
            candidate = dict(base)
            candidate[name] = float(np.clip(current * factor, lo, hi))
            score = evaluate_params(candidate, all_seeds, mc_runs=mc_coarse)
            if score > best_score:
                best_score = score
                best_params = dict(candidate)
                base = dict(candidate)
                save_best(best_params, best_score)
                print(f"  {name}={candidate[name]:.4f}: {best_score:.2f}/100")

    # Phase 4: Fine evaluation of top 10
    print(f"\n── Phase 4: Fine evaluation (top 10, {mc_fine} MC) ──")
    fine_results = []
    for rank, (coarse_score, params) in enumerate(top[:10]):
        fine_score = evaluate_params(params, all_seeds, mc_runs=mc_fine)
        fine_results.append((fine_score, params))
        print(f"  Rank {rank+1}: coarse={coarse_score:.2f} → fine={fine_score:.2f}")

    fine_results.sort(key=lambda x: x[0], reverse=True)
    best_score, best_params = fine_results[0]
    save_best(best_params, best_score)

    elapsed = time.time() - start
    print(f"\n{'='*60}")
    print(f"V2 optimization complete in {elapsed:.0f}s")
    print(f"Best score: {best_score:.2f}/100 (v1 was {v1_score:.2f})")
    print(f"\nOptimized parameters:")
    for name in sorted(SEARCH_SPACE.keys()):
        val = best_params.get(name, "?")
        v1 = V1_BEST.get(name, "?")
        print(f"  {name:35s} = {val:8.4f}  (v1: {v1})")

    print(f"\nSaved to data/optimized_params_v2.json")


def save_best(params, score):
    with open("data/optimized_params_v2.json", "w") as f:
        json.dump({"params": params, "score": score}, f, indent=2)


if __name__ == "__main__":
    optimize()

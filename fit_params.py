#!/usr/bin/env python3
"""
Fast parameter fitting for sim_v5 from API observations.

Given 10 viewport observations (each showing the final state of ~225 cells),
estimate the hidden parameters (primarily base_death_rate) that best explain
the observed survival/expansion rates.

Strategy:
1. From observations, compute:
   - settlement survival rate (fraction of initial settlements still alive)
   - expansion rate (fraction of plains that became settlements)
   - port rate (fraction of coastal settlements that became ports)
2. Run sim_v5 at multiple parameter values (coarse grid)
3. Pick the params whose simulated rates best match observed rates
4. Optionally refine with finer grid

This runs BEFORE submitting predictions, using ~30s of compute.
"""

import numpy as np
from sim_v5 import simulate_one, DEFAULT_HIDDEN, W, H
from sim_v5 import OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN


def compute_rates_from_grid(initial_grid, final_grid):
    """Compute survival/expansion rates from initial and final grids."""
    n_settl = n_surv = n_plains = n_exp = n_coastal = n_ports = 0

    for y in range(H):
        for x in range(W):
            init = initial_grid[y][x]
            final = final_grid[y][x]

            if init in (SETTLEMENT, PORT):
                n_settl += 1
                if final in (SETTLEMENT, PORT):
                    n_surv += 1
            elif init in (PLAINS, EMPTY):
                n_plains += 1
                if final in (SETTLEMENT, PORT):
                    n_exp += 1

            if final == PORT:
                n_ports += 1

    return {
        "survival": n_surv / max(n_settl, 1),
        "expansion": n_exp / max(n_plains, 1),
        "n_settlements": n_settl,
        "n_alive": n_surv,
        "n_ports": n_ports,
    }


def compute_rates_from_observations(observations, initial_grid):
    """Compute rates from API viewport observations."""
    grid = np.array(initial_grid) if not isinstance(initial_grid, np.ndarray) else initial_grid
    n_settl = n_surv = n_plains = n_exp = 0

    def map_to_terrain(v):
        if v in (EMPTY, OCEAN, PLAINS):
            return "empty"
        elif v in (SETTLEMENT, PORT):
            return "settl"
        elif v == RUIN:
            return "ruin"
        elif v == FOREST:
            return "forest"
        return "other"

    for obs in observations:
        vx, vy = obs["vx"], obs["vy"]
        for dy, row in enumerate(obs["grid"]):
            for dx, cell in enumerate(row):
                y, x = vy + dy, vx + dx
                if y >= H or x >= W:
                    continue
                init = grid[y, x]
                final_type = map_to_terrain(cell)

                if init in (SETTLEMENT, PORT):
                    n_settl += 1
                    if final_type == "settl":
                        n_surv += 1
                elif init in (PLAINS, EMPTY):
                    n_plains += 1
                    if final_type == "settl":
                        n_exp += 1

    return {
        "survival": n_surv / max(n_settl, 1),
        "expansion": n_exp / max(n_plains, 1),
        "n_settlements": n_settl,
        "n_plains": n_plains,
    }


def simulate_rates(initial_grid, hidden_params, n_runs=20):
    """Run sim_v5 n_runs times and compute average rates."""
    all_surv = []
    all_exp = []

    for run in range(n_runs):
        rng = np.random.default_rng(run * 7919 + 13)
        final_grid = simulate_one(initial_grid, hidden_params, rng)
        rates = compute_rates_from_grid(initial_grid, final_grid)
        all_surv.append(rates["survival"])
        all_exp.append(rates["expansion"])

    return {
        "survival": np.mean(all_surv),
        "expansion": np.mean(all_exp),
    }


def fit_death_rate(initial_grid, observed_rates, n_runs_per_eval=20):
    """Find the base_death_rate that best matches observed rates.

    Uses a two-pass grid search: coarse then fine.
    """
    obs_surv = observed_rates["survival"]
    obs_exp = observed_rates["expansion"]

    # Coarse search
    best_score = float("inf")
    best_dr = 0.06

    for dr in [0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10, 0.12, 0.15, 0.20]:
        sim_rates = simulate_rates(initial_grid, {"base_death_rate": dr},
                                    n_runs=n_runs_per_eval)
        # Score: weighted distance (survival matters more than expansion)
        score = (3.0 * (sim_rates["survival"] - obs_surv) ** 2 +
                 1.0 * (sim_rates["expansion"] - obs_exp) ** 2)
        if score < best_score:
            best_score = score
            best_dr = dr

    # Fine search around best
    for dr in np.arange(max(0.01, best_dr - 0.02), best_dr + 0.02, 0.005):
        sim_rates = simulate_rates(initial_grid, {"base_death_rate": dr},
                                    n_runs=n_runs_per_eval)
        score = (3.0 * (sim_rates["survival"] - obs_surv) ** 2 +
                 1.0 * (sim_rates["expansion"] - obs_exp) ** 2)
        if score < best_score:
            best_score = score
            best_dr = dr

    return {"base_death_rate": round(best_dr, 4)}


def fit_params(initial_grid, observations, n_runs_per_eval=15):
    """Full parameter fitting from API observations.

    Returns dict of fitted hidden parameters for sim_v5.
    """
    obs_rates = compute_rates_from_observations(observations, initial_grid)

    print(f"    Observed rates: survival={obs_rates['survival']:.3f}, "
          f"expansion={obs_rates['expansion']:.3f}")

    # Fit death rate
    params = fit_death_rate(initial_grid, obs_rates, n_runs_per_eval)
    print(f"    Fitted: base_death_rate={params['base_death_rate']:.4f}")

    return params


if __name__ == "__main__":
    import json

    with open("data/ground_truth_cache.json") as f:
        cache = json.load(f)

    print("Parameter fitting test:\n")

    for rnd in cache["rounds"][:5]:
        rid = rnd["round_id"][:8]
        seed = rnd["seeds"][0]
        ig = seed["initial_grid"]
        if isinstance(ig, dict):
            ig = ig["grid"]
        gt = np.array(seed["ground_truth"])

        # Compute GT rates (what we'd observe with perfect observations)
        gt_surv = np.mean([gt[y, x, 1] + gt[y, x, 2]
                           for y in range(40) for x in range(40)
                           if ig[y][x] in (SETTLEMENT, PORT)])
        gt_exp = np.mean([gt[y, x, 1] + gt[y, x, 2]
                          for y in range(40) for x in range(40)
                          if ig[y][x] in (PLAINS, EMPTY)])

        obs_rates = {"survival": gt_surv, "expansion": gt_exp}
        params = fit_death_rate(ig, obs_rates, n_runs_per_eval=15)
        print(f"  {rid}: surv={gt_surv:.3f} exp={gt_exp:.3f} → dr={params['base_death_rate']:.4f}")

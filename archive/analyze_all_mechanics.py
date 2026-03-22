#!/usr/bin/env python3
"""
Comprehensive mechanics extraction from replay data.
Processes all replay runs and outputs fitted parameters for sim_v4.

Run on GCP VM: python3 analyze_all_mechanics.py > analysis_output.txt
"""

import json
import os
import numpy as np
from glob import glob
from collections import defaultdict

W, H = 40, 40
OCEAN, PLAINS, EMPTY = 10, 11, 0
SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN = 1, 2, 3, 4, 5

_DIRS8 = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]


def neighbors(x, y):
    for dy, dx in _DIRS8:
        nx, ny = x + dx, y + dy
        if 0 <= nx < W and 0 <= ny < H:
            yield nx, ny


def map_to_class(v):
    if v in (EMPTY, OCEAN, PLAINS):
        return 0
    return {SETTLEMENT: 1, PORT: 2, RUIN: 3, FOREST: 4, MOUNTAIN: 5}.get(v, 0)


def chebyshev_dist(x1, y1, x2, y2):
    return max(abs(x1 - x2), abs(y1 - y2))


def count_adj(x, y, grid, terrain_set):
    return sum(1 for nx, ny in neighbors(x, y) if grid[ny][nx] in terrain_set)


def load_runs(seed_dir, max_runs=500):
    runs = []
    for path in sorted(glob(os.path.join(seed_dir, "run_*.json")))[:max_runs]:
        with open(path) as f:
            runs.append(json.load(f))
    return runs


# ── Analysis 1: Phase ordering ──────────────────────────────────────────────

def analyze_phase_ordering(runs):
    """Check if RUIN ever persists between frames."""
    ruin_persists = 0
    ruin_total = 0

    for run in runs[:50]:  # sample
        for i in range(len(run["frames"]) - 1):
            g0 = run["frames"][i]["grid"]
            g1 = run["frames"][i + 1]["grid"]
            for y in range(H):
                for x in range(W):
                    if g0[y][x] == RUIN:
                        ruin_total += 1
                        if g1[y][x] == RUIN:
                            ruin_persists += 1

    return {"ruin_persists": ruin_persists, "ruin_total": ruin_total}


# ── Analysis 2: Death probability ────────────────────────────────────────────

def analyze_death(runs, initial_grid):
    """Extract death probability data for every settlement-year."""
    records = []

    for run in runs:
        for i in range(len(run["frames"]) - 1):
            f0 = run["frames"][i]
            f1 = run["frames"][i + 1]
            grid = f0["grid"]

            # Build settlement maps
            s1_map = {}
            for s in f1["settlements"]:
                s1_map[(s["x"], s["y"])] = s

            for s in f0["settlements"]:
                if not s["alive"]:
                    continue

                x, y = s["x"], s["y"]
                # Count enemies (different owner) within chebyshev distance 2
                n_enemies = 0
                n_friendly = 0
                for s2 in f0["settlements"]:
                    if not s2["alive"] or (s2["x"] == x and s2["y"] == y):
                        continue
                    d = chebyshev_dist(x, y, s2["x"], s2["y"])
                    if d <= 2:
                        if s2["owner_id"] != s["owner_id"]:
                            n_enemies += 1
                        else:
                            n_friendly += 1

                # Adjacent terrain
                adj_forest = count_adj(x, y, initial_grid, {FOREST})
                adj_plains = count_adj(x, y, initial_grid, {PLAINS, EMPTY})
                adj_ocean = count_adj(x, y, initial_grid, {OCEAN})
                adj_mountain = count_adj(x, y, initial_grid, {MOUNTAIN})

                # Did it die?
                next_s = s1_map.get((x, y))
                died = next_s is None or not next_s["alive"]

                records.append({
                    "food": s["food"],
                    "pop": s["population"],
                    "defense": s["defense"],
                    "wealth": s["wealth"],
                    "has_port": 1 if s["has_port"] else 0,
                    "n_enemies": n_enemies,
                    "n_friendly": n_friendly,
                    "adj_forest": adj_forest,
                    "adj_plains": adj_plains,
                    "adj_ocean": adj_ocean,
                    "year": i,
                    "died": 1 if died else 0,
                })

    return records


def fit_death_model(records):
    """Fit death probability model from extracted records."""
    data = np.array([(r["food"], r["pop"], r["defense"], r["wealth"],
                       r["n_enemies"], r["has_port"], r["died"])
                      for r in records])

    food = data[:, 0]
    pop = data[:, 1]
    defense = data[:, 2]
    wealth = data[:, 3]
    enemies = data[:, 4]
    has_port = data[:, 5]
    died = data[:, 6]

    overall_death_rate = died.mean()

    # Death rate by food bins
    food_bins = np.arange(0, 1.05, 0.05)
    death_by_food = []
    for lo, hi in zip(food_bins[:-1], food_bins[1:]):
        mask = (food >= lo) & (food < hi)
        if mask.sum() > 10:
            death_by_food.append({
                "food_lo": round(float(lo), 2),
                "food_hi": round(float(hi), 2),
                "death_rate": round(float(died[mask].mean()), 4),
                "n": int(mask.sum()),
            })

    # Death rate by enemy count
    death_by_enemies = []
    for ne in range(6):
        mask = enemies == ne
        if mask.sum() > 10:
            death_by_enemies.append({
                "n_enemies": ne,
                "death_rate": round(float(died[mask].mean()), 4),
                "n": int(mask.sum()),
            })

    # Death rate by population bins
    pop_bins = np.arange(0, 2.5, 0.2)
    death_by_pop = []
    for lo, hi in zip(pop_bins[:-1], pop_bins[1:]):
        mask = (pop >= lo) & (pop < hi)
        if mask.sum() > 10:
            death_by_pop.append({
                "pop_lo": round(float(lo), 2),
                "pop_hi": round(float(hi), 2),
                "death_rate": round(float(died[mask].mean()), 4),
                "n": int(mask.sum()),
            })

    # Death rate by defense bins
    def_bins = np.arange(0, 1.1, 0.1)
    death_by_defense = []
    for lo, hi in zip(def_bins[:-1], def_bins[1:]):
        mask = (defense >= lo) & (defense < hi)
        if mask.sum() > 10:
            death_by_defense.append({
                "def_lo": round(float(lo), 2),
                "def_hi": round(float(hi), 2),
                "death_rate": round(float(died[mask].mean()), 4),
                "n": int(mask.sum()),
            })

    # Simple logistic regression (manual gradient descent)
    # P(death) = sigmoid(b0 + b1*food + b2*pop + b3*defense + b4*enemies + b5*wealth)
    X = np.column_stack([np.ones(len(data)), food, pop, defense, enemies, wealth, has_port])
    y = died

    # Fit via iteratively reweighted least squares (simple version)
    beta = np.zeros(X.shape[1])
    for iteration in range(100):
        z = X @ beta
        p = 1 / (1 + np.exp(-np.clip(z, -20, 20)))
        w = p * (1 - p) + 1e-10
        gradient = X.T @ (y - p)
        hessian_diag = (X ** 2 * w[:, None]).sum(axis=0) + 1e-6
        beta += gradient / hessian_diag * 0.5  # damped Newton step

    z = X @ beta
    p = 1 / (1 + np.exp(-np.clip(z, -20, 20)))
    log_loss = -np.mean(y * np.log(p + 1e-10) + (1 - y) * np.log(1 - p + 1e-10))

    coefficients = {
        "intercept": round(float(beta[0]), 4),
        "food": round(float(beta[1]), 4),
        "pop": round(float(beta[2]), 4),
        "defense": round(float(beta[3]), 4),
        "enemies": round(float(beta[4]), 4),
        "wealth": round(float(beta[5]), 4),
        "has_port": round(float(beta[6]), 4),
        "log_loss": round(float(log_loss), 4),
    }

    return {
        "overall_death_rate": round(float(overall_death_rate), 4),
        "n_observations": len(records),
        "death_by_food": death_by_food,
        "death_by_enemies": death_by_enemies,
        "death_by_pop": death_by_pop,
        "death_by_defense": death_by_defense,
        "logistic_coefficients": coefficients,
    }


# ── Analysis 3: Food production ─────────────────────────────────────────────

def analyze_food(runs, initial_grid):
    """Extract food change data for surviving unconquered settlements."""
    records = []

    for run in runs:
        for i in range(len(run["frames"]) - 1):
            f0 = run["frames"][i]
            f1 = run["frames"][i + 1]

            s1_map = {}
            for s in f1["settlements"]:
                s1_map[(s["x"], s["y"])] = s

            for s in f0["settlements"]:
                if not s["alive"]:
                    continue
                x, y = s["x"], s["y"]
                next_s = s1_map.get((x, y))
                if next_s is None or not next_s["alive"]:
                    continue
                # Skip conquered (owner changed)
                if next_s["owner_id"] != s["owner_id"]:
                    continue

                adj_forest = count_adj(x, y, initial_grid, {FOREST})
                adj_plains = count_adj(x, y, initial_grid, {PLAINS, EMPTY})
                adj_ocean = count_adj(x, y, initial_grid, {OCEAN})

                # Count trade partners (other alive ports within dist 8)
                n_trade = 0
                if s["has_port"]:
                    for s2 in f0["settlements"]:
                        if not s2["alive"] or not s2["has_port"]:
                            continue
                        if s2["x"] == x and s2["y"] == y:
                            continue
                        if chebyshev_dist(x, y, s2["x"], s2["y"]) <= 8:
                            n_trade += 1

                food_delta = next_s["food"] - s["food"]

                records.append({
                    "food_before": s["food"],
                    "pop": s["population"],
                    "adj_forest": adj_forest,
                    "adj_plains": adj_plains,
                    "adj_ocean": adj_ocean,
                    "has_port": 1 if s["has_port"] else 0,
                    "n_trade": n_trade,
                    "food_delta": food_delta,
                    "year": i,
                })

    return records


def fit_food_model(records):
    """Fit food production formula via linear regression."""
    data = np.array([(r["adj_forest"], r["adj_plains"], r["pop"],
                       r["has_port"], r["n_trade"], r["food_delta"])
                      for r in records])

    X = np.column_stack([np.ones(len(data)), data[:, :5]])
    y = data[:, 5]

    # Least squares: beta = (X'X)^-1 X'y
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    residuals = y - X @ beta
    rmse = float(np.sqrt(np.mean(residuals ** 2)))

    return {
        "intercept": round(float(beta[0]), 6),
        "adj_forest": round(float(beta[1]), 6),
        "adj_plains": round(float(beta[2]), 6),
        "population": round(float(beta[3]), 6),
        "has_port": round(float(beta[4]), 6),
        "n_trade": round(float(beta[5]), 6),
        "rmse": round(rmse, 6),
        "n_observations": len(records),
        "residual_std": round(float(np.std(residuals)), 6),
        "residual_mean": round(float(np.mean(residuals)), 6),
    }


# ── Analysis 4: Population growth ────────────────────────────────────────────

def analyze_population(runs):
    """Extract population change data."""
    records = []

    for run in runs:
        for i in range(len(run["frames"]) - 1):
            f0 = run["frames"][i]
            f1 = run["frames"][i + 1]

            s1_map = {}
            for s in f1["settlements"]:
                s1_map[(s["x"], s["y"])] = s

            for s in f0["settlements"]:
                if not s["alive"]:
                    continue
                x, y = s["x"], s["y"]
                next_s = s1_map.get((x, y))
                if next_s is None or not next_s["alive"]:
                    continue
                if next_s["owner_id"] != s["owner_id"]:
                    continue

                pop_delta = next_s["population"] - s["population"]
                pop_ratio = next_s["population"] / s["population"] if s["population"] > 0.01 else 1.0

                records.append({
                    "food": s["food"],
                    "pop_before": s["population"],
                    "pop_delta": pop_delta,
                    "pop_ratio": pop_ratio,
                })

    return records


def fit_population_model(records):
    """Analyze population growth as function of food."""
    data = np.array([(r["food"], r["pop_before"], r["pop_ratio"]) for r in records])

    food = data[:, 0]
    pop_ratio = data[:, 2]

    # Bin by food
    food_bins = np.arange(0, 1.2, 0.1)
    growth_by_food = []
    for lo, hi in zip(food_bins[:-1], food_bins[1:]):
        mask = (food >= lo) & (food < hi)
        if mask.sum() > 10:
            growth_by_food.append({
                "food_lo": round(float(lo), 2),
                "food_hi": round(float(hi), 2),
                "mean_ratio": round(float(pop_ratio[mask].mean()), 5),
                "std_ratio": round(float(pop_ratio[mask].std()), 5),
                "n": int(mask.sum()),
            })

    return {
        "n_observations": len(records),
        "overall_mean_ratio": round(float(pop_ratio.mean()), 5),
        "growth_by_food": growth_by_food,
    }


# ── Analysis 5: Expansion ────────────────────────────────────────────────────

def analyze_expansion(runs, initial_grid):
    """Extract expansion event data."""
    records = []
    n_alive_years = 0

    for run in runs:
        for i in range(len(run["frames"]) - 1):
            f0 = run["frames"][i]
            f1 = run["frames"][i + 1]

            s0_pos = {(s["x"], s["y"]) for s in f0["settlements"] if s["alive"]}
            s1_map = {(s["x"], s["y"]): s for s in f1["settlements"] if s["alive"]}
            s0_map = {(s["x"], s["y"]): s for s in f0["settlements"] if s["alive"]}

            n_alive_years += len(s0_pos)

            new_positions = set(s1_map.keys()) - s0_pos

            for nx, ny in new_positions:
                new_s = s1_map[(nx, ny)]
                terrain_at = initial_grid[ny][nx]

                # Find closest parent (same owner in f0)
                best_dist = 999
                best_parent = None
                for px, py in s0_pos:
                    parent = s0_map.get((px, py))
                    if parent and parent["owner_id"] == new_s["owner_id"]:
                        d = chebyshev_dist(nx, ny, px, py)
                        if d < best_dist:
                            best_dist = d
                            best_parent = parent

                records.append({
                    "terrain": terrain_at,
                    "distance": best_dist,
                    "parent_food": best_parent["food"] if best_parent else -1,
                    "parent_pop": best_parent["population"] if best_parent else -1,
                    "parent_defense": best_parent["defense"] if best_parent else -1,
                    "child_pop": new_s["population"],
                    "child_food": new_s["food"],
                    "child_wealth": new_s["wealth"],
                    "child_defense": new_s["defense"],
                    "year": i,
                })

    expansion_rate = len(records) / max(n_alive_years, 1)

    # Terrain distribution
    terrain_counts = defaultdict(int)
    for r in records:
        terrain_counts[r["terrain"]] += 1

    # Distance distribution
    dist_counts = defaultdict(int)
    for r in records:
        dist_counts[r["distance"]] += 1

    # Child/parent ratios
    valid = [r for r in records if r["parent_food"] > 0]
    if valid:
        pop_ratios = [r["child_pop"] / r["parent_pop"] for r in valid if r["parent_pop"] > 0.01]
        food_ratios = [r["child_food"] / r["parent_food"] for r in valid if r["parent_food"] > 0.01]
    else:
        pop_ratios = []
        food_ratios = []

    return {
        "n_expansions": len(records),
        "n_alive_years": n_alive_years,
        "expansion_rate": round(expansion_rate, 5),
        "terrain_distribution": dict(terrain_counts),
        "distance_distribution": dict(dist_counts),
        "child_pop_ratio": round(float(np.mean(pop_ratios)), 4) if pop_ratios else None,
        "child_food_ratio": round(float(np.mean(food_ratios)), 4) if food_ratios else None,
        "parent_food_mean": round(float(np.mean([r["parent_food"] for r in valid])), 4) if valid else None,
        "parent_pop_mean": round(float(np.mean([r["parent_pop"] for r in valid])), 4) if valid else None,
        "child_pop_mean": round(float(np.mean([r["child_pop"] for r in records])), 4),
        "child_food_mean": round(float(np.mean([r["child_food"] for r in records])), 4),
        "child_defense_mean": round(float(np.mean([r["child_defense"] for r in records])), 4),
        "child_wealth_mean": round(float(np.mean([r["child_wealth"] for r in records])), 4),
    }


# ── Analysis 6: Conquest ─────────────────────────────────────────────────────

def analyze_conquest(runs):
    """Extract conquest event data."""
    records = []

    for run in runs:
        for i in range(len(run["frames"]) - 1):
            f0 = run["frames"][i]
            f1 = run["frames"][i + 1]

            s0_map = {(s["x"], s["y"]): s for s in f0["settlements"] if s["alive"]}
            s1_map = {(s["x"], s["y"]): s for s in f1["settlements"] if s["alive"]}

            for pos, s1 in s1_map.items():
                s0 = s0_map.get(pos)
                if s0 is None:
                    continue
                if s0["owner_id"] != s1["owner_id"]:
                    # Conquest happened
                    records.append({
                        "defense_before": s0["defense"],
                        "defense_after": s1["defense"],
                        "pop_before": s0["population"],
                        "pop_after": s1["population"],
                        "food_before": s0["food"],
                        "food_after": s1["food"],
                        "wealth_before": s0["wealth"],
                        "wealth_after": s1["wealth"],
                        "year": i,
                    })

    if not records:
        return {"n_conquests": 0}

    def_ratios = [r["defense_after"] / r["defense_before"] for r in records if r["defense_before"] > 0.01]
    pop_ratios = [r["pop_after"] / r["pop_before"] for r in records if r["pop_before"] > 0.01]

    return {
        "n_conquests": len(records),
        "defense_ratio": round(float(np.mean(def_ratios)), 4) if def_ratios else None,
        "defense_ratio_std": round(float(np.std(def_ratios)), 4) if def_ratios else None,
        "pop_ratio": round(float(np.mean(pop_ratios)), 4) if pop_ratios else None,
        "pop_ratio_std": round(float(np.std(pop_ratios)), 4) if pop_ratios else None,
    }


# ── Analysis 7: Defense growth ───────────────────────────────────────────────

def analyze_defense(runs):
    """Measure defense growth rate."""
    deltas = []

    for run in runs:
        for i in range(len(run["frames"]) - 1):
            f0 = run["frames"][i]
            f1 = run["frames"][i + 1]
            s1_map = {(s["x"], s["y"]): s for s in f1["settlements"] if s["alive"]}

            for s in f0["settlements"]:
                if not s["alive"]:
                    continue
                next_s = s1_map.get((s["x"], s["y"]))
                if next_s is None or not next_s["alive"]:
                    continue
                if next_s["owner_id"] != s["owner_id"]:
                    continue  # conquered
                deltas.append(next_s["defense"] - s["defense"])

    return {
        "mean_delta": round(float(np.mean(deltas)), 5),
        "std_delta": round(float(np.std(deltas)), 5),
        "n": len(deltas),
    }


# ── Analysis 8: Ruin conversion ──────────────────────────────────────────────

def analyze_ruin_conversion(runs):
    """Check what ruins become."""
    to_forest = 0
    to_plains = 0
    to_settlement = 0
    to_other = 0
    still_ruin = 0
    total = 0

    for run in runs[:50]:
        for i in range(len(run["frames"]) - 1):
            g0 = run["frames"][i]["grid"]
            g1 = run["frames"][i + 1]["grid"]

            for y in range(H):
                for x in range(W):
                    if g0[y][x] == RUIN:
                        total += 1
                        v = g1[y][x]
                        if v == FOREST:
                            to_forest += 1
                        elif v in (PLAINS, EMPTY):
                            to_plains += 1
                        elif v in (SETTLEMENT, PORT):
                            to_settlement += 1
                        elif v == RUIN:
                            still_ruin += 1
                        else:
                            to_other += 1

    return {
        "total": total,
        "to_forest": to_forest,
        "to_plains": to_plains,
        "to_settlement": to_settlement,
        "still_ruin": still_ruin,
        "to_other": to_other,
        "forest_fraction": round(to_forest / max(total, 1), 4),
        "plains_fraction": round(to_plains / max(total, 1), 4),
    }


# ── Analysis 9: Port development ─────────────────────────────────────────────

def analyze_ports(runs, initial_grid):
    """Track port development."""
    port_events = []
    coastal_years = 0

    for run in runs[:100]:
        for i in range(len(run["frames"]) - 1):
            f0 = run["frames"][i]
            f1 = run["frames"][i + 1]
            s1_map = {(s["x"], s["y"]): s for s in f1["settlements"]}

            for s in f0["settlements"]:
                if not s["alive"] or s["has_port"]:
                    continue
                x, y = s["x"], s["y"]
                is_coastal = count_adj(x, y, initial_grid, {OCEAN}) > 0
                if not is_coastal:
                    continue

                coastal_years += 1
                next_s = s1_map.get((x, y))
                if next_s and next_s["alive"] and next_s["has_port"]:
                    port_events.append({
                        "food": s["food"],
                        "pop": s["population"],
                        "wealth": s["wealth"],
                        "year": i,
                    })

    return {
        "n_port_events": len(port_events),
        "coastal_years": coastal_years,
        "port_rate": round(len(port_events) / max(coastal_years, 1), 5),
    }


# ── Analysis 10: Initial stats ───────────────────────────────────────────────

def analyze_initial_stats(runs):
    """Collect initial settlement statistics."""
    pops, foods, wealths, defenses = [], [], [], []

    for run in runs[:50]:
        for s in run["frames"][0]["settlements"]:
            pops.append(s["population"])
            foods.append(s["food"])
            wealths.append(s["wealth"])
            defenses.append(s["defense"])

    return {
        "population": {"mean": round(float(np.mean(pops)), 4), "std": round(float(np.std(pops)), 4),
                       "min": round(float(np.min(pops)), 4), "max": round(float(np.max(pops)), 4)},
        "food": {"mean": round(float(np.mean(foods)), 4), "std": round(float(np.std(foods)), 4),
                 "min": round(float(np.min(foods)), 4), "max": round(float(np.max(foods)), 4)},
        "wealth": {"mean": round(float(np.mean(wealths)), 4), "std": round(float(np.std(wealths)), 4),
                   "min": round(float(np.min(wealths)), 4), "max": round(float(np.max(wealths)), 4)},
        "defense": {"mean": round(float(np.mean(defenses)), 4), "std": round(float(np.std(defenses)), 4),
                    "min": round(float(np.min(defenses)), 4), "max": round(float(np.max(defenses)), 4)},
        "n_settlements": len(pops) // 50 if len(pops) > 0 else 0,
    }


# ── Main ─────────────────────────────────────────────────────────────────────

def analyze_seed(seed_dir, max_runs=100):
    """Run all analyses for one seed."""
    runs = load_runs(seed_dir, max_runs)
    if not runs:
        return None

    initial_grid = runs[0]["frames"][0]["grid"]
    round_prefix = os.path.basename(os.path.dirname(seed_dir))
    seed_idx = os.path.basename(seed_dir)

    print(f"  Analyzing {round_prefix}/{seed_idx} ({len(runs)} runs)...", flush=True)

    results = {
        "round": round_prefix,
        "seed": seed_idx,
        "n_runs": len(runs),
    }

    # Phase ordering (quick, run on subset)
    results["phase_ordering"] = analyze_phase_ordering(runs)

    # Death analysis
    death_records = analyze_death(runs, initial_grid)
    results["death"] = fit_death_model(death_records)

    # Food analysis
    food_records = analyze_food(runs, initial_grid)
    results["food"] = fit_food_model(food_records)

    # Population analysis
    pop_records = analyze_population(runs)
    results["population"] = fit_population_model(pop_records)

    # Expansion
    results["expansion"] = analyze_expansion(runs, initial_grid)

    # Conquest
    results["conquest"] = analyze_conquest(runs)

    # Defense
    results["defense"] = analyze_defense(runs)

    # Ruin conversion
    results["ruin_conversion"] = analyze_ruin_conversion(runs)

    # Port development
    results["port"] = analyze_ports(runs, initial_grid)

    # Initial stats
    results["initial_stats"] = analyze_initial_stats(runs)

    return results


def main():
    replay_root = "data/replays"

    all_results = []

    for round_dir in sorted(glob(os.path.join(replay_root, "*"))):
        if not os.path.isdir(round_dir):
            continue

        # Just analyze seed_0 per round (faster, representative)
        seed_dir = os.path.join(round_dir, "seed_0")
        if not os.path.isdir(seed_dir):
            continue

        result = analyze_seed(seed_dir, max_runs=100)
        if result:
            all_results.append(result)

    # Print summary
    print("\n" + "=" * 70)
    print("MECHANICS ANALYSIS SUMMARY")
    print("=" * 70)

    for r in all_results:
        print(f"\n{'='*60}")
        print(f"Round: {r['round']}/{r['seed']} ({r['n_runs']} runs)")
        print(f"{'='*60}")

        print(f"\n  Phase ordering: ruins persist={r['phase_ordering']['ruin_persists']}/{r['phase_ordering']['ruin_total']}")

        d = r["death"]
        print(f"\n  DEATH: overall_rate={d['overall_death_rate']} ({d['n_observations']} obs)")
        print(f"    By food: {json.dumps(d['death_by_food'][:6], indent=None)}")
        print(f"    By enemies: {json.dumps(d['death_by_enemies'], indent=None)}")
        print(f"    Logistic: {json.dumps(d['logistic_coefficients'], indent=None)}")

        f = r["food"]
        print(f"\n  FOOD: intercept={f['intercept']} forest={f['adj_forest']} plains={f['adj_plains']} pop={f['population']} rmse={f['rmse']}")
        print(f"    port={f['has_port']} trade={f['n_trade']}")

        p = r["population"]
        print(f"\n  POPULATION: mean_ratio={p['overall_mean_ratio']} ({p['n_observations']} obs)")
        print(f"    By food: {json.dumps(p['growth_by_food'][:5], indent=None)}")

        e = r["expansion"]
        print(f"\n  EXPANSION: rate={e['expansion_rate']} ({e['n_expansions']} events)")
        print(f"    terrain: {e['terrain_distribution']}")
        print(f"    distance: {e['distance_distribution']}")
        print(f"    child/parent pop ratio: {e['child_pop_ratio']}")
        print(f"    child/parent food ratio: {e['child_food_ratio']}")
        print(f"    child stats: pop={e['child_pop_mean']} food={e['child_food_mean']} def={e['child_defense_mean']} wealth={e['child_wealth_mean']}")

        c = r["conquest"]
        print(f"\n  CONQUEST: n={c['n_conquests']}")
        if c["n_conquests"] > 0:
            print(f"    defense_ratio={c['defense_ratio']}±{c['defense_ratio_std']}")
            print(f"    pop_ratio={c['pop_ratio']}±{c['pop_ratio_std']}")

        print(f"\n  DEFENSE: mean_delta={r['defense']['mean_delta']}±{r['defense']['std_delta']}")

        rc = r["ruin_conversion"]
        print(f"\n  RUIN CONVERSION: forest={rc['forest_fraction']} plains={rc['plains_fraction']} still_ruin={rc['still_ruin']}/{rc['total']}")

        print(f"\n  PORT: rate={r['port']['port_rate']} ({r['port']['n_port_events']}/{r['port']['coastal_years']})")

        ist = r["initial_stats"]
        print(f"\n  INITIAL STATS: pop={ist['population']} food={ist['food']} wealth={ist['wealth']} defense={ist['defense']}")

    # Save full results
    output_path = "data/mechanics_analysis.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nFull results saved to {output_path}")


if __name__ == "__main__":
    main()

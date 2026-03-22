#!/usr/bin/env python3
"""
Extract exact simulation mechanics from replay frame-by-frame data.

For each year transition (year N → year N+1), we can observe:
- Food changes per settlement → extract food_per_forest, food_per_plains, winter_loss
- New settlements appearing → extract expansion logic
- Settlements dying → extract collapse threshold
- Owner_id changes → extract conquest mechanics
- Defense changes → understand defense dynamics
"""

import json
import os
import numpy as np
from glob import glob
from collections import defaultdict

W, H = 40, 40
OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN = 10, 11, 0, 1, 2, 3, 4, 5


def load_replays(replay_dir):
    """Load all replay runs from a directory."""
    runs = []
    for path in sorted(glob(os.path.join(replay_dir, "run_*.json"))):
        with open(path) as f:
            runs.append(json.load(f))
    return runs


def count_adjacent(x, y, grid, terrain_set):
    """Count 8-neighbor cells matching terrain_set."""
    count = 0
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            if dx == 0 and dy == 0:
                continue
            nx, ny = x + dx, y + dy
            if 0 <= nx < W and 0 <= ny < H:
                if grid[ny][nx] in terrain_set:
                    count += 1
    return count


def analyze_food_production(runs):
    """Extract food production rates from year-over-year changes."""
    print("=" * 60)
    print("FOOD PRODUCTION ANALYSIS")
    print("=" * 60)

    # For each settlement that survived year N → N+1,
    # compute: food_gained = food[N+1] - food[N] + winter_loss
    # But we don't know winter_loss yet. So first look at food BEFORE winter.
    #
    # Actually, within one year: growth adds food, then conflict removes some,
    # then trade adds some, then winter removes some.
    # We only see the net change per year.
    #
    # Strategy: look at settlements with no raids (owner_id stable, no nearby enemies)
    # and estimate food_gain - winter_loss = net_food_change.
    # Then correlate with adjacent terrain.

    food_vs_forests = []  # (n_adj_forests, n_adj_plains, food_change, population)

    for run in runs:
        frames = run["frames"]
        for year in range(len(frames) - 1):
            grid = frames[year]["grid"]
            settl_now = {(s["x"], s["y"]): s for s in frames[year]["settlements"] if s["alive"]}
            settl_next = {(s["x"], s["y"]): s for s in frames[year + 1]["settlements"] if s["alive"]}

            for (x, y), s in settl_now.items():
                if (x, y) not in settl_next:
                    continue  # died
                s_next = settl_next[(x, y)]
                if s["owner_id"] != s_next["owner_id"]:
                    continue  # conquered, stats disrupted

                food_change = s_next["food"] - s["food"]
                n_forests = count_adjacent(x, y, grid, {FOREST})
                n_plains = count_adjacent(x, y, grid, {PLAINS, EMPTY})
                pop = s["population"]

                food_vs_forests.append((n_forests, n_plains, food_change, pop, year))

    # Analyze
    data = np.array(food_vs_forests)
    if len(data) == 0:
        print("  No data!")
        return

    forests = data[:, 0]
    plains = data[:, 1]
    food_change = data[:, 2]
    pop = data[:, 3]

    print(f"\n  Total observations: {len(data)}")
    print(f"\n  Food change by adjacent forest count:")
    for n_f in range(9):
        mask = forests == n_f
        if mask.sum() > 10:
            avg = food_change[mask].mean()
            std = food_change[mask].std()
            print(f"    {n_f} forests: avg_change={avg:.4f} ± {std:.4f}  (n={mask.sum()})")

    print(f"\n  Food change by adjacent plains count:")
    for n_p in range(9):
        mask = plains == n_p
        if mask.sum() > 10:
            avg = food_change[mask].mean()
            std = food_change[mask].std()
            print(f"    {n_p} plains: avg_change={avg:.4f} ± {std:.4f}  (n={mask.sum()})")

    # Linear regression: food_change = a * forests + b * plains + c
    from numpy.linalg import lstsq
    X = np.column_stack([forests, plains, np.ones(len(forests))])
    coeffs, residuals, _, _ = lstsq(X, food_change, rcond=None)
    print(f"\n  Linear regression: food_change = {coeffs[0]:.4f}*forests + {coeffs[1]:.4f}*plains + {coeffs[2]:.4f}")
    print(f"    food_per_forest ≈ {coeffs[0]:.4f}")
    print(f"    food_per_plains ≈ {coeffs[1]:.4f}")
    print(f"    base_change (winter?) ≈ {coeffs[2]:.4f}")

    # Add population to the regression
    X2 = np.column_stack([forests, plains, pop, np.ones(len(forests))])
    coeffs2, _, _, _ = lstsq(X2, food_change, rcond=None)
    print(f"\n  With population: food_change = {coeffs2[0]:.4f}*forests + {coeffs2[1]:.4f}*plains + {coeffs2[2]:.4f}*pop + {coeffs2[3]:.4f}")


def analyze_collapse(runs):
    """Extract collapse threshold from settlements that die."""
    print(f"\n{'='*60}")
    print("COLLAPSE ANALYSIS")
    print("=" * 60)

    # Track settlements that die: what were their stats just before death?
    pre_death_food = []
    pre_death_pop = []
    surviving_food = []

    for run in runs:
        frames = run["frames"]
        for year in range(len(frames) - 1):
            settl_now = {(s["x"], s["y"]): s for s in frames[year]["settlements"] if s["alive"]}
            settl_next = {(s["x"], s["y"]): s for s in frames[year + 1]["settlements"]}

            for (x, y), s in settl_now.items():
                if (x, y) in settl_next and settl_next[(x, y)]["alive"]:
                    surviving_food.append(s["food"])
                else:
                    # Died this year
                    pre_death_food.append(s["food"])
                    pre_death_pop.append(s["population"])

    if pre_death_food:
        print(f"\n  Deaths observed: {len(pre_death_food)}")
        print(f"  Pre-death food: mean={np.mean(pre_death_food):.4f}  "
              f"median={np.median(pre_death_food):.4f}  "
              f"min={np.min(pre_death_food):.4f}  max={np.max(pre_death_food):.4f}")
        print(f"  Pre-death pop:  mean={np.mean(pre_death_pop):.4f}  "
              f"median={np.median(pre_death_pop):.4f}")
        print(f"\n  Food distribution of dying settlements:")
        for threshold in [0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]:
            n_below = sum(1 for f in pre_death_food if f <= threshold)
            print(f"    food ≤ {threshold:.1f}: {n_below}/{len(pre_death_food)} "
                  f"({n_below/len(pre_death_food)*100:.1f}%)")

    if surviving_food:
        print(f"\n  Surviving settlements food: mean={np.mean(surviving_food):.4f}  "
              f"min={np.min(surviving_food):.4f}")


def analyze_expansion(runs):
    """Extract expansion logic: where do new settlements appear?"""
    print(f"\n{'='*60}")
    print("EXPANSION ANALYSIS")
    print("=" * 60)

    expansions = []  # (new_x, new_y, parent_x, parent_y, parent_food, terrain_at_site, adj_forests, year)

    for run in runs:
        frames = run["frames"]
        for year in range(len(frames) - 1):
            grid = frames[year]["grid"]
            settl_now = {(s["x"], s["y"]): s for s in frames[year]["settlements"] if s["alive"]}
            settl_next = {(s["x"], s["y"]): s for s in frames[year + 1]["settlements"] if s["alive"]}

            # Find new settlements
            for (x, y), s_new in settl_next.items():
                if (x, y) in settl_now:
                    continue  # already existed

                # Find likely parent: nearest settlement in previous frame with same owner
                parent = None
                min_dist = 999
                for (px, py), ps in settl_now.items():
                    if ps["owner_id"] == s_new["owner_id"]:
                        dist = abs(x - px) + abs(y - py)
                        if dist < min_dist:
                            min_dist = dist
                            parent = ps

                terrain = grid[y][x]
                n_forests = count_adjacent(x, y, grid, {FOREST})
                n_plains = count_adjacent(x, y, grid, {PLAINS, EMPTY})

                expansions.append({
                    "x": x, "y": y,
                    "terrain": terrain,
                    "adj_forests": n_forests,
                    "adj_plains": n_plains,
                    "parent_dist": min_dist,
                    "parent_food": parent["food"] if parent else None,
                    "parent_pop": parent["population"] if parent else None,
                    "year": year,
                })

    print(f"\n  Total expansion events: {len(expansions)}")

    if expansions:
        # Terrain at expansion site
        terrain_counts = defaultdict(int)
        for e in expansions:
            terrain_counts[e["terrain"]] += 1
        names = {PLAINS: "Plains", EMPTY: "Empty", FOREST: "Forest", SETTLEMENT: "Settlement",
                 PORT: "Port", RUIN: "Ruin", OCEAN: "Ocean", MOUNTAIN: "Mountain"}
        print(f"\n  Terrain at expansion site:")
        for t, count in sorted(terrain_counts.items(), key=lambda x: -x[1]):
            print(f"    {names.get(t, str(t)):12s}: {count} ({count/len(expansions)*100:.1f}%)")

        # Distance to parent
        dists = [e["parent_dist"] for e in expansions if e["parent_dist"] < 100]
        print(f"\n  Distance to parent settlement:")
        for d in range(1, 8):
            n = sum(1 for dd in dists if dd == d)
            print(f"    dist={d}: {n} ({n/len(dists)*100:.1f}%)")

        # Parent food at expansion time
        parent_foods = [e["parent_food"] for e in expansions if e["parent_food"] is not None]
        if parent_foods:
            print(f"\n  Parent food at expansion: mean={np.mean(parent_foods):.4f}  "
                  f"min={np.min(parent_foods):.4f}  median={np.median(parent_foods):.4f}")

        # Adjacent forests at expansion site
        adj_f = [e["adj_forests"] for e in expansions]
        print(f"\n  Adjacent forests at expansion site: mean={np.mean(adj_f):.2f}")

        # Expansion rate by year
        print(f"\n  Expansions by year:")
        year_counts = defaultdict(int)
        for e in expansions:
            year_counts[e["year"]] += 1
        for y in range(0, 50, 5):
            total = sum(year_counts[yy] for yy in range(y, y+5))
            print(f"    Years {y}-{y+4}: {total}")


def analyze_conquest(runs):
    """Extract conquest mechanics from owner_id changes."""
    print(f"\n{'='*60}")
    print("CONQUEST ANALYSIS")
    print("=" * 60)

    conquests = []

    for run in runs:
        frames = run["frames"]
        for year in range(len(frames) - 1):
            settl_now = {(s["x"], s["y"]): s for s in frames[year]["settlements"] if s["alive"]}
            settl_next = {(s["x"], s["y"]): s for s in frames[year + 1]["settlements"] if s["alive"]}

            for (x, y), s in settl_now.items():
                if (x, y) not in settl_next:
                    continue
                s_next = settl_next[(x, y)]
                if s["owner_id"] != s_next["owner_id"]:
                    conquests.append({
                        "x": x, "y": y,
                        "old_owner": s["owner_id"],
                        "new_owner": s_next["owner_id"],
                        "food_before": s["food"],
                        "food_after": s_next["food"],
                        "defense_before": s["defense"],
                        "defense_after": s_next["defense"],
                        "pop_before": s["population"],
                        "pop_after": s_next["population"],
                        "year": year,
                    })

    print(f"\n  Total conquest events: {len(conquests)}")

    if conquests:
        print(f"\n  Defense before conquest: mean={np.mean([c['defense_before'] for c in conquests]):.4f}")
        print(f"  Defense after conquest:  mean={np.mean([c['defense_after'] for c in conquests]):.4f}")
        print(f"  Food before conquest:    mean={np.mean([c['food_before'] for c in conquests]):.4f}")
        print(f"  Food after conquest:     mean={np.mean([c['food_after'] for c in conquests]):.4f}")
        print(f"  Pop before conquest:     mean={np.mean([c['pop_before'] for c in conquests]):.4f}")
        print(f"  Pop after conquest:      mean={np.mean([c['pop_after'] for c in conquests]):.4f}")

        # Conquest by year
        print(f"\n  Conquests by year:")
        year_counts = defaultdict(int)
        for c in conquests:
            year_counts[c["year"]] += 1
        for y in range(0, 50, 5):
            total = sum(year_counts[yy] for yy in range(y, y+5))
            print(f"    Years {y}-{y+4}: {total}")


def analyze_defense(runs):
    """Understand defense dynamics."""
    print(f"\n{'='*60}")
    print("DEFENSE ANALYSIS")
    print("=" * 60)

    defense_changes = []

    for run in runs:
        frames = run["frames"]
        for year in range(min(10, len(frames) - 1)):  # first 10 years
            settl_now = {(s["x"], s["y"]): s for s in frames[year]["settlements"] if s["alive"]}
            settl_next = {(s["x"], s["y"]): s for s in frames[year + 1]["settlements"] if s["alive"]}

            for (x, y), s in settl_now.items():
                if (x, y) in settl_next and s["owner_id"] == settl_next[(x, y)]["owner_id"]:
                    defense_changes.append({
                        "before": s["defense"],
                        "after": settl_next[(x, y)]["defense"],
                        "pop": s["population"],
                        "food": s["food"],
                        "year": year,
                    })

    if defense_changes:
        changes = [d["after"] - d["before"] for d in defense_changes]
        print(f"\n  Defense change per year (first 10 years):")
        print(f"    mean={np.mean(changes):.6f}  std={np.std(changes):.6f}")
        print(f"    min={np.min(changes):.6f}  max={np.max(changes):.6f}")
        print(f"    Fraction unchanged: {sum(1 for c in changes if abs(c) < 0.001)/len(changes)*100:.1f}%")

        # Check if defense correlates with anything
        befores = [d["before"] for d in defense_changes]
        pops = [d["pop"] for d in defense_changes]
        print(f"\n  Defense value distribution:")
        print(f"    mean={np.mean(befores):.4f}  min={np.min(befores):.4f}  max={np.max(befores):.4f}")


def main():
    # Use all available replay data
    all_runs = []
    for replay_dir in sorted(glob("data/replays/*/seed_*")):
        runs = load_replays(replay_dir)
        round_prefix = os.path.basename(os.path.dirname(replay_dir))
        seed = os.path.basename(replay_dir)
        print(f"Loaded {round_prefix}/{seed}: {len(runs)} runs")
        all_runs.extend(runs)

    print(f"\nTotal runs: {len(all_runs)}")
    print(f"Total frames: {len(all_runs) * 51}")

    analyze_food_production(all_runs)
    analyze_collapse(all_runs)
    analyze_expansion(all_runs)
    analyze_conquest(all_runs)
    analyze_defense(all_runs)


if __name__ == "__main__":
    main()

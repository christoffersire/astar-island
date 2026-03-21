#!/usr/bin/env python3
"""
Validate each simulator phase independently against replay data.

For each year transition in replay data:
- Record the exact state before and after
- Compare what our simulator would do vs what actually happened
- Identify which phases are wrong and by how much

Start with the most impactful: death/survival, expansion, food dynamics.
"""

import json
import numpy as np
from glob import glob
from collections import defaultdict

W, H = 40, 40
OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN = 10, 11, 0, 1, 2, 3, 4, 5


def load_replays(replay_dir, max_runs=50):
    runs = []
    for path in sorted(glob(f"{replay_dir}/run_*.json"))[:max_runs]:
        with open(path) as f:
            runs.append(json.load(f))
    return runs


def count_adj(x, y, grid, codes):
    n = 0
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            if dx == 0 and dy == 0: continue
            nx, ny = x+dx, y+dy
            if 0 <= nx < W and 0 <= ny < H and grid[ny][nx] in codes:
                n += 1
    return n


def analyze_one_year_transition(frame_before, frame_after):
    """Analyze what changed between two consecutive frames."""
    grid_before = frame_before["grid"]
    grid_after = frame_after["grid"]

    settl_before = {(s["x"], s["y"]): s for s in frame_before["settlements"] if s["alive"]}
    settl_after = {(s["x"], s["y"]): s for s in frame_after["settlements"] if s["alive"]}

    events = {
        "deaths": [],       # settlements that died
        "expansions": [],   # new settlements that appeared
        "food_changes": [], # food deltas for surviving settlements
        "conquests": [],    # owner_id changes
        "terrain_changes": [], # non-settlement terrain changes
    }

    # Deaths: alive before, not alive after
    for (x, y), s in settl_before.items():
        if (x, y) not in settl_after:
            n_forests = count_adj(x, y, grid_before, {FOREST})
            n_enemies = 0
            for (ex, ey), es in settl_before.items():
                if es["owner_id"] != s["owner_id"] and max(abs(x-ex), abs(y-ey)) <= 2:
                    n_enemies += 1

            became = grid_after[y][x]
            events["deaths"].append({
                "x": x, "y": y,
                "food": s["food"], "pop": s["population"],
                "defense": s["defense"], "wealth": s["wealth"],
                "n_forests": n_forests, "n_enemies": n_enemies,
                "became": became,
            })

    # Expansions: alive after, not before
    for (x, y), s in settl_after.items():
        if (x, y) not in settl_before:
            # Find parent (nearest same-owner settlement from before)
            parent = None
            min_dist = 999
            for (px, py), ps in settl_before.items():
                if ps["owner_id"] == s["owner_id"]:
                    d = max(abs(x-px), abs(y-py))
                    if d < min_dist:
                        min_dist = d
                        parent = ps

            events["expansions"].append({
                "x": x, "y": y,
                "terrain_was": grid_before[y][x],
                "parent_dist": min_dist,
                "parent_food": parent["food"] if parent else None,
                "parent_pop": parent["population"] if parent else None,
                "n_forests": count_adj(x, y, grid_before, {FOREST}),
            })

    # Food changes for surviving settlements
    for (x, y), s in settl_before.items():
        if (x, y) in settl_after:
            s_after = settl_after[(x, y)]
            if s["owner_id"] == s_after["owner_id"]:  # not conquered
                n_forests = count_adj(x, y, grid_before, {FOREST})
                n_plains = count_adj(x, y, grid_before, {PLAINS, EMPTY})
                events["food_changes"].append({
                    "food_before": s["food"],
                    "food_after": s_after["food"],
                    "pop_before": s["population"],
                    "pop_after": s_after["population"],
                    "defense_before": s["defense"],
                    "defense_after": s_after["defense"],
                    "n_forests": n_forests,
                    "n_plains": n_plains,
                    "has_port": s["has_port"],
                })

    # Conquests
    for (x, y), s in settl_before.items():
        if (x, y) in settl_after:
            s_after = settl_after[(x, y)]
            if s["owner_id"] != s_after["owner_id"]:
                events["conquests"].append({
                    "food_before": s["food"], "food_after": s_after["food"],
                    "pop_before": s["population"], "pop_after": s_after["population"],
                    "defense_before": s["defense"], "defense_after": s_after["defense"],
                })

    return events


def main():
    # Load replays from different rounds
    round_dirs = {
        "R1 (surv 0.42)": "data/replays/71451d74/seed_0",
        "R3 (collapse)": "data/replays/f1dac9a9/seed_0",
        "R5 (surv 0.33)": "data/replays/fd3c92ff/seed_0",
    }

    all_events = defaultdict(list)
    per_round_events = {}

    for label, replay_dir in round_dirs.items():
        runs = load_replays(replay_dir, max_runs=30)
        if not runs:
            print(f"{label}: no data")
            continue

        round_events = defaultdict(list)
        for run in runs:
            frames = run["frames"]
            for year in range(len(frames) - 1):
                events = analyze_one_year_transition(frames[year], frames[year + 1])
                for k, v in events.items():
                    all_events[k].extend(v)
                    round_events[k].extend(v)

        per_round_events[label] = round_events

    # ═══════════════════════════════════════════════════════
    # PHASE 1: DEATH MECHANICS
    # ═══════════════════════════════════════════════════════
    print("=" * 70)
    print("DEATH MECHANICS")
    print("=" * 70)

    for label, events in per_round_events.items():
        deaths = events["deaths"]
        food_changes = events["food_changes"]
        total_alive = len(food_changes) + len(deaths)

        print(f"\n  {label}: {len(deaths)} deaths / {total_alive} alive ({len(deaths)/max(total_alive,1)*100:.1f}%)")

        if not deaths:
            continue

        # What do dead settlements become?
        became = defaultdict(int)
        names = {PLAINS: "Plains", EMPTY: "Empty", RUIN: "Ruin", FOREST: "Forest",
                 SETTLEMENT: "Settl", PORT: "Port", OCEAN: "Ocean"}
        for d in deaths:
            became[d["became"]] += 1
        print(f"    Became: {', '.join(f'{names.get(t,t)}={n}({n/len(deaths)*100:.0f}%)' for t, n in sorted(became.items(), key=lambda x: -x[1]))}")

        # Death probability by food level
        print(f"    Death rate by food:")
        for lo, hi in [(0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]:
            n_dead = sum(1 for d in deaths if lo <= d["food"] < hi)
            n_alive = sum(1 for f in food_changes if lo <= f["food_before"] < hi)
            total = n_dead + n_alive
            rate = n_dead / max(total, 1)
            print(f"      food [{lo:.1f}-{hi:.1f}): {rate:.4f} ({n_dead}/{total})")

        # Death rate by enemy count
        print(f"    Death rate by enemies:")
        for ne in range(4):
            n_dead = sum(1 for d in deaths if d["n_enemies"] == ne)
            n_alive = sum(1 for f in food_changes if True)  # approximate
            # Need proper alive count by enemies... use death list ratio
            print(f"      {ne} enemies: {n_dead} deaths")

    # ═══════════════════════════════════════════════════════
    # PHASE 2: FOOD DYNAMICS
    # ═══════════════════════════════════════════════════════
    print(f"\n\n{'='*70}")
    print("FOOD DYNAMICS (surviving settlements only)")
    print("=" * 70)

    for label, events in per_round_events.items():
        fc = events["food_changes"]
        if not fc:
            continue

        foods_before = [f["food_before"] for f in fc]
        foods_after = [f["food_after"] for f in fc]
        changes = [f["food_after"] - f["food_before"] for f in fc]

        print(f"\n  {label}: {len(fc)} observations")
        print(f"    Food before: mean={np.mean(foods_before):.4f} median={np.median(foods_before):.4f}")
        print(f"    Food after:  mean={np.mean(foods_after):.4f} median={np.median(foods_after):.4f}")
        print(f"    Change:      mean={np.mean(changes):.4f} std={np.std(changes):.4f}")

        # Food change by forest count
        print(f"    Food change by adjacent forests:")
        for nf in range(6):
            subset = [f for f in fc if f["n_forests"] == nf]
            if len(subset) > 20:
                avg = np.mean([f["food_after"] - f["food_before"] for f in subset])
                print(f"      {nf} forests: {avg:+.4f} (n={len(subset)})")

    # ═══════════════════════════════════════════════════════
    # PHASE 3: EXPANSION
    # ═══════════════════════════════════════════════════════
    print(f"\n\n{'='*70}")
    print("EXPANSION MECHANICS")
    print("=" * 70)

    for label, events in per_round_events.items():
        exp = events["expansions"]
        fc = events["food_changes"]

        if not exp:
            print(f"\n  {label}: 0 expansions")
            continue

        n_alive = len(fc) + len(events["deaths"])
        rate = len(exp) / max(n_alive, 1)

        print(f"\n  {label}: {len(exp)} expansions ({rate:.4f} per settlement per year)")

        # Terrain expanded onto
        terrain_counts = defaultdict(int)
        for e in exp:
            terrain_counts[e["terrain_was"]] += 1
        names = {PLAINS: "Plains", EMPTY: "Empty", RUIN: "Ruin", FOREST: "Forest"}
        print(f"    Terrain: {', '.join(f'{names.get(t,t)}={n}({n/len(exp)*100:.0f}%)' for t, n in sorted(terrain_counts.items(), key=lambda x: -x[1]))}")

        # Distance to parent
        dists = [e["parent_dist"] for e in exp if e["parent_dist"] < 20]
        if dists:
            print(f"    Distance to parent:")
            for d in range(1, 6):
                n = sum(1 for dd in dists if dd == d)
                print(f"      dist={d}: {n} ({n/len(dists)*100:.1f}%)")

        # Parent food at expansion
        parent_foods = [e["parent_food"] for e in exp if e["parent_food"] is not None]
        if parent_foods:
            print(f"    Parent food: mean={np.mean(parent_foods):.4f} min={np.min(parent_foods):.4f}")

    # ═══════════════════════════════════════════════════════
    # PHASE 4: CONQUEST
    # ═══════════════════════════════════════════════════════
    print(f"\n\n{'='*70}")
    print("CONQUEST MECHANICS")
    print("=" * 70)

    for label, events in per_round_events.items():
        con = events["conquests"]
        print(f"\n  {label}: {len(con)} conquests")
        if con:
            print(f"    Defense before: {np.mean([c['defense_before'] for c in con]):.4f}")
            print(f"    Defense after:  {np.mean([c['defense_after'] for c in con]):.4f}")
            print(f"    Pop before:     {np.mean([c['pop_before'] for c in con]):.4f}")
            print(f"    Pop after:      {np.mean([c['pop_after'] for c in con]):.4f}")

    # ═══════════════════════════════════════════════════════
    # KEY DIFFERENCES BETWEEN ROUNDS
    # ═══════════════════════════════════════════════════════
    print(f"\n\n{'='*70}")
    print("WHAT DIFFERS BETWEEN ROUNDS? (hidden parameter candidates)")
    print("=" * 70)

    for label, events in per_round_events.items():
        fc = events["food_changes"]
        deaths = events["deaths"]
        exp = events["expansions"]
        total = len(fc) + len(deaths)

        death_rate = len(deaths) / max(total, 1)
        exp_rate = len(exp) / max(total, 1)
        avg_food_change = np.mean([f["food_after"] - f["food_before"] for f in fc]) if fc else 0

        # Death rate at high food (base death rate)
        high_food_deaths = sum(1 for d in deaths if d["food"] > 0.7)
        high_food_alive = sum(1 for f in fc if f["food_before"] > 0.7)
        base_death = high_food_deaths / max(high_food_deaths + high_food_alive, 1)

        print(f"\n  {label}:")
        print(f"    Overall death rate: {death_rate:.4f}")
        print(f"    Base death rate (food>0.7): {base_death:.4f}")
        print(f"    Expansion rate: {exp_rate:.4f}")
        print(f"    Avg food change: {avg_food_change:+.4f}")


if __name__ == "__main__":
    main()

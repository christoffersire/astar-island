#!/usr/bin/env python3
"""Extract the exact death probability as a function of food, population,
and other stats from replay data. Also extract per-round differences."""

import json, numpy as np
from glob import glob
from collections import defaultdict

W, H = 40, 40

def load_replays(replay_dir):
    runs = []
    for path in sorted(glob(f"{replay_dir}/run_*.json")):
        with open(path) as f:
            runs.append(json.load(f))
    return runs


def analyze_death_and_survival(runs, label):
    """Track every settlement year-over-year: did it die or survive?"""
    # Collect (food, pop, defense, n_adj_enemies, died?) tuples
    observations = []

    for run in runs:
        frames = run["frames"]
        for year in range(len(frames) - 1):
            grid = frames[year]["grid"]
            now = {(s["x"], s["y"]): s for s in frames[year]["settlements"] if s["alive"]}
            nxt = {(s["x"], s["y"]): s for s in frames[year + 1]["settlements"]}

            for (x, y), s in now.items():
                survived = (x, y) in nxt and nxt[(x, y)]["alive"]

                # Count adjacent enemies
                n_enemies = 0
                for dy in range(-2, 3):
                    for dx in range(-2, 3):
                        if dx == 0 and dy == 0: continue
                        nx, ny = x+dx, y+dy
                        if (nx, ny) in now and now[(nx, ny)]["owner_id"] != s["owner_id"]:
                            n_enemies += 1

                observations.append({
                    "food": s["food"],
                    "pop": s["population"],
                    "defense": s["defense"],
                    "wealth": s["wealth"],
                    "n_enemies": n_enemies,
                    "year": year,
                    "died": not survived,
                })

    data = observations
    total = len(data)
    deaths = sum(1 for d in data if d["died"])
    print(f"\n  {label}: {total} observations, {deaths} deaths ({deaths/total*100:.1f}%)")

    # Death rate by food bucket
    print(f"\n  Death rate by food level:")
    food_buckets = [(0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5),
                    (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)]
    for lo, hi in food_buckets:
        bucket = [d for d in data if lo <= d["food"] < hi]
        if bucket:
            rate = sum(1 for d in bucket if d["died"]) / len(bucket)
            print(f"    food [{lo:.1f}-{hi:.1f}): {rate:.4f} death rate  (n={len(bucket)})")

    # Death rate by population
    print(f"\n  Death rate by population:")
    for lo, hi in [(0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 5.0), (5.0, 100)]:
        bucket = [d for d in data if lo <= d["pop"] < hi]
        if bucket:
            rate = sum(1 for d in bucket if d["died"]) / len(bucket)
            print(f"    pop [{lo:.1f}-{hi:.1f}): {rate:.4f}  (n={len(bucket)})")

    # Death rate by year
    print(f"\n  Death rate by year:")
    for y_start in range(0, 50, 10):
        bucket = [d for d in data if y_start <= d["year"] < y_start + 10]
        if bucket:
            rate = sum(1 for d in bucket if d["died"]) / len(bucket)
            print(f"    years {y_start}-{y_start+9}: {rate:.4f}  (n={len(bucket)})")

    # Death rate by nearby enemies
    print(f"\n  Death rate by nearby enemies:")
    for ne in range(5):
        bucket = [d for d in data if d["n_enemies"] == ne]
        if bucket:
            rate = sum(1 for d in bucket if d["died"]) / len(bucket)
            print(f"    {ne} enemies: {rate:.4f}  (n={len(bucket)})")

    return data


def main():
    print("=" * 60)
    print("DEATH PROBABILITY EXTRACTION")
    print("=" * 60)

    # Analyze each round separately to see regime differences
    round_labels = {
        "71451d74": "R1 (survival 0.42)",
        "f1dac9a9": "R3 (collapse 0.02)",
        "fd3c92ff": "R5 (intermediate 0.33)",
        "ae78003a": "R6 (survival 0.44)",
    }

    for round_prefix, label in round_labels.items():
        replay_dir = f"data/replays/{round_prefix}/seed_0"
        runs = load_replays(replay_dir)
        if not runs:
            print(f"\n  {label}: no data")
            continue
        analyze_death_and_survival(runs, label)

    # Compare expansion rates per round
    print(f"\n\n{'='*60}")
    print("EXPANSION RATE PER ROUND")
    print("=" * 60)

    for round_prefix, label in round_labels.items():
        replay_dir = f"data/replays/{round_prefix}/seed_0"
        runs = load_replays(replay_dir)
        if not runs:
            continue
        total_expansions = 0
        total_settlement_years = 0
        for run in runs:
            frames = run["frames"]
            for year in range(len(frames) - 1):
                now = {(s["x"], s["y"]) for s in frames[year]["settlements"] if s["alive"]}
                nxt = {(s["x"], s["y"]) for s in frames[year+1]["settlements"] if s["alive"]}
                new = nxt - now
                total_expansions += len(new)
                total_settlement_years += len(now)
        rate = total_expansions / max(total_settlement_years, 1)
        print(f"  {label}: expansion rate = {rate:.4f} per settlement per year")


if __name__ == "__main__":
    main()

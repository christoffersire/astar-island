#!/usr/bin/env python3
"""
Build replay database from harvested replay files.
Works with whatever data is available — more data = better tensors.

Output: data/replay_db.json containing per-seed entries with:
- initial_grid
- replay_tensor (40x40x6 probability distribution from N runs)
- n_runs (how many replays were aggregated)
- regime_stats (settlement survival, expansion, etc.)
- round_id, seed_index
"""

import json
import os
import numpy as np
from glob import glob
from collections import defaultdict

W, H = 40, 40
NUM_CLASSES = 6
MIN_PROB = 0.01

OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN = 10, 11, 0, 1, 2, 3, 4, 5


def map_to_class(v):
    if v in (EMPTY, OCEAN, PLAINS):
        return 0
    return {SETTLEMENT: 1, PORT: 2, RUIN: 3, FOREST: 4, MOUNTAIN: 5}.get(v, 0)


def process_seed(replay_dir):
    """Process all replay runs for one seed into a probability tensor."""
    runs = sorted(glob(os.path.join(replay_dir, "run_*.json")))
    if not runs:
        return None

    counts = np.zeros((H, W, NUM_CLASSES), dtype=np.float64)
    initial_grid = None

    # Track regime stats from settlement data in final frames
    survival_counts = []
    expansion_counts = []
    total_settlements_initial = 0

    for path in runs:
        with open(path) as f:
            data = json.load(f)

        frame0 = data["frames"][0]
        frame50 = data["frames"][-1]

        if initial_grid is None:
            initial_grid = frame0["grid"]
            # Count initial settlements
            for y in range(H):
                for x in range(W):
                    if initial_grid[y][x] in (SETTLEMENT, PORT):
                        total_settlements_initial += 1

        # Tally final terrain classes
        final_grid = frame50["grid"]
        for y in range(H):
            for x in range(W):
                counts[y, x, map_to_class(final_grid[y][x])] += 1

        # Settlement survival: how many initial positions still have settlements?
        n_survived = 0
        n_expanded = 0
        final_settl_positions = set()
        for s in frame50.get("settlements", []):
            if s["alive"]:
                final_settl_positions.add((s["x"], s["y"]))

        for y in range(H):
            for x in range(W):
                if initial_grid[y][x] in (SETTLEMENT, PORT):
                    if (x, y) in final_settl_positions:
                        n_survived += 1

        n_expanded = len(final_settl_positions) - n_survived
        survival_counts.append(n_survived)
        expansion_counts.append(n_expanded)

    n_runs = len(runs)

    # Build probability tensor
    total = counts.sum(axis=-1, keepdims=True)
    tensor = np.where(total > 0, counts / total, 1.0 / NUM_CLASSES)
    tensor = np.maximum(tensor, MIN_PROB)
    tensor /= tensor.sum(axis=-1, keepdims=True)

    # Regime stats
    regime_stats = {
        "survival_rate": np.mean(survival_counts) / max(total_settlements_initial, 1),
        "expansion_mean": np.mean(expansion_counts),
        "total_initial": total_settlements_initial,
    }

    return {
        "initial_grid": initial_grid,
        "replay_tensor": tensor.tolist(),
        "n_runs": n_runs,
        "regime_stats": regime_stats,
    }


def build_db(replay_root="data/replays"):
    """Scan all replay directories and build the database."""
    db = {"seeds": []}

    # Find all round/seed directories
    for round_dir in sorted(glob(os.path.join(replay_root, "*"))):
        if not os.path.isdir(round_dir):
            continue
        round_prefix = os.path.basename(round_dir)

        for seed_dir in sorted(glob(os.path.join(round_dir, "seed_*"))):
            seed_idx = int(os.path.basename(seed_dir).split("_")[1])

            result = process_seed(seed_dir)
            if result is None:
                continue

            entry = {
                "round_id": round_prefix,
                "seed_index": seed_idx,
                **result,
            }
            db["seeds"].append(entry)

            surv = result["regime_stats"]["survival_rate"]
            print(f"  {round_prefix}/seed_{seed_idx}: {result['n_runs']} runs, "
                  f"survival={surv:.3f}")

    print(f"\nTotal: {len(db['seeds'])} seeds in database")
    return db


def save_db(db, path="data/replay_db.json"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(db, f)
    size_mb = os.path.getsize(path) / 1024 / 1024
    print(f"Saved to {path} ({size_mb:.1f} MB)")


def load_db(path="data/replay_db.json"):
    with open(path) as f:
        return json.load(f)


if __name__ == "__main__":
    print("Building replay database...\n")
    db = build_db()
    save_db(db)

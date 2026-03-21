# simulation/replay_db.py
"""Raw replay data access — builds transition tables from replay JSON files."""
import json
import os
from collections import defaultdict
import numpy as np
from core.types import NUM_CLASSES, TERRAIN_TO_CLASS
from core.grid import extract_context, is_dynamic


def build_replay_transition_table(replay_dir, round_id, n_seeds=5):
    """Build context -> year-50 distribution from replay files for one round."""
    counts = defaultdict(lambda: np.zeros(NUM_CLASSES, dtype=np.float64))

    for seed_idx in range(n_seeds):
        seed_dir = os.path.join(replay_dir, round_id, f"seed_{seed_idx}")
        if not os.path.isdir(seed_dir):
            continue

        for fname in sorted(os.listdir(seed_dir)):
            if not fname.endswith(".json"):
                continue
            with open(os.path.join(seed_dir, fname)) as f:
                replay = json.load(f)

            frames = replay.get("frames", [])
            if len(frames) < 2:
                continue

            initial_grid = np.asarray(frames[0]["grid"])
            final_grid = np.asarray(frames[-1]["grid"])
            h, w = initial_grid.shape

            for y in range(h):
                for x in range(w):
                    terrain = int(initial_grid[y, x])
                    if not is_dynamic(terrain):
                        continue
                    ctx = extract_context(initial_grid, x, y)
                    outcome = TERRAIN_TO_CLASS.get(int(final_grid[y, x]), 0)
                    counts[ctx][outcome] += 1

    table = {}
    for ctx, c in counts.items():
        total = c.sum()
        if total > 0:
            table[ctx] = c / total

    return table

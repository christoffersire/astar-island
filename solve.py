#!/usr/bin/env python3
"""Astar Island Round 1 solver — observe, estimate distributions, submit."""

import json
import os
import time
import numpy as np
import requests

# ── Config ──────────────────────────────────────────────────────────────────
TOKEN = os.environ.get("AINM_TOKEN", "")
BASE = "https://api.ainm.no"
ROUND_ID = "71451d74-be9f-471f-aacd-a41f3b68a9cd"
W, H = 40, 40
NUM_SEEDS = 5
NUM_CLASSES = 6
MIN_PROB = 0.01  # probability floor to avoid infinite KL

# Budget: 50 queries total. Strategy: 10 per seed.
# With 10 queries per seed, we run 10 stochastic sims each with a viewport
# covering the most dynamic area, then aggregate observations.
QUERIES_PER_SEED = 10

# ── Session ─────────────────────────────────────────────────────────────────
session = requests.Session()
session.headers["Authorization"] = f"Bearer {TOKEN}"


def get_round_detail():
    """Fetch round details including initial states."""
    resp = session.get(f"{BASE}/astar-island/rounds/{ROUND_ID}")
    resp.raise_for_status()
    return resp.json()


def simulate(seed_index, vx, vy, vw=15, vh=15):
    """Run one simulation query, returns grid and settlements in viewport."""
    resp = session.post(f"{BASE}/astar-island/simulate", json={
        "round_id": ROUND_ID,
        "seed_index": seed_index,
        "viewport_x": vx,
        "viewport_y": vy,
        "viewport_w": vw,
        "viewport_h": vh,
    })
    resp.raise_for_status()
    return resp.json()


def submit_prediction(seed_index, prediction):
    """Submit prediction tensor [H][W][6]."""
    resp = session.post(f"{BASE}/astar-island/submit", json={
        "round_id": ROUND_ID,
        "seed_index": seed_index,
        "prediction": prediction.tolist(),
    })
    resp.raise_for_status()
    return resp.json()


def map_to_class(cell_value):
    """Map internal terrain code to prediction class index."""
    if cell_value in (0, 10, 11):  # Empty, Ocean, Plains → class 0
        return 0
    elif cell_value == 1:  # Settlement
        return 1
    elif cell_value == 2:  # Port
        return 2
    elif cell_value == 3:  # Ruin
        return 3
    elif cell_value == 4:  # Forest
        return 4
    elif cell_value == 5:  # Mountain
        return 5
    else:
        return 0  # fallback


def find_dynamic_region(initial_grid):
    """Find the viewport center that covers the most settlements/dynamic cells.
    We want to observe the area most likely to change."""
    grid = np.array(initial_grid)
    # Dynamic cells: settlements (1), ports (2), and plains near settlements (11)
    # Score each possible 15x15 viewport position
    best_score = -1
    best_x, best_y = 0, 0

    for vy in range(H - 15 + 1):
        for vx in range(W - 15 + 1):
            window = grid[vy:vy+15, vx:vx+15]
            # Count settlements and ports (most dynamic)
            score = np.sum((window == 1) | (window == 2)) * 3
            # Plains near settlements can become settlements
            score += np.sum(window == 11)
            # Forests can be reclaimed
            score += np.sum(window == 4) * 0.5
            if score > best_score:
                best_score = score
                best_x, best_y = vx, vy

    return best_x, best_y


def find_viewport_positions(initial_grid, n_positions=2):
    """Find n non-overlapping viewport positions covering the most dynamic areas."""
    grid = np.array(initial_grid)
    positions = []
    used_mask = np.zeros((H, W), dtype=bool)

    for _ in range(n_positions):
        best_score = -1
        best_x, best_y = 0, 0

        for vy in range(H - 15 + 1):
            for vx in range(W - 15 + 1):
                window = grid[vy:vy+15, vx:vx+15]
                used_window = used_mask[vy:vy+15, vx:vx+15]
                # Discount already-covered cells
                fresh = ~used_window
                score = np.sum(((window == 1) | (window == 2)) & fresh) * 3
                score += np.sum((window == 11) & fresh)
                score += np.sum((window == 4) & fresh) * 0.5
                if score > best_score:
                    best_score = score
                    best_x, best_y = vx, vy

        positions.append((best_x, best_y))
        used_mask[best_y:best_y+15, best_x:best_x+15] = True

    return positions


def build_initial_prediction(initial_grid):
    """Build a baseline prediction from the initial state.
    Static cells (ocean, mountain) get near-certain predictions.
    Dynamic cells get a prior based on initial terrain."""
    grid = np.array(initial_grid)
    pred = np.full((H, W, NUM_CLASSES), MIN_PROB, dtype=np.float64)

    for y in range(H):
        for x in range(W):
            cell = grid[y, x]
            cls = map_to_class(cell)

            if cell == 10:  # Ocean — always stays ocean
                pred[y, x, 0] = 0.98
            elif cell == 5:  # Mountain — static
                pred[y, x, 5] = 0.98
            elif cell == 4:  # Forest — mostly stays forest, small chance of settlement
                pred[y, x, 4] = 0.70
                pred[y, x, 0] = 0.15  # could become plains
                pred[y, x, 1] = 0.05
                pred[y, x, 3] = 0.05
            elif cell == 11:  # Plains — could become settlement, forest, etc.
                pred[y, x, 0] = 0.60
                pred[y, x, 1] = 0.15
                pred[y, x, 4] = 0.10
                pred[y, x, 3] = 0.05
                pred[y, x, 2] = 0.05
            elif cell == 1:  # Settlement — dynamic, could survive, become port, ruin, etc.
                pred[y, x, 1] = 0.35
                pred[y, x, 3] = 0.25  # ruin
                pred[y, x, 0] = 0.15
                pred[y, x, 2] = 0.10  # port
                pred[y, x, 4] = 0.10
            elif cell == 2:  # Port — somewhat stable
                pred[y, x, 2] = 0.40
                pred[y, x, 1] = 0.20
                pred[y, x, 3] = 0.20
                pred[y, x, 0] = 0.10

    # Normalize
    pred = np.maximum(pred, MIN_PROB)
    pred = pred / pred.sum(axis=-1, keepdims=True)
    return pred


def update_prediction_from_observation(pred, obs_counts, vx, vy, vw, vh):
    """Update prediction using observed simulation outcomes in viewport region."""
    for dy in range(vh):
        for dx in range(vw):
            y, x = vy + dy, vx + dx
            if y >= H or x >= W:
                continue
            counts = obs_counts[dy, dx]
            total = counts.sum()
            if total > 0:
                # Blend observed distribution with prior
                # Weight observations heavily — they're actual sim results
                obs_dist = counts / total
                # Bayesian-ish update: more observations = more weight
                obs_weight = min(0.9, total / (total + 2))  # saturates at 0.9
                pred[y, x] = (1 - obs_weight) * pred[y, x] + obs_weight * obs_dist

    # Re-enforce floor and normalize
    pred = np.maximum(pred, MIN_PROB)
    pred = pred / pred.sum(axis=-1, keepdims=True)
    return pred


def solve():
    print("=" * 60)
    print("ASTAR ISLAND SOLVER — Round 1")
    print("=" * 60)

    # Get round details
    print("\n[1] Fetching round details...")
    detail = get_round_detail()
    initial_states = detail["initial_states"]
    print(f"    {len(initial_states)} seeds, {W}x{H} maps")

    # Check budget
    budget_resp = session.get(f"{BASE}/astar-island/budget").json()
    queries_remaining = budget_resp["queries_max"] - budget_resp["queries_used"]
    print(f"    Budget: {queries_remaining} queries remaining")

    # Strategy: For each seed, use QUERIES_PER_SEED queries
    # Split between 2 viewport positions, each queried multiple times
    # to build up observation counts

    for seed_idx in range(NUM_SEEDS):
        print(f"\n[Seed {seed_idx}] Processing...")
        initial_grid = initial_states[seed_idx]["grid"]

        # Build baseline prediction from initial state
        pred = build_initial_prediction(initial_grid)

        # Find 2 best viewport positions to observe
        positions = find_viewport_positions(initial_grid, n_positions=2)
        print(f"    Viewports: {positions}")

        # Allocate queries: 5 per viewport position (for 2 positions)
        queries_per_pos = QUERIES_PER_SEED // len(positions)

        for pos_idx, (vx, vy) in enumerate(positions):
            vw, vh = 15, 15
            # Clamp viewport to map bounds
            vw = min(vw, W - vx)
            vh = min(vh, H - vy)

            # Accumulate observation counts
            obs_counts = np.zeros((vh, vw, NUM_CLASSES), dtype=np.float64)

            for q in range(queries_per_pos):
                print(f"    Query {pos_idx * queries_per_pos + q + 1}/{QUERIES_PER_SEED}: "
                      f"viewport ({vx},{vy}) {vw}x{vh}")
                try:
                    result = simulate(seed_idx, vx, vy, vw, vh)
                    grid_obs = result["grid"]

                    # Tally observed terrain classes
                    for dy in range(len(grid_obs)):
                        for dx in range(len(grid_obs[dy])):
                            cls = map_to_class(grid_obs[dy][dx])
                            obs_counts[dy, dx, cls] += 1

                    time.sleep(0.25)  # stay under rate limit
                except Exception as e:
                    print(f"    ERROR: {e}")
                    continue

            # Update prediction with observations
            pred = update_prediction_from_observation(pred, obs_counts, vx, vy, vw, vh)

        # Submit prediction for this seed
        print(f"    Submitting prediction for seed {seed_idx}...")
        result = submit_prediction(seed_idx, pred)
        print(f"    → {result}")

    # Check final status
    print("\n" + "=" * 60)
    print("All seeds submitted! Checking scores...")
    my_rounds = session.get(f"{BASE}/astar-island/my-rounds").json()
    print(json.dumps(my_rounds, indent=2))
    print("=" * 60)


if __name__ == "__main__":
    solve()

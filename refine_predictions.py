#!/usr/bin/env python3
"""
Use remaining query budget to observe end states and refine predictions.

Strategy:
1. Load our already-submitted predictions
2. For each seed, tile the map with viewports to observe the end state
3. Each observation is one stochastic sample — use it as a Bayesian update
4. Re-submit improved predictions
"""

import json
import os
import time
import numpy as np
import requests

NUM_CLASSES = 6
MIN_PROB = 0.01
W, H = 40, 40

# Terrain codes
OCEAN = 10
PLAINS = 11
EMPTY = 0
SETTLEMENT = 1
PORT = 2
RUIN = 3
FOREST = 4
MOUNTAIN = 5

TOKEN = os.environ.get("AINM_TOKEN", "")
BASE = "https://api.ainm.no"

session = requests.Session()
session.headers["Authorization"] = f"Bearer {TOKEN}"


def map_to_class(v):
    if v in (EMPTY, OCEAN, PLAINS):
        return 0
    return {SETTLEMENT: 1, PORT: 2, RUIN: 3, FOREST: 4, MOUNTAIN: 5}.get(v, 0)


def normalize_pred(pred):
    pred = np.maximum(pred, MIN_PROB)
    pred /= pred.sum(axis=-1, keepdims=True)
    return pred


def get_active_round():
    resp = session.get(f"{BASE}/astar-island/rounds")
    resp.raise_for_status()
    for r in resp.json():
        if r.get("status") == "active":
            return r
    raise RuntimeError("No active round")


def get_round_detail(round_id):
    resp = session.get(f"{BASE}/astar-island/rounds/{round_id}")
    resp.raise_for_status()
    return resp.json()


def get_budget():
    resp = session.get(f"{BASE}/astar-island/budget")
    resp.raise_for_status()
    return resp.json()


def api_simulate(round_id, seed_index, vx, vy, vw=15, vh=15):
    for attempt in range(5):
        resp = session.post(f"{BASE}/astar-island/simulate", json={
            "round_id": round_id, "seed_index": seed_index,
            "viewport_x": vx, "viewport_y": vy,
            "viewport_w": vw, "viewport_h": vh,
        })
        if resp.status_code == 429:
            time.sleep(2 ** attempt)
            continue
        resp.raise_for_status()
        return resp.json()
    resp.raise_for_status()


def api_submit(round_id, seed_index, prediction):
    save_dir = os.path.join("data", "runs", round_id)
    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, f"seed_{seed_index}.npy"), prediction)

    for attempt in range(5):
        resp = session.post(f"{BASE}/astar-island/submit", json={
            "round_id": round_id, "seed_index": seed_index,
            "prediction": prediction.tolist(),
        })
        if resp.status_code == 429:
            time.sleep(2 ** attempt)
            continue
        resp.raise_for_status()
        return resp.json()
    resp.raise_for_status()


def generate_tiling_viewports(initial_grid, max_viewports=9):
    """Generate viewports that tile the map, prioritizing settlement-dense areas."""
    grid = np.array(initial_grid)

    # Score each possible viewport position
    candidates = []
    step = 5
    for vy in range(0, H, step):
        for vx in range(0, W, step):
            vw = min(15, W - vx)
            vh = min(15, H - vy)
            if vw < 5 or vh < 5:
                continue
            window = grid[vy:vy + vh, vx:vx + vw]
            # Count dynamic cells (settlements, ports, and their neighbors)
            n_dynamic = np.sum((window == SETTLEMENT) | (window == PORT))
            n_plains = np.sum((window == PLAINS) | (window == EMPTY))
            # Score: settlements are most valuable, plains next (expansion targets)
            score = n_dynamic * 10 + n_plains
            candidates.append((score, vx, vy, vw, vh))

    candidates.sort(reverse=True)

    # Greedy non-overlapping selection
    selected = []
    covered = set()
    for score, vx, vy, vw, vh in candidates:
        if len(selected) >= max_viewports:
            break
        # Check how many new cells this viewport covers
        new_cells = 0
        for dy in range(vh):
            for dx in range(vw):
                if (vx + dx, vy + dy) not in covered:
                    new_cells += 1
        # Only add if it covers enough new territory
        if new_cells < vw * vh * 0.3:
            continue
        for dy in range(vh):
            for dx in range(vw):
                covered.add((vx + dx, vy + dy))
        selected.append((vx, vy, vw, vh))

    return selected


def update_prediction_with_observation(pred, obs_grid, vx, vy, initial_grid,
                                        obs_weight=0.3):
    """Update prediction based on a single observation.

    Each observation is one stochastic sample. We treat it as evidence
    and blend it with the prior prediction.

    For static cells (ocean, mountain), observation confirms what we know.
    For dynamic cells, the observation shifts our probability estimate.
    """
    grid = np.array(initial_grid)
    updated = pred.copy()

    for dy, row in enumerate(obs_grid):
        for dx, cell in enumerate(row):
            y, x = vy + dy, vx + dx
            if y >= H or x >= W:
                continue

            init_terrain = grid[y, x]

            # Static cells: don't update
            if init_terrain in (OCEAN, MOUNTAIN):
                continue

            # Create one-hot observation
            obs_cls = map_to_class(cell)
            obs_dist = np.full(NUM_CLASSES, MIN_PROB)
            obs_dist[obs_cls] = 1.0
            obs_dist /= obs_dist.sum()

            # Bayesian-ish update: blend prior with observation
            # Weight depends on how dynamic the cell is
            if init_terrain in (SETTLEMENT, PORT):
                w = obs_weight  # settlements are most uncertain
            elif init_terrain in (PLAINS, EMPTY):
                w = obs_weight * 0.7  # plains can become settlements
            elif init_terrain == FOREST:
                w = obs_weight * 0.3  # forests are fairly stable
            else:
                w = obs_weight * 0.2

            updated[y, x] = (1 - w) * pred[y, x] + w * obs_dist

    return normalize_pred(updated)


def refine():
    print("=" * 60)
    print("REFINE PREDICTIONS FROM OBSERVATIONS")
    print("=" * 60)

    round_info = get_active_round()
    round_id = round_info["id"]
    detail = get_round_detail(round_id)
    initial_states = detail["initial_states"]
    budget = get_budget()
    queries_left = budget["queries_max"] - budget["queries_used"]
    n_seeds = len(initial_states)

    print(f"Round: {round_id}")
    print(f"Queries remaining: {queries_left}")

    if queries_left <= 0:
        print("No queries left!")
        return

    # Distribute queries across seeds
    queries_per_seed = queries_left // n_seeds
    if queries_per_seed < 1:
        print(f"Only {queries_left} queries left, focusing on seed 0")
        queries_per_seed = queries_left
        n_seeds = 1

    print(f"Using ~{queries_per_seed} queries per seed")

    # Load existing predictions
    save_dir = os.path.join("data", "runs", round_id)

    for seed_idx in range(n_seeds):
        print(f"\n[Seed {seed_idx}]")

        # Load prior prediction
        pred_path = os.path.join(save_dir, f"seed_{seed_idx}.npy")
        if os.path.exists(pred_path):
            pred = np.load(pred_path)
            print(f"  Loaded prior prediction from {pred_path}")
        else:
            print(f"  No prior prediction found, using uniform")
            pred = np.full((H, W, NUM_CLASSES), 1.0 / NUM_CLASSES)

        initial_grid = initial_states[seed_idx]["grid"]
        viewports = generate_tiling_viewports(initial_grid, max_viewports=queries_per_seed)
        print(f"  {len(viewports)} viewports planned")

        n_observations = 0
        for vx, vy, vw, vh in viewports:
            if queries_left <= 0:
                print("  Budget exhausted!")
                break

            print(f"  Query ({vx},{vy}) {vw}x{vh}...", end=" ", flush=True)
            result = api_simulate(round_id, seed_idx, vx, vy, vw, vh)
            queries_left -= 1
            n_observations += 1

            # Update prediction
            # With more observations, each one should have less weight
            obs_weight = 0.4 / max(1, n_observations * 0.5)
            pred = update_prediction_with_observation(
                pred, result["grid"], vx, vy, initial_grid, obs_weight=obs_weight
            )

            # Also use settlement data from the response
            settlements = result.get("settlements", [])
            alive_count = sum(1 for s in settlements if s.get("alive"))
            total = len(settlements)
            print(f"settlements: {alive_count}/{total} alive")

            time.sleep(0.25)

        # Re-submit
        pred = normalize_pred(pred)
        print(f"  Submitting refined prediction...")
        result = api_submit(round_id, seed_idx, pred)
        print(f"  → {result}")

    final_budget = get_budget()
    print(f"\nDone! Queries used: {final_budget['queries_used']}/{final_budget['queries_max']}")


if __name__ == "__main__":
    refine()

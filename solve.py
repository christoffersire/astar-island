#!/usr/bin/env python3
"""
Astar Island solver — two modes:
  1. Local simulation (nuclear option): calibrate hidden params, run 500+ MC sims
  2. API coverage fallback: 9-tile full-coverage + entropy-guided bonus query
"""

import json
import os
import time
import numpy as np
import requests

from local_sim import monte_carlo, map_to_class as lsim_map_to_class
from calibrate import (
    collect_calibration_observations,
    calibrate as run_calibration,
    load_params,
    CALIBRATION_CONFIDENCE_MIN,
)

# ── Config ───────────────────────────────────────────────────────────────────
TOKEN = os.environ.get("AINM_TOKEN", "")
BASE  = "https://api.ainm.no"
# ROUND_ID is resolved dynamically at runtime — see get_active_round_id()
W, H  = 40, 40
NUM_SEEDS    = 5
NUM_CLASSES  = 6
MIN_PROB     = 0.01
TILE_W, TILE_H = 15, 15

# Budget split
CALIBRATION_QUERIES         = 20

# Monte Carlo runs for prediction (more = better, ~500 is practical)
MC_RUNS = 250

# ── Session ───────────────────────────────────────────────────────────────────
session = requests.Session()
session.headers["Authorization"] = f"Bearer {TOKEN}"


# ── API helpers ───────────────────────────────────────────────────────────────

def get_active_round_id():
    """Fetch the currently active round ID from the rounds list endpoint."""
    resp = session.get(f"{BASE}/astar-island/rounds")
    resp.raise_for_status()
    rounds = resp.json()
    # Prefer a round with status "active"; fall back to the most recent one
    active = [r for r in rounds if r.get("status") == "active"]
    if active:
        return active[0]["id"]
    # No active round — use the most recent by created_at or just first
    if rounds:
        return rounds[0]["id"]
    raise RuntimeError("No rounds found from API")


def get_round_detail(round_id):
    resp = session.get(f"{BASE}/astar-island/rounds/{round_id}")
    resp.raise_for_status()
    return resp.json()


def safe_simulate(round_id, seed_index, vx, vy, vw=15, vh=15, max_retries=3):
    """simulate() with exponential-backoff retry on transient errors."""
    for attempt in range(max_retries):
        try:
            resp = session.post(f"{BASE}/astar-island/simulate", json={
                "round_id":   round_id,
                "seed_index": seed_index,
                "viewport_x": vx,
                "viewport_y": vy,
                "viewport_w": vw,
                "viewport_h": vh,
            })
            resp.raise_for_status()
            return resp.json()
        except requests.HTTPError as e:
            if e.response.status_code == 429:
                time.sleep(2 ** attempt)
                continue
            raise
        except requests.RequestException:
            if attempt < max_retries - 1:
                time.sleep(1)
                continue
            raise
    return None


def submit_prediction(round_id, seed_index, prediction):
    # Save prediction locally before submitting
    save_dir = os.path.join("data", "runs", round_id)
    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, f"seed_{seed_index}.npy"), prediction)
    print(f"    Saved prediction to {save_dir}/seed_{seed_index}.npy")

    for attempt in range(5):
        resp = session.post(f"{BASE}/astar-island/submit", json={
            "round_id":   round_id,
            "seed_index": seed_index,
            "prediction": prediction.tolist(),
        })
        if resp.status_code == 429:
            time.sleep(2 ** attempt)
            continue
        resp.raise_for_status()
        return resp.json()
    resp.raise_for_status()
    return resp.json()


# ── Probability helpers ───────────────────────────────────────────────────────

def normalize_pred(pred):
    """Apply MIN_PROB floor, normalize, re-apply floor, normalize again.
    Guarantees no probability is below MIN_PROB after normalization."""
    pred = np.maximum(pred, MIN_PROB)
    pred /= pred.sum(axis=-1, keepdims=True)
    pred = np.maximum(pred, MIN_PROB)
    pred /= pred.sum(axis=-1, keepdims=True)
    return pred


def map_to_class(cell_value):
    if cell_value in (0, 10, 11):
        return 0
    return {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}.get(cell_value, 0)


def update_prediction_from_counts(pred, obs_counts):
    """Bayesian blend: obs_weight = min(0.95, total/(total+2))."""
    for y in range(H):
        for x in range(W):
            total = obs_counts[y, x].sum()
            if total == 0:
                continue
            obs_dist   = obs_counts[y, x] / total
            obs_weight = min(0.95, total / (total + 2))
            pred[y, x] = (1 - obs_weight) * pred[y, x] + obs_weight * obs_dist
    return normalize_pred(pred)


# ── Tile utilities ────────────────────────────────────────────────────────────

def compute_tile_positions(w=W, h=H, tw=TILE_W, th=TILE_H):
    """Non-overlapping tiles (0, tw, 2*tw…) with edge tiles shrunk to fit.
    For 40×40 with tw=15: positions 0, 15, 30 → tiles sized 15, 15, 10.
    Returns list of (vx, vy, vw, vh)."""
    tiles = []
    y = 0
    while y < h:
        vh = min(th, h - y)
        x  = 0
        while x < w:
            vw = min(tw, w - x)
            tiles.append((x, y, vw, vh))
            x += tw
        y += th
    return tiles


def tile_avg_entropy(pred, vx, vy, vw, vh):
    """Mean prediction entropy over a tile (higher = more uncertain)."""
    tile = pred[vy:vy+vh, vx:vx+vw]
    safe = np.maximum(tile, 1e-12)
    return float((-np.sum(safe * np.log(safe), axis=-1)).mean())


def build_initial_prediction(initial_grid):
    """Baseline prediction from initial terrain (used as prior before obs)."""
    grid = np.array(initial_grid)
    pred = np.full((H, W, NUM_CLASSES), MIN_PROB, dtype=np.float64)

    for y in range(H):
        for x in range(W):
            cell = grid[y, x]
            if   cell == 10:  pred[y, x, 0] = 0.98            # Ocean
            elif cell == 5:   pred[y, x, 5] = 0.98            # Mountain
            elif cell == 4:                                     # Forest
                pred[y, x, 4] = 0.70
                pred[y, x, 0] = 0.15
                pred[y, x, 1] = 0.05
                pred[y, x, 3] = 0.05
            elif cell == 11:                                    # Plains
                pred[y, x, 0] = 0.60
                pred[y, x, 1] = 0.15
                pred[y, x, 4] = 0.10
                pred[y, x, 3] = 0.05
                pred[y, x, 2] = 0.05
            elif cell == 1:                                     # Settlement
                pred[y, x, 1] = 0.35
                pred[y, x, 3] = 0.25
                pred[y, x, 0] = 0.15
                pred[y, x, 2] = 0.10
                pred[y, x, 4] = 0.10
            elif cell == 2:                                     # Port
                pred[y, x, 2] = 0.40
                pred[y, x, 1] = 0.20
                pred[y, x, 3] = 0.20
                pred[y, x, 0] = 0.10

    return normalize_pred(pred)


# ── Strategy 1: Local simulation ──────────────────────────────────────────────

def solve_with_local_sim(round_id, initial_states, params, queries_per_seed=6):
    """Run MC sims per seed, refine with available API queries on high-entropy tiles."""
    print("\n[Mode] Local simulation + API refinement")
    tiles = compute_tile_positions()

    for seed_idx in range(NUM_SEEDS):
        print(f"\n[Seed {seed_idx}] Monte Carlo ({MC_RUNS} runs)…")
        initial_grid = initial_states[seed_idx]["grid"]

        # Base prediction from local MC
        pred = monte_carlo(initial_grid, params, n_runs=MC_RUNS)
        pred = normalize_pred(pred)

        # Find top-entropy tiles to refine
        tile_entropies = [(tile_avg_entropy(pred, vx, vy, vw, vh), vx, vy, vw, vh)
                          for vx, vy, vw, vh in tiles]
        tile_entropies.sort(reverse=True)

        print(f"    Refining with {queries_per_seed} API queries on high-entropy tiles…")
        obs_counts = np.zeros((H, W, NUM_CLASSES), dtype=np.float64)

        for q in range(queries_per_seed):
            _, vx, vy, vw, vh = tile_entropies[q % len(tile_entropies)]
            print(f"    Query {q+1}/{queries_per_seed}: ({vx},{vy}) {vw}×{vh} "
                  f"entropy={tile_entropies[q % len(tile_entropies)][0]:.3f}")
            result = safe_simulate(round_id, seed_idx, vx, vy, vw, vh)
            if result is None:
                continue
            for dy, row in enumerate(result["grid"]):
                for dx, cell in enumerate(row):
                    y, x = vy + dy, vx + dx
                    if y < H and x < W:
                        obs_counts[y, x, map_to_class(cell)] += 1
            time.sleep(0.25)

        # Blend MC distribution with API observations
        pred = update_prediction_from_counts(pred, obs_counts)

        print(f"    Submitting seed {seed_idx}…")
        result = submit_prediction(round_id, seed_idx, pred)
        print(f"    → {result}")


# ── Strategy 2: API full-coverage fallback ────────────────────────────────────

def solve_with_api_coverage(round_id, initial_states, queries_per_seed=10):
    """Non-overlapping tiles for full map coverage + entropy-guided bonus queries."""
    print("\n[Mode] API full-coverage fallback")
    tiles = compute_tile_positions()
    print(f"    Coverage: {len(tiles)} tiles, {queries_per_seed} queries/seed")

    for seed_idx in range(NUM_SEEDS):
        print(f"\n[Seed {seed_idx}] Processing…")
        initial_grid = initial_states[seed_idx]["grid"]

        pred       = build_initial_prediction(initial_grid)
        obs_counts = np.zeros((H, W, NUM_CLASSES), dtype=np.float64)

        # ── Phase A: full coverage (9 tiles) ─────────────────────────────────
        for q_idx, (vx, vy, vw, vh) in enumerate(tiles):
            print(f"    Coverage query {q_idx+1}/{len(tiles)}: ({vx},{vy}) {vw}×{vh}")
            result = safe_simulate(round_id, seed_idx, vx, vy, vw, vh)
            if result is None:
                continue
            for dy, row in enumerate(result["grid"]):
                for dx, cell in enumerate(row):
                    y, x = vy + dy, vx + dx
                    if y < H and x < W:
                        obs_counts[y, x, map_to_class(cell)] += 1
            time.sleep(0.25)

        pred = update_prediction_from_counts(pred, obs_counts)
        coverage = (obs_counts.sum(axis=-1) > 0).mean() * 100
        print(f"    Map coverage after pass: {coverage:.1f}%")

        # ── Phase B: entropy-guided bonus query ───────────────────────────────
        remaining = queries_per_seed - len(tiles)
        if remaining > 0:
            tile_entropies = [(tile_avg_entropy(pred, vx, vy, vw, vh), vx, vy, vw, vh)
                              for vx, vy, vw, vh in tiles]
            tile_entropies.sort(reverse=True)
            for q in range(remaining):
                _, vx, vy, vw, vh = tile_entropies[q % len(tile_entropies)]
                print(f"    Bonus query {q+1}/{remaining}: ({vx},{vy}) entropy={_:.3f}")
                result = safe_simulate(round_id, seed_idx, vx, vy, vw, vh)
                if result is None:
                    continue
                for dy, row in enumerate(result["grid"]):
                    for dx, cell in enumerate(row):
                        y, x = vy + dy, vx + dx
                        if y < H and x < W:
                            obs_counts[y, x, map_to_class(cell)] += 1
                time.sleep(0.25)
            pred = update_prediction_from_counts(pred, obs_counts)

        print(f"    Submitting seed {seed_idx}…")
        result = submit_prediction(round_id, seed_idx, pred)
        print(f"    → {result}")


# ── Main ──────────────────────────────────────────────────────────────────────

def load_optimized_params():
    """Load best params from offline optimization."""
    for path in ("data/optimized_params_v2.json", "data/optimized_params.json", "data/params.json"):
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
            print(f"    Loaded params from {path} (score: {data.get('score', '?')})")
            return data["params"]
    return None


def solve():
    print("=" * 60)
    print("ASTAR ISLAND SOLVER")
    print("=" * 60)

    print("\n[1] Fetching active round…")
    round_id       = get_active_round_id()
    detail         = get_round_detail(round_id)
    initial_states = detail["initial_states"]
    print(f"    Round: {round_id}")
    print(f"    {len(initial_states)} seeds, {W}×{H} map")

    budget_resp       = session.get(f"{BASE}/astar-island/budget").json()
    queries_remaining = budget_resp["queries_max"] - budget_resp["queries_used"]
    print(f"    Budget: {queries_remaining} queries remaining")

    # ── Load optimized params (from offline optimization against ground truth)
    print("\n[2] Loading optimized parameters…")
    params = load_optimized_params()

    if params is None:
        # Fallback: try online calibration
        params, confidence = load_params()
        if params is None:
            cal_queries = min(CALIBRATION_QUERIES, queries_remaining - NUM_SEEDS)
            cal_queries = max(cal_queries, 0)
            print(f"    No params found — running calibration ({cal_queries} queries)…")
            observations = collect_calibration_observations(
                session, BASE, round_id, initial_states, n_queries=cal_queries
            )
            params, confidence = run_calibration(observations)
            queries_remaining -= cal_queries

    # ── Always use local sim + API refinement strategy ────────────────────────
    queries_per_seed = max(1, queries_remaining // NUM_SEEDS)
    print(f"    Queries for API refinement: {queries_remaining} "
          f"({queries_per_seed}/seed)")

    solve_with_local_sim(round_id, initial_states, params,
                         queries_per_seed=queries_per_seed)

    # ── Final scores ──────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("All seeds submitted!")
    my_rounds = session.get(f"{BASE}/astar-island/my-rounds").json()
    print(json.dumps(my_rounds, indent=2))
    print("=" * 60)


if __name__ == "__main__":
    solve()

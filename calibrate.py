#!/usr/bin/env python3
"""Parameter calibration — infers hidden simulation constants from API observations."""

import json
import os
import time
import numpy as np

from local_sim import monte_carlo, map_to_class, DEFAULT_PARAMS

PARAMS_FILE               = "data/params.json"
CALIBRATION_CONFIDENCE_MIN = -1.5   # log-likelihood threshold for fallback

# Search ranges for random-search phase
SEARCH_RANGES = {
    "food_per_forest":       (0.1,  1.0),
    "winter_food_loss_base": (0.5,  3.0),
    "expansion_prob":        (0.01, 0.15),
    "raid_prob_base":        (0.05, 0.30),
    "initial_food":          (1.0,  6.0),
    "initial_wealth":        (0.5,  4.0),
}

# The 4 most impactful params used in grid-refinement phase
REFINEMENT_PARAMS = [
    "food_per_forest",
    "winter_food_loss_base",
    "initial_food",
    "raid_prob_base",
]


# ── API helpers (session injected from solve.py) ─────────────────────────────

def _api_simulate(session, base, round_id, seed_index, vx, vy, vw=15, vh=15):
    resp = session.post(f"{base}/astar-island/simulate", json={
        "round_id":   round_id,
        "seed_index": seed_index,
        "viewport_x": vx,
        "viewport_y": vy,
        "viewport_w": vw,
        "viewport_h": vh,
    })
    resp.raise_for_status()
    return resp.json()


def _best_settlement_viewport(initial_grid, W=40, H=40, tw=15, th=15):
    """Return the (vx, vy, vw, vh) tile with most dynamic cells."""
    grid = np.array(initial_grid)
    best_score, best = -1, (0, 0, tw, th)
    for vy in range(0, H, th):
        for vx in range(0, W, tw):
            vw = min(tw, W - vx)
            vh = min(th, H - vy)
            w = grid[vy:vy+vh, vx:vx+vw]
            score = float(np.sum((w == 1) | (w == 2)) * 3 + np.sum(w == 11))
            if score > best_score:
                best_score, best = score, (vx, vy, vw, vh)
    return best


# ── Observation collection ───────────────────────────────────────────────────

def collect_calibration_observations(session, base, round_id,
                                      initial_states, n_queries=20):
    """Use n_queries API calls to collect (initial_grid, observed_grid) pairs."""
    observations = []
    queries_per_seed = max(1, n_queries // len(initial_states))

    for seed_idx, state in enumerate(initial_states):
        initial_grid = state["grid"]
        vx, vy, vw, vh = _best_settlement_viewport(initial_grid)

        for _ in range(queries_per_seed):
            try:
                result = _api_simulate(session, base, round_id,
                                        seed_idx, vx, vy, vw, vh)
                observations.append({
                    "seed_idx":     seed_idx,
                    "vx": vx, "vy": vy, "vw": vw, "vh": vh,
                    "observed_grid": result["grid"],
                    "initial_grid":  initial_grid,
                })
                time.sleep(0.25)
            except Exception as e:
                print(f"    [calibrate] query error: {e}")

    return observations


# ── Scoring ───────────────────────────────────────────────────────────────────

def score_params(params, observations, n_local_runs=20):
    """Mean log-likelihood of observed terrain under the given params."""
    total_ll = 0.0
    n_cells  = 0

    for obs in observations:
        initial_grid  = obs["initial_grid"]
        observed_grid = obs["observed_grid"]
        vx, vy, vw, vh = obs["vx"], obs["vy"], obs["vw"], obs["vh"]
        H = len(initial_grid)
        W = len(initial_grid[0])

        pred = monte_carlo(initial_grid, params, n_runs=n_local_runs)

        for dy, row in enumerate(observed_grid):
            for dx, cell in enumerate(row):
                y, x = vy + dy, vx + dx
                if y < H and x < W:
                    cls  = map_to_class(cell)
                    prob = max(float(pred[y, x, cls]), 1e-10)
                    total_ll += np.log(prob)
                    n_cells  += 1

    return total_ll / max(n_cells, 1)


# ── Calibration ───────────────────────────────────────────────────────────────

def calibrate(observations, time_limit_sec=120):
    """
    Two-phase calibration:
      Phase 1 — Random search: 200 candidates × 20 local runs each
      Phase 2 — Grid refinement around the best candidate

    Saves params.json after every improvement so it is safe against timeouts.
    Returns (best_params, best_score).
    """
    rng        = np.random.default_rng(1)
    start      = time.time()
    best_params = dict(DEFAULT_PARAMS)
    best_score  = score_params(best_params, observations)
    print(f"    Default params log-likelihood: {best_score:.4f}")
    save_params(best_params, best_score)

    # ── Phase 1: random search ──────────────────────────────────────────────
    print("    Phase 1: random search (200 candidates × 20 runs)…")
    top10 = [(best_score, dict(best_params))]

    for i in range(200):
        if time.time() - start > time_limit_sec * 0.70:
            print(f"    Time cap reached at candidate {i}, skipping to phase 2")
            break

        candidate = dict(DEFAULT_PARAMS)
        for param, (lo, hi) in SEARCH_RANGES.items():
            candidate[param] = float(rng.uniform(lo, hi))

        score = score_params(candidate, observations, n_local_runs=20)
        top10.append((score, dict(candidate)))
        top10.sort(key=lambda x: x[0], reverse=True)
        top10 = top10[:10]

        if score > best_score:
            best_score  = score
            best_params = dict(candidate)
            save_params(best_params, best_score)
            print(f"    → new best at {i+1}: {best_score:.4f}")

    # ── Phase 2: grid refinement around the best candidate ─────────────────
    print("    Phase 2: grid refinement…")
    best_candidate = top10[0][1]

    for param in REFINEMENT_PARAMS:
        if time.time() - start > time_limit_sec * 0.95:
            break
        lo, hi = SEARCH_RANGES.get(param, (None, None))
        if lo is None:
            continue
        current = best_candidate[param]
        for factor in (0.8, 0.9, 1.1, 1.2):
            candidate        = dict(best_candidate)
            candidate[param] = float(np.clip(current * factor, lo, hi))
            score            = score_params(candidate, observations, n_local_runs=20)
            if score > best_score:
                best_score     = score
                best_params    = dict(candidate)
                best_candidate = dict(candidate)
                save_params(best_params, best_score)
                print(f"    → refined {param}: {best_score:.4f}")

    print(f"    Calibration complete. Final log-likelihood: {best_score:.4f}")
    return best_params, best_score


# ── Persistence ───────────────────────────────────────────────────────────────

def save_params(params, confidence):
    with open(PARAMS_FILE, "w") as f:
        json.dump({"params": params, "confidence": confidence}, f, indent=2)


def load_params():
    if not os.path.exists(PARAMS_FILE):
        return None, -999.0
    with open(PARAMS_FILE) as f:
        data = json.load(f)
    return data["params"], data["confidence"]

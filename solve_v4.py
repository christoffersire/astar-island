#!/usr/bin/env python3
"""
Solver v4 — observe-first strategy.

Key change from v3: use ALL 50 queries to observe end states BEFORE submitting.

Flow:
1. Get initial maps (free)
2. Spend ALL queries observing end states across all seeds
   - First pass: detect regime from seed 0 observations
   - Distribute remaining queries across seeds to tile the map
3. For each cell, combine:
   a. Model prior (feature lookup conditioned on detected regime)
   b. Direct observations (each query = one stochastic sample)
4. Submit predictions once with best possible estimates
"""

import json
import os
import time
import numpy as np
import requests

NUM_CLASSES = 6
MIN_PROB = 0.01
W, H = 40, 40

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


# ── API helpers ──────────────────────────────────────────────────────────────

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


def map_to_class(v):
    if v in (EMPTY, OCEAN, PLAINS):
        return 0
    return {SETTLEMENT: 1, PORT: 2, RUIN: 3, FOREST: 4, MOUNTAIN: 5}.get(v, 0)


def normalize_pred(pred):
    pred = np.maximum(pred, MIN_PROB)
    pred /= pred.sum(axis=-1, keepdims=True)
    return pred


# ── Viewport planning ───────────────────────────────────────────────────────

def plan_viewports(initial_grid, n_viewports):
    """Plan non-overlapping viewports that prioritize dynamic cells."""
    grid = np.array(initial_grid)

    candidates = []
    for vy in range(0, H, 3):
        for vx in range(0, W, 3):
            vw = min(15, W - vx)
            vh = min(15, H - vy)
            if vw < 5 or vh < 5:
                continue
            window = grid[vy:vy + vh, vx:vx + vw]
            n_settl = np.sum((window == SETTLEMENT) | (window == PORT))
            n_dynamic = n_settl * 10 + np.sum((window == PLAINS) | (window == EMPTY))
            candidates.append((n_dynamic, vx, vy, vw, vh))

    candidates.sort(reverse=True)

    selected = []
    covered = set()
    for score, vx, vy, vw, vh in candidates:
        if len(selected) >= n_viewports:
            break
        new_cells = sum(1 for dy in range(vh) for dx in range(vw)
                        if (vx + dx, vy + dy) not in covered)
        if new_cells < vw * vh * 0.25:
            continue
        for dy in range(vh):
            for dx in range(vw):
                covered.add((vx + dx, vy + dy))
        selected.append((vx, vy, vw, vh))

    return selected


# ── Regime detection from observations ───────────────────────────────────────

def detect_regime(observations, initial_grid):
    """Detect regime from observed end states."""
    grid = np.array(initial_grid)
    n_initial = 0
    n_survived = 0

    for obs in observations:
        vx, vy = obs["vx"], obs["vy"]
        for dy, row in enumerate(obs["grid"]):
            for dx, cell in enumerate(row):
                y, x = vy + dy, vx + dx
                if y >= H or x >= W:
                    continue
                if grid[y, x] in (SETTLEMENT, PORT):
                    n_initial += 1
                    if cell in (SETTLEMENT, PORT):
                        n_survived += 1

    if n_initial == 0:
        return "unknown", 0.5, 0.3

    survival_rate = n_survived / n_initial
    confidence = min(1.0, n_initial / 5)

    if survival_rate < 0.10:
        regime = "collapse"
    elif survival_rate > 0.35:
        regime = "high_expansion"
    else:
        regime = "survival"

    return regime, confidence, survival_rate


# ── Model (feature lookup) ──────────────────────────────────────────────────

def build_lookup_models():
    """Build feature lookup from ground truth cache + replay data if available."""
    from feature_predictor import (
        load_cache, extract_seeds, build_feature_lookup, build_terrain_baseline,
    )
    from regime_predictor import classify_round_regime
    from collections import defaultdict

    cache = load_cache()
    seeds = extract_seeds(cache)
    if not seeds:
        return {}, None

    rounds = defaultdict(list)
    for s in seeds:
        rounds[s["round_id"]].append(s)

    models = {}
    for regime_type in ["survival", "collapse", "high_expansion"]:
        regime_seeds = [s for rid, rs in rounds.items() for s in rs
                        if classify_round_regime(rs)[0] == regime_type]
        if regime_seeds:
            models[regime_type] = {
                "lookup": build_feature_lookup(regime_seeds),
                "baseline": build_terrain_baseline(regime_seeds),
                "n_seeds": len(regime_seeds),
            }

    fallback = {
        "lookup": build_feature_lookup(seeds),
        "baseline": build_terrain_baseline(seeds),
        "n_seeds": len(seeds),
    }
    return models, fallback


# ── Combine model prior + observations ──────────────────────────────────────

def build_prediction(initial_grid, model_pred, observations):
    """Combine model prediction with direct observations.

    Each observation gives one sample of the true outcome.
    observation_counts[y][x] tracks how many times we observed each cell.
    observation_dist[y][x] accumulates the observed class distribution.

    Final prediction blends model prior with observed evidence, weighted
    by the number of observations per cell.
    """
    grid = np.array(initial_grid)
    obs_counts = np.zeros((H, W), dtype=np.float64)
    obs_dist = np.zeros((H, W, NUM_CLASSES), dtype=np.float64)

    for obs in observations:
        vx, vy = obs["vx"], obs["vy"]
        for dy, row in enumerate(obs["grid"]):
            for dx, cell in enumerate(row):
                y, x = vy + dy, vx + dx
                if y >= H or x >= W:
                    continue
                cls = map_to_class(cell)
                obs_counts[y, x] += 1
                obs_dist[y, x, cls] += 1

    pred = model_pred.copy()

    for y in range(H):
        for x in range(W):
            if obs_counts[y, x] == 0:
                continue  # no observation — keep model prior

            terrain = grid[y, x]
            # Static cells don't benefit from observations
            if terrain in (OCEAN, MOUNTAIN):
                continue

            # Normalize observed distribution
            obs_prob = obs_dist[y, x] / obs_counts[y, x]
            obs_prob = np.maximum(obs_prob, MIN_PROB / 2)
            obs_prob /= obs_prob.sum()

            # Weight observation vs prior based on:
            # - Number of observations (more = trust observations more)
            # - How dynamic the cell is (settlements most uncertain)
            n_obs = obs_counts[y, x]

            if terrain in (SETTLEMENT, PORT):
                # Very dynamic — observations are very valuable
                # With 1 obs: 50/50 blend. With 3+: trust obs ~75%
                obs_weight = min(0.8, 0.5 + 0.1 * n_obs)
            elif terrain in (PLAINS, EMPTY):
                # Can become settlements — observations help
                obs_weight = min(0.7, 0.4 + 0.1 * n_obs)
            elif terrain == FOREST:
                # Fairly stable — observations less important
                obs_weight = min(0.5, 0.25 + 0.08 * n_obs)
            elif terrain == RUIN:
                obs_weight = min(0.7, 0.4 + 0.1 * n_obs)
            else:
                obs_weight = min(0.5, 0.3 + 0.1 * n_obs)

            pred[y, x] = (1 - obs_weight) * model_pred[y, x] + obs_weight * obs_prob

    return normalize_pred(pred)


# ── Main solver ─────────────────────────────────────────────────────────────

def solve():
    print("=" * 60)
    print("ASTAR ISLAND SOLVER v4")
    print("  observe-first strategy")
    print("=" * 60)

    # Get round info
    print("\n[0] Fetching active round...")
    round_info = get_active_round()
    round_id = round_info["id"]
    detail = get_round_detail(round_id)
    initial_states = detail["initial_states"]
    budget = get_budget()
    total_budget = budget["queries_max"] - budget["queries_used"]
    n_seeds = len(initial_states)

    print(f"    Round: {round_id}")
    print(f"    Seeds: {n_seeds}, Budget: {total_budget} queries")

    # Build model
    print("\n[1] Building feature lookup models...")
    models, fallback = build_lookup_models()
    for k, v in models.items():
        print(f"    {k}: {v['n_seeds']} seeds")

    # ── Phase 1: OBSERVE ─────────────────────────────────────────────────
    print(f"\n[2] Observing end states ({total_budget} queries)...")

    queries_per_seed = total_budget // n_seeds
    queries_used = 0

    # Store all observations per seed
    all_observations = {i: [] for i in range(n_seeds)}

    for seed_idx in range(n_seeds):
        grid = initial_states[seed_idx]["grid"]
        n_queries = queries_per_seed
        # Give leftover queries to last seed
        if seed_idx == n_seeds - 1:
            n_queries = total_budget - queries_used

        viewports = plan_viewports(grid, n_queries)
        print(f"\n  [Seed {seed_idx}] {len(viewports)} viewports")

        for vx, vy, vw, vh in viewports:
            result = api_simulate(round_id, seed_idx, vx, vy, vw, vh)
            queries_used += 1

            all_observations[seed_idx].append({
                "vx": vx, "vy": vy, "vw": vw, "vh": vh,
                "grid": result["grid"],
                "settlements": result.get("settlements", []),
            })

            alive = sum(1 for s in result.get("settlements", []) if s.get("alive"))
            total = len(result.get("settlements", []))
            print(f"    ({vx},{vy}) {vw}x{vh}: {alive}/{total} alive", flush=True)

            time.sleep(0.25)

    # ── Phase 2: DETECT REGIME ───────────────────────────────────────────
    print(f"\n[3] Detecting regime from observations...")

    # Use all observations from seed 0 for regime detection
    regime, confidence, survival_rate = detect_regime(
        all_observations[0], initial_states[0]["grid"]
    )
    print(f"    Regime: {regime} (confidence={confidence:.2f}, survival={survival_rate:.3f})")

    # Select model
    if regime in models and confidence >= 0.5:
        model = models[regime]
        print(f"    Using {regime} model ({model['n_seeds']} seeds)")
    elif "survival" in models:
        model = models["survival"]
        print(f"    Using survival fallback ({model['n_seeds']} seeds)")
    else:
        model = fallback
        print(f"    Using global fallback ({model['n_seeds']} seeds)")

    # ── Phase 3: PREDICT + SUBMIT ────────────────────────────────────────
    print(f"\n[4] Building predictions and submitting...")

    from feature_predictor import predict_feature_lookup

    for seed_idx in range(n_seeds):
        grid = initial_states[seed_idx]["grid"]

        # Model prior
        model_pred = predict_feature_lookup(grid, model["lookup"], model["baseline"])

        # Combine with observations
        pred = build_prediction(grid, model_pred, all_observations[seed_idx])

        # Submit
        result = api_submit(round_id, seed_idx, pred)
        print(f"  Seed {seed_idx}: submitted → {result['status']}")

    print(f"\n{'='*60}")
    print(f"All {n_seeds} seeds submitted!")
    print(f"Queries used: {queries_used}/{total_budget}")
    print(f"Regime: {regime} (survival={survival_rate:.3f})")
    print("=" * 60)


if __name__ == "__main__":
    solve()

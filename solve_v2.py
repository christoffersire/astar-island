#!/usr/bin/env python3
"""
Astar Island solver v2 — regime detection + feature lookup + observation blending.

Strategy:
1. Detect regime from 3 queries on seed 0
2. Apply regime-specific feature lookup (trained offline)
3. Full map observation (9 tiles × 5 seeds = 45 queries)
4. Conservative observation blending
5. Save predictions locally, then submit
"""

import json
import os
import time
import numpy as np
import requests

from feature_predictor import (
    build_feature_lookup, build_terrain_baseline, predict_feature_lookup,
    normalize_pred, load_cache, extract_seeds, weighted_kl_score,
    NUM_CLASSES, W, H, MIN_PROB,
)
from regime_predictor import (
    classify_round_regime, detect_regime_from_observations,
    select_regime_detection_viewports,
)

# ── Config ───────────────────────────────────────────────────────────────────
TOKEN = os.environ.get("AINM_TOKEN", "")
BASE = "https://api.ainm.no"
TILE_W, TILE_H = 15, 15
NUM_SEEDS = 5
REGIME_DETECTION_QUERIES = 3
OBS_BLEND_WEIGHT = 0.0  # disabled — prior is better than noisy observations

# ── Session ──────────────────────────────────────────────────────────────────
session = requests.Session()
session.headers["Authorization"] = f"Bearer {TOKEN}"


# ── API helpers ──────────────────────────────────────────────────────────────

def get_active_round():
    resp = session.get(f"{BASE}/astar-island/rounds")
    resp.raise_for_status()
    rounds = resp.json()
    active = [r for r in rounds if r.get("status") == "active"]
    if active:
        return active[0]
    raise RuntimeError("No active round found")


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
            "round_id": round_id,
            "seed_index": seed_index,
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
    # Save locally first
    save_dir = os.path.join("predictions", round_id)
    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, f"seed_{seed_index}.npy"), prediction)

    for attempt in range(5):
        resp = session.post(f"{BASE}/astar-island/submit", json={
            "round_id": round_id,
            "seed_index": seed_index,
            "prediction": prediction.tolist(),
        })
        if resp.status_code == 429:
            time.sleep(2 ** attempt)
            continue
        resp.raise_for_status()
        return resp.json()
    resp.raise_for_status()


# ── Tile positions ───────────────────────────────────────────────────────────

def compute_tiles(w=W, h=H, tw=TILE_W, th=TILE_H):
    tiles = []
    y = 0
    while y < h:
        vh = min(th, h - y)
        x = 0
        while x < w:
            vw = min(tw, w - x)
            tiles.append((x, y, vw, vh))
            x += tw
        y += th
    return tiles


# ── Terrain code mapping ────────────────────────────────────────────────────

def map_to_class(cell_value):
    if cell_value in (0, 10, 11):
        return 0
    return {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}.get(cell_value, 0)


# ── Observation blending ────────────────────────────────────────────────────

def blend_observations(prior, obs_counts, initial_grid, blend_weight=OBS_BLEND_WEIGHT):
    """Selectively blend observations into prior predictions.

    Only blend cells where:
    1. The cell is dynamic (not ocean/mountain)
    2. The observation disagrees meaningfully with the prior
    3. The cell is near initial settlements (where regime matters most)

    This avoids adding noise to cells where the prior is already good.
    """
    grid = np.array(initial_grid)
    result = prior.copy()

    # Identify regime-sensitive cells (near initial settlements)
    from local_sim import OCEAN, MOUNTAIN, SETTLEMENT, PORT
    sensitive = np.zeros((H, W), dtype=bool)
    for y in range(H):
        for x in range(W):
            if grid[y, x] in (SETTLEMENT, PORT):
                # Mark this cell and neighbors within r=3
                for dy in range(-3, 4):
                    for dx in range(-3, 4):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < H and 0 <= nx < W:
                            if grid[ny, nx] not in (OCEAN, MOUNTAIN):
                                sensitive[ny, nx] = True

    for y in range(H):
        for x in range(W):
            total_obs = obs_counts[y, x].sum()
            if total_obs == 0:
                continue
            if grid[y, x] in (OCEAN, MOUNTAIN):
                continue  # never blend static cells
            if not sensitive[y, x]:
                continue  # only blend near settlements

            obs_dist = obs_counts[y, x] / total_obs
            # Check if observation disagrees with prior
            kl = np.sum(np.maximum(obs_dist, 1e-10) * np.log(
                np.maximum(obs_dist, 1e-10) / np.maximum(prior[y, x], 1e-10)))

            if kl < 0.1:
                continue  # observation agrees with prior, don't add noise

            weight = min(0.4, blend_weight * total_obs)
            result[y, x] = (1 - weight) * prior[y, x] + weight * obs_dist

    result = np.maximum(result, MIN_PROB)
    result /= result.sum(axis=-1, keepdims=True)
    return result


# ── Build offline models ────────────────────────────────────────────────────

def build_regime_models():
    """Build regime-specific feature lookup models from cached ground truth."""
    cache = load_cache()
    seeds = extract_seeds(cache)

    if not seeds:
        print("  WARNING: No cached ground truth. Using uniform predictions.")
        return None, None, None

    # Classify rounds
    from collections import defaultdict
    rounds = defaultdict(list)
    for s in seeds:
        rounds[s["round_id"]].append(s)

    collapse_seeds = []
    survival_seeds = []
    for rid, rs in rounds.items():
        regime, surv = classify_round_regime(rs)
        print(f"    {rid[:8]}: {regime} (survival={surv:.3f}, {len(rs)} seeds)")
        if regime == "collapse":
            collapse_seeds.extend(rs)
        else:
            survival_seeds.extend(rs)

    models = {}
    if survival_seeds:
        models["survival"] = {
            "lookup": build_feature_lookup(survival_seeds),
            "baseline": build_terrain_baseline(survival_seeds),
        }
        print(f"    Survival model: {len(survival_seeds)} seeds")
    if collapse_seeds:
        models["collapse"] = {
            "lookup": build_feature_lookup(collapse_seeds),
            "baseline": build_terrain_baseline(collapse_seeds),
        }
        print(f"    Collapse model: {len(collapse_seeds)} seeds")

    # Fallback model trained on everything
    fallback = {
        "lookup": build_feature_lookup(seeds),
        "baseline": build_terrain_baseline(seeds),
    }

    return models, fallback, seeds


# ── Main solver ─────────────────────────────────────────────────────────────

def solve():
    print("=" * 60)
    print("ASTAR ISLAND SOLVER v2")
    print("  Strategy: regime detection + feature lookup + blending")
    print("=" * 60)

    # Step 0: Get round info
    print("\n[0] Fetching active round...")
    round_info = get_active_round()
    round_id = round_info["id"]
    detail = get_round_detail(round_id)
    initial_states = detail["initial_states"]
    budget = get_budget()
    queries_remaining = budget["queries_max"] - budget["queries_used"]

    print(f"    Round: {round_id}")
    print(f"    Seeds: {len(initial_states)}")
    print(f"    Budget: {queries_remaining} queries remaining")

    # Step 1: Build offline models
    print("\n[1] Building offline models from cached ground truth...")
    models, fallback, cached_seeds = build_regime_models()

    if models is None:
        print("    No models available. Submitting uniform predictions.")
        for seed_idx in range(len(initial_states)):
            pred = np.full((H, W, NUM_CLASSES), 1.0 / NUM_CLASSES)
            api_submit(round_id, seed_idx, pred)
        return

    # Step 2: Regime detection from 3 queries on seed 0
    print(f"\n[2] Detecting regime ({REGIME_DETECTION_QUERIES} queries on seed 0)...")
    seed0_grid = initial_states[0]["grid"]
    viewports = select_regime_detection_viewports(seed0_grid, n_viewports=REGIME_DETECTION_QUERIES)

    detection_obs = []
    for vx, vy, vw, vh in viewports:
        vw = min(vw, W - vx)
        vh = min(vh, H - vy)
        print(f"    Query: ({vx},{vy}) {vw}×{vh}")
        result = api_simulate(round_id, 0, vx, vy, vw, vh)
        detection_obs.append({
            "vx": vx, "vy": vy, "vw": vw, "vh": vh,
            "grid": result["grid"],
        })
        queries_remaining -= 1
        time.sleep(0.25)

    regime, confidence, stats = detect_regime_from_observations(detection_obs, seed0_grid)
    print(f"    Detected regime: {regime} (confidence={confidence:.2f})")
    if stats:
        print(f"    Stats: survival={stats.get('survival_rate', '?'):.3f}, "
              f"to_empty={stats.get('to_empty_rate', '?'):.3f}, "
              f"to_forest={stats.get('to_forest_rate', '?'):.3f}")

    # Select model
    if regime in models and confidence >= 0.5:
        model = models[regime]
        print(f"    Using {regime} model")
    elif "survival" in models:
        model = models["survival"]
        print(f"    Regime unclear, defaulting to survival model")
    else:
        model = fallback
        print(f"    Using fallback model")

    # Step 3: Predict + observe + blend for each seed
    tiles = compute_tiles()
    queries_per_seed = max(0, min(len(tiles), (queries_remaining) // NUM_SEEDS))
    print(f"\n[3] Processing {NUM_SEEDS} seeds ({queries_per_seed} observation queries each)...")

    for seed_idx in range(NUM_SEEDS):
        grid = initial_states[seed_idx]["grid"]
        print(f"\n  [Seed {seed_idx}]")

        # Generate prior from feature lookup
        prior = predict_feature_lookup(grid, model["lookup"], model["baseline"])
        print(f"    Prior generated")

        # Observe tiles
        obs_counts = np.zeros((H, W, NUM_CLASSES), dtype=np.float64)
        queries_used_this_seed = 0

        for tile_idx, (vx, vy, vw, vh) in enumerate(tiles):
            if queries_used_this_seed >= queries_per_seed:
                break
            vw = min(vw, W - vx)
            vh = min(vh, H - vy)
            print(f"    Observe ({vx},{vy}) {vw}×{vh}...", end=" ", flush=True)

            result = api_simulate(round_id, seed_idx, vx, vy, vw, vh)
            queries_remaining -= 1
            queries_used_this_seed += 1

            for dy, row in enumerate(result["grid"]):
                for dx, cell in enumerate(row):
                    y, x = vy + dy, vx + dx
                    if y < H and x < W:
                        cls = map_to_class(cell)
                        obs_counts[y, x, cls] += 1

            print("ok", flush=True)
            time.sleep(0.25)

        # Blend observations into prior
        n_observed = (obs_counts.sum(axis=-1) > 0).sum()
        print(f"    Observed {n_observed}/{W*H} cells")

        if n_observed > 0:
            pred = blend_observations(prior, obs_counts, grid)
            print(f"    Blended observations with prior")
        else:
            pred = prior

        # Submit
        print(f"    Submitting seed {seed_idx}...")
        result = api_submit(round_id, seed_idx, pred)
        print(f"    → {result}")

    # Step 4: Final status
    print(f"\n{'='*60}")
    print("All seeds submitted!")
    print(f"Queries used: {budget['queries_max'] - queries_remaining}/{budget['queries_max']}")

    # Show scores when available
    my_rounds = session.get(f"{BASE}/astar-island/my-rounds").json()
    for mr in my_rounds:
        if mr.get("id") == round_id:
            print(f"Round score: {mr.get('round_score', 'pending')}")
            print(f"Seed scores: {mr.get('seed_scores', 'pending')}")
    print("=" * 60)


if __name__ == "__main__":
    solve()

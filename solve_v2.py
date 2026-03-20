#!/usr/bin/env python3
"""
Astar Island solver v2 — regime detection + feature lookup + regime adjustment.

Strategy:
1. Build regime-specific feature lookups from cached ground truth
2. Detect regime from 5 queries on seed 0
3. Select same-regime prior
4. Apply regime-level adjustment based on observed survival/expansion/forest stats
5. Save predictions locally, then submit

Expected: ~79-83 depending on regime.
Uses 5 out of 50 queries.
"""

import json
import os
import time
import numpy as np
import requests

from feature_predictor import (
    build_feature_lookup, build_terrain_baseline, predict_feature_lookup,
    normalize_pred, load_cache, extract_seeds,
    NUM_CLASSES, W, H, MIN_PROB,
)
from regime_predictor import (
    classify_round_regime, detect_regime_from_observations,
    select_regime_detection_viewports,
)
from regime_adjust import adjust_prior_to_regime

# ── Config ───────────────────────────────────────────────────────────────────
TOKEN = os.environ.get("AINM_TOKEN", "")
BASE = "https://api.ainm.no"
DETECTION_QUERIES = 5

# ── Session ──────────────────────────────────────────────────────────────────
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
    save_dir = os.path.join("predictions", round_id)
    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, f"seed_{seed_index}.npy"), prediction)
    print(f"    Saved to predictions/{round_id[:8]}/seed_{seed_index}.npy")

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


# ── Build offline models ────────────────────────────────────────────────────

def build_regime_models():
    """Build regime-specific feature lookups from cached ground truth."""
    cache = load_cache()
    seeds = extract_seeds(cache)

    if not seeds:
        print("  WARNING: No cached ground truth.")
        return {}, None

    from collections import defaultdict
    rounds = defaultdict(list)
    for s in seeds:
        rounds[s["round_id"]].append(s)

    models = {}
    for regime_type in ["survival", "collapse"]:
        regime_seeds = [s for rid, rs in rounds.items() for s in rs
                        if classify_round_regime(rs)[0] == regime_type]
        if regime_seeds:
            models[regime_type] = {
                "lookup": build_feature_lookup(regime_seeds),
                "baseline": build_terrain_baseline(regime_seeds),
                "n_seeds": len(regime_seeds),
            }
            print(f"    {regime_type}: {len(regime_seeds)} seeds")

    # Fallback on all data
    fallback = {
        "lookup": build_feature_lookup(seeds),
        "baseline": build_terrain_baseline(seeds),
        "n_seeds": len(seeds),
    }

    return models, fallback


# ── Main solver ─────────────────────────────────────────────────────────────

def solve():
    print("=" * 60)
    print("ASTAR ISLAND SOLVER v2")
    print("  regime detection → feature lookup → regime adjustment")
    print("=" * 60)

    # Get round info
    print("\n[0] Fetching active round...")
    round_info = get_active_round()
    round_id = round_info["id"]
    detail = get_round_detail(round_id)
    initial_states = detail["initial_states"]
    budget = get_budget()
    queries_left = budget["queries_max"] - budget["queries_used"]
    n_seeds = len(initial_states)

    print(f"    Round: {round_id}")
    print(f"    Seeds: {n_seeds}, Budget: {queries_left} queries")

    # Build models
    print("\n[1] Building offline models...")
    models, fallback = build_regime_models()

    # Regime detection on seed 0
    print(f"\n[2] Regime detection ({DETECTION_QUERIES} queries on seed 0)...")
    seed0_grid = initial_states[0]["grid"]
    viewports = select_regime_detection_viewports(seed0_grid, n_viewports=DETECTION_QUERIES)

    detection_obs = []
    for vx, vy, vw, vh in viewports[:DETECTION_QUERIES]:
        vw = min(vw, W - vx)
        vh = min(vh, H - vy)
        print(f"    Query: ({vx},{vy}) {vw}x{vh}")
        result = api_simulate(round_id, 0, vx, vy, vw, vh)
        detection_obs.append({
            "vx": vx, "vy": vy, "vw": vw, "vh": vh,
            "grid": result["grid"],
        })
        queries_left -= 1
        time.sleep(0.25)

    regime, confidence, stats = detect_regime_from_observations(detection_obs, seed0_grid)
    print(f"    Regime: {regime} (confidence={confidence:.2f})")
    if stats:
        for k, v in stats.items():
            if isinstance(v, float):
                print(f"      {k}: {v:.3f}")

    # Select model
    if regime in models and confidence >= 0.5:
        model = models[regime]
        print(f"    Using {regime} model ({model['n_seeds']} seeds)")
    elif "survival" in models:
        model = models["survival"]
        print(f"    Regime uncertain, using survival model")
    else:
        model = fallback
        print(f"    Using fallback model")

    # Generate predictions for all seeds
    print(f"\n[3] Generating predictions for {n_seeds} seeds...")

    for seed_idx in range(n_seeds):
        grid = initial_states[seed_idx]["grid"]

        # Feature lookup prior
        prior = predict_feature_lookup(grid, model["lookup"], model["baseline"])

        # Regime-level adjustment
        adjusted = adjust_prior_to_regime(prior, grid, stats)

        print(f"\n  [Seed {seed_idx}]")
        print(f"    Submitting...")
        result = api_submit(round_id, seed_idx, adjusted)
        print(f"    → {result}")

    # Final
    print(f"\n{'='*60}")
    print(f"All {n_seeds} seeds submitted!")
    print(f"Queries used: {budget['queries_max'] - queries_left}/{budget['queries_max']}")
    print(f"Strategy: {regime} prior + regime adjustment")
    print("=" * 60)


if __name__ == "__main__":
    solve()

#!/usr/bin/env python3
"""
Solver v3 — blends simulator + feature lookup based on detected regime.

Strategy:
1. Detect regime from 5 queries (survival rate + expansion indicators)
2. Run simulator with inferred hidden params (base_death_rate, expansion_rate)
3. Generate feature lookup prediction
4. Blend: more sim weight when regime is far from training data
5. Save predictions, submit

Blend weights by regime distance:
- Collapse / very harsh: w=0.8 (trust simulator)
- Harsh survival (surv ~0.25): w=0.5
- Moderate survival (surv ~0.35): w=0.3
- Standard survival (surv ~0.42): w=0.1 (trust lookup)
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
from sim_v3 import monte_carlo as sim_mc, DEFAULT_HIDDEN, CONST

TOKEN = os.environ.get("AINM_TOKEN", "")
BASE = "https://api.ainm.no"
DETECTION_QUERIES = 5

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


# ── Regime → hidden params + blend weight ────────────────────────────────────

def infer_hidden_params(observed_survival, observed_expansion_hints=None):
    """Map observed regime stats to simulator hidden parameters and blend weight.

    From replay analysis:
    - base_death_rate: 0.039 (survival) to 0.078 (collapse)
    - expansion_rate: 0.089 to 0.131

    Blend weight: higher sim weight when regime is far from lookup training average (~0.38 survival).
    """
    # Map survival rate to death rate (inverse relationship)
    # Known calibration points: surv=0.44 → dr=0.039, surv=0.02 → dr=0.078
    if observed_survival < 0.05:
        base_death = 0.078
    elif observed_survival < 0.15:
        base_death = 0.065
    elif observed_survival < 0.25:
        base_death = 0.050
    elif observed_survival < 0.35:
        base_death = 0.046
    else:
        base_death = 0.039

    # Expansion rate: roughly correlates with survival
    # Higher survival rounds tend to have higher expansion
    expansion_rate = 0.085 + observed_survival * 0.10  # 0.085-0.13

    hidden = {
        "base_death_rate": base_death,
        "expansion_rate": expansion_rate,
    }

    # Blend weight: how much to trust simulator vs lookup
    # Lookup training average survival ≈ 0.38 (from all survival rounds)
    # Further from 0.38 → trust simulator more
    distance_from_training = abs(observed_survival - 0.38)
    if observed_survival < 0.10:
        sim_weight = 0.8  # collapse — lookup has no good data
    elif distance_from_training > 0.15:
        sim_weight = 0.5  # very different from training
    elif distance_from_training > 0.08:
        sim_weight = 0.3  # moderately different
    else:
        sim_weight = 0.1  # close to training — trust lookup

    return hidden, sim_weight


# ── Build offline models ────────────────────────────────────────────────────

def build_lookup_models():
    cache = load_cache()
    seeds = extract_seeds(cache)

    if not seeds:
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

    fallback = {
        "lookup": build_feature_lookup(seeds),
        "baseline": build_terrain_baseline(seeds),
        "n_seeds": len(seeds),
    }
    return models, fallback


# ── Main solver ─────────────────────────────────────────────────────────────

def solve():
    print("=" * 60)
    print("ASTAR ISLAND SOLVER v3")
    print("  simulator + feature lookup blend")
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

    # Build lookup models
    print("\n[1] Building feature lookup models...")
    models, fallback = build_lookup_models()
    for k, v in models.items():
        print(f"    {k}: {v['n_seeds']} seeds")

    # Regime detection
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
    observed_survival = stats.get("survival_rate", 0.3)

    print(f"    Regime: {regime} (confidence={confidence:.2f})")
    print(f"    Observed survival: {observed_survival:.3f}")

    # Infer hidden params and blend weight
    hidden, sim_weight = infer_hidden_params(observed_survival)
    print(f"    Hidden params: death_rate={hidden['base_death_rate']}, expansion={hidden['expansion_rate']:.3f}")
    print(f"    Blend weight: sim={sim_weight:.1f}, lookup={1-sim_weight:.1f}")

    # Select lookup model
    if regime in models and confidence >= 0.5:
        model = models[regime]
    elif "survival" in models:
        model = models["survival"]
    else:
        model = fallback
    print(f"    Lookup model: {model.get('n_seeds', '?')} seeds")

    # Generate predictions
    print(f"\n[3] Generating predictions for {n_seeds} seeds...")

    for seed_idx in range(n_seeds):
        grid = initial_states[seed_idx]["grid"]
        print(f"\n  [Seed {seed_idx}]")

        # Feature lookup prediction
        feat_pred = predict_feature_lookup(grid, model["lookup"], model["baseline"])

        # Simulator prediction
        print(f"    Running simulator (50 MC runs)...", end=" ", flush=True)
        sim_pred = sim_mc(grid, hidden, n_runs=50)
        sim_pred = np.maximum(sim_pred, MIN_PROB)
        sim_pred /= sim_pred.sum(axis=-1, keepdims=True)
        print("done")

        # Blend
        blended = (1 - sim_weight) * feat_pred + sim_weight * sim_pred
        blended = np.maximum(blended, MIN_PROB)
        blended /= blended.sum(axis=-1, keepdims=True)

        # Submit
        print(f"    Submitting...")
        result = api_submit(round_id, seed_idx, blended)
        print(f"    → {result}")

    print(f"\n{'='*60}")
    print(f"All {n_seeds} seeds submitted!")
    print(f"Queries used: {budget['queries_max'] - queries_left}/{budget['queries_max']}")
    print(f"Strategy: {sim_weight:.0%} simulator + {1-sim_weight:.0%} lookup")
    print("=" * 60)


if __name__ == "__main__":
    solve()

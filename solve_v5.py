#!/usr/bin/env python3
"""
Solver v5 — observe-first + regime-rescaled predictions.

Strategy:
1. Get initial maps (free)
2. Spend ALL 50 queries observing end states across all 5 seeds (~10/seed)
3. Pool observations across seeds to estimate survival + expansion rates
4. Build v2 feature lookup model from GT cache
5. Rescale model predictions to match observed rates
6. Light observation blending on uncertain cells
7. Submit once with best predictions

Backtest score: ~79.8 (vs 68.2 model-only, vs 79.1 with v1 features)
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
    """Plan non-overlapping viewports prioritizing settlement-dense areas."""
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


# ── Rate estimation from observations ────────────────────────────────────────

def estimate_rates(observations, initial_grid):
    """Estimate survival and expansion rates from observed end states."""
    grid = np.array(initial_grid)
    n_settl = n_surv = n_plains = n_exp = 0

    for obs in observations:
        vx, vy = obs["vx"], obs["vy"]
        for dy, row in enumerate(obs["grid"]):
            for dx, cell in enumerate(row):
                y, x = vy + dy, vx + dx
                if y >= H or x >= W:
                    continue
                init = grid[y, x]
                cls = map_to_class(cell)

                if init in (SETTLEMENT, PORT):
                    n_settl += 1
                    if cls in (1, 2):
                        n_surv += 1
                if init in (PLAINS, EMPTY):
                    n_plains += 1
                    if cls in (1, 2):
                        n_exp += 1

    return {
        "survival_rate": n_surv / max(n_settl, 1),
        "expansion_rate": n_exp / max(n_plains, 1),
        "n_settlements_observed": n_settl,
        "n_plains_observed": n_plains,
    }


# ── Rescaling ────────────────────────────────────────────────────────────────

def compute_model_averages(model_pred, initial_grid):
    """Compute model's predicted average survival/expansion rates."""
    grid = np.array(initial_grid)
    surv, exp, f2s = [], [], []
    for y in range(H):
        for x in range(W):
            t = grid[y, x]
            p = model_pred[y, x, 1] + model_pred[y, x, 2]
            if t in (SETTLEMENT, PORT):
                surv.append(p)
            elif t in (PLAINS, EMPTY):
                exp.append(p)
            elif t == FOREST:
                f2s.append(p)
    return {
        "survival": np.mean(surv) if surv else 0.3,
        "expansion": np.mean(exp) if exp else 0.1,
        "forest_to_settl": np.mean(f2s) if f2s else 0.05,
    }


def rescale_prediction(model_pred, initial_grid, observed_rates):
    """Rescale model predictions to match observed survival/expansion rates."""
    grid = np.array(initial_grid)
    pred = model_pred.copy()

    obs_surv = observed_rates["survival_rate"]
    obs_exp = observed_rates["expansion_rate"]

    model_avgs = compute_model_averages(model_pred, grid)

    surv_scale = (obs_surv / model_avgs["survival"]) if model_avgs["survival"] > MIN_PROB else 1.0
    surv_scale = np.clip(surv_scale, 0.02, 5.0)

    exp_scale = (obs_exp / model_avgs["expansion"]) if model_avgs["expansion"] > MIN_PROB else 1.0
    exp_scale = np.clip(exp_scale, 0.02, 5.0)

    f2s_scale = exp_scale

    def rescale_cell(pred_cell, target_settl_prob, terrain_type):
        p = pred_cell.copy()
        p_settl = p[1] + p[2]
        new_settl = np.clip(target_settl_prob, MIN_PROB, 1 - 4 * MIN_PROB)

        if p_settl > MIN_PROB:
            port_frac = p[2] / p_settl
        else:
            port_frac = 0.5 if terrain_type == PORT else 0.0

        p[1] = new_settl * (1 - port_frac)
        p[2] = new_settl * port_frac

        remaining = 1 - new_settl
        if terrain_type in (SETTLEMENT, PORT):
            death = np.array([p[0], p[3], p[4]])
            death_sum = death.sum()
            if death_sum > MIN_PROB:
                death = death / death_sum * remaining
            else:
                death = np.array([remaining * 0.65, remaining * 0.04, remaining * 0.31])
            p[0], p[3], p[4] = death
            p[5] = 0
        else:
            other = np.array([p[0], p[3], p[4], p[5]])
            other_sum = other.sum()
            if other_sum > MIN_PROB:
                other = other / other_sum * remaining
            p[0], p[3], p[4], p[5] = other

        return p

    for y in range(H):
        for x in range(W):
            terrain = grid[y, x]
            p_settl = pred[y, x, 1] + pred[y, x, 2]

            if terrain in (SETTLEMENT, PORT):
                pred[y, x] = rescale_cell(pred[y, x], p_settl * surv_scale, terrain)
            elif terrain in (PLAINS, EMPTY):
                pred[y, x] = rescale_cell(pred[y, x], p_settl * exp_scale, terrain)
            elif terrain == FOREST:
                pred[y, x] = rescale_cell(pred[y, x], p_settl * f2s_scale, terrain)

    return normalize_pred(pred)


# ── Observation blending ─────────────────────────────────────────────────────

def blend_observations(pred, observations, initial_grid):
    """Blend observations weighted by model uncertainty (entropy)."""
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
                obs_counts[y, x] += 1
                obs_dist[y, x, map_to_class(cell)] += 1

    # Model entropy
    p_safe = np.maximum(pred, 1e-10)
    pred_entropy = -np.sum(p_safe * np.log(p_safe), axis=-1)
    max_entropy = np.log(NUM_CLASSES)

    result = pred.copy()
    for y in range(H):
        for x in range(W):
            if obs_counts[y, x] == 0:
                continue
            terrain = grid[y, x]
            if terrain in (OCEAN, MOUNTAIN):
                continue

            obs_prob = obs_dist[y, x] / obs_counts[y, x]
            obs_prob = np.maximum(obs_prob, MIN_PROB / 2)
            obs_prob /= obs_prob.sum()

            n_obs = obs_counts[y, x]
            uncertainty = pred_entropy[y, x] / max_entropy

            base_weight = 0.10 * np.sqrt(n_obs)
            obs_weight = min(0.6, base_weight * (0.3 + 1.4 * uncertainty))

            result[y, x] = (1 - obs_weight) * pred[y, x] + obs_weight * obs_prob

    return normalize_pred(result)


# ── Build model ──────────────────────────────────────────────────────────────

def build_model():
    """Build v2 feature lookup model from ground truth cache."""
    from feature_predictor import load_cache, extract_seeds, build_terrain_baseline
    from feature_predictor_v2 import build_feature_lookup_v2

    cache = load_cache()
    seeds = extract_seeds(cache)

    if not seeds:
        raise RuntimeError("No training data in ground_truth_cache.json")

    lookup = build_feature_lookup_v2(seeds)
    baseline = build_terrain_baseline(seeds)

    print(f"    Model: {len(seeds)} seeds, {len(lookup)} feature keys")
    return lookup, baseline


# ── Main solver ─────────────────────────────────────────────────────────────

def solve():
    print("=" * 60)
    print("ASTAR ISLAND SOLVER v5")
    print("  observe-first + regime-rescaled + v2 features")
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
    print("\n[1] Building v2 feature model...")
    lookup, baseline = build_model()

    # ── Phase 1: OBSERVE ─────────────────────────────────────────────────
    print(f"\n[2] Observing end states ({total_budget} queries)...")

    queries_per_seed = total_budget // n_seeds
    queries_used = 0
    all_observations = {i: [] for i in range(n_seeds)}

    for seed_idx in range(n_seeds):
        grid = initial_states[seed_idx]["grid"]
        n_queries = queries_per_seed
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
            })

            alive = sum(1 for s in result.get("settlements", []) if s.get("alive"))
            total_s = len(result.get("settlements", []))
            print(f"    ({vx},{vy}) {vw}x{vh}: {alive}/{total_s} alive", flush=True)
            time.sleep(0.25)

    # ── Phase 2: ESTIMATE RATES (pooled across seeds) ────────────────────
    print(f"\n[3] Estimating rates from observations...")

    n_surv_total = n_settl_total = n_exp_total = n_plains_total = 0
    for seed_idx in range(n_seeds):
        rates = estimate_rates(all_observations[seed_idx], initial_states[seed_idx]["grid"])
        n_surv_total += rates["survival_rate"] * rates["n_settlements_observed"]
        n_settl_total += rates["n_settlements_observed"]
        n_exp_total += rates["expansion_rate"] * rates["n_plains_observed"]
        n_plains_total += rates["n_plains_observed"]

    pooled_rates = {
        "survival_rate": n_surv_total / max(n_settl_total, 1),
        "expansion_rate": n_exp_total / max(n_plains_total, 1),
    }

    print(f"    Survival rate: {pooled_rates['survival_rate']:.3f} "
          f"({int(n_surv_total)}/{n_settl_total} settlements)")
    print(f"    Expansion rate: {pooled_rates['expansion_rate']:.3f} "
          f"({int(n_exp_total)}/{n_plains_total} plains)")

    # ── Phase 3: PREDICT + SUBMIT ────────────────────────────────────────
    print(f"\n[4] Building predictions and submitting...")

    from feature_predictor_v2 import predict_feature_lookup_v2

    for seed_idx in range(n_seeds):
        grid = initial_states[seed_idx]["grid"]

        # Base model prediction
        model_pred = predict_feature_lookup_v2(grid, lookup, baseline)

        # Rescale to match observed rates
        rescaled = rescale_prediction(model_pred, grid, pooled_rates)

        # Blend with observations
        final = blend_observations(rescaled, all_observations[seed_idx], grid)

        # Submit
        result = api_submit(round_id, seed_idx, final)
        print(f"  Seed {seed_idx}: submitted → {result['status']}")

    print(f"\n{'='*60}")
    print(f"All {n_seeds} seeds submitted!")
    print(f"Queries used: {queries_used}/{total_budget}")
    print(f"Observed rates: surv={pooled_rates['survival_rate']:.3f} "
          f"exp={pooled_rates['expansion_rate']:.3f}")
    print("=" * 60)


if __name__ == "__main__":
    solve()

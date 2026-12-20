#!/usr/bin/env python3
"""
Solver v6. The live command queries the competition API and submits predictions.
Use python evaluate_v6.py for an offline held-out evaluation.
"""

import json
import os
import time
import numpy as np
import requests
from collections import defaultdict, deque

NUM_CLASSES = 6
MIN_PROB = 0.005  # lower floor = more confidence in strong predictions
W, H = 40, 40

OCEAN, PLAINS, EMPTY = 10, 11, 0
SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN = 1, 2, 3, 4, 5

TERRAIN_TO_CLASS = {}
for _t in (EMPTY, OCEAN, PLAINS):
    TERRAIN_TO_CLASS[_t] = 0
for _t, _c in [(SETTLEMENT, 1), (PORT, 2), (RUIN, 3), (FOREST, 4), (MOUNTAIN, 5)]:
    TERRAIN_TO_CLASS[_t] = _c

_DIRS8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

TOKEN = os.environ.get("AINM_TOKEN", "")
BASE = "https://api.ainm.no"

session = requests.Session()
session.headers["Authorization"] = f"Bearer {TOKEN}"


def _neighbors(x, y):
    for dy, dx in _DIRS8:
        nx, ny = x + dx, y + dy
        if 0 <= nx < W and 0 <= ny < H:
            yield nx, ny


def map_to_class(v):
    if v in (EMPTY, OCEAN, PLAINS):
        return 0
    return {SETTLEMENT: 1, PORT: 2, RUIN: 3, FOREST: 4, MOUNTAIN: 5}.get(v, 0)


def normalize_pred(pred):
    pred = np.maximum(pred, MIN_PROB)
    pred /= pred.sum(axis=-1, keepdims=True)
    return pred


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


# ── V2 feature extraction ───────────────────────────────────────────────────

def compute_settlement_distance(grid):
    dist = np.full((H, W), 99, dtype=np.int32)
    queue = deque()
    for y in range(H):
        for x in range(W):
            if grid[y][x] in (SETTLEMENT, PORT):
                dist[y, x] = 0
                queue.append((x, y))
    while queue:
        x, y = queue.popleft()
        for nx, ny in _neighbors(x, y):
            if dist[ny, nx] > dist[y, x] + 1:
                dist[ny, nx] = dist[y, x] + 1
                queue.append((nx, ny))
    return dist


def compute_settlement_clusters(grid):
    cluster_size = np.zeros((H, W), dtype=np.int32)
    visited = np.zeros((H, W), dtype=bool)
    for y in range(H):
        for x in range(W):
            if grid[y][x] not in (SETTLEMENT, PORT) or visited[y, x]:
                continue
            cluster = []
            queue = deque([(x, y)])
            visited[y, x] = True
            while queue:
                cx, cy = queue.popleft()
                cluster.append((cx, cy))
                for nx, ny in _neighbors(cx, cy):
                    if not visited[ny, nx] and grid[ny][nx] in (SETTLEMENT, PORT):
                        visited[ny, nx] = True
                        queue.append((nx, ny))
            for cx, cy in cluster:
                cluster_size[cy, cx] = len(cluster)
    return cluster_size


def extract_features_v2(x, y, grid, dist_map, cluster_map):
    terrain = grid[y][x]
    adj_s = adj_f = adj_ocean = adj_plains = 0
    for nx, ny in _neighbors(x, y):
        c = grid[ny][nx]
        if c in (SETTLEMENT, PORT):
            adj_s += 1
        elif c == FOREST:
            adj_f += 1
        elif c == OCEAN:
            adj_ocean += 1
        elif c in (PLAINS, EMPTY):
            adj_plains += 1
    coastal = 1 if adj_ocean > 0 else 0
    adj_s_bin = min(adj_s, 3)
    adj_f_bin = min(adj_f, 4)
    dist_bin = min(int(dist_map[y, x]), 5)
    cluster = cluster_map[y, x]
    cluster_bin = 0 if cluster == 0 else (1 if cluster <= 2 else (2 if cluster <= 5 else 3))
    adj_plains_bin = min(adj_plains, 3)
    return (terrain, adj_s_bin, adj_f_bin, coastal, dist_bin, cluster_bin, adj_plains_bin)


def cell_context_markov(grid, x, y):
    terrain = grid[y][x]
    if terrain in (OCEAN, MOUNTAIN):
        return None
    n_s = n_f = n_ocean = 0
    for nx, ny in _neighbors(x, y):
        nb = grid[ny][nx]
        if nb in (SETTLEMENT, PORT):
            n_s += 1
        elif nb == FOREST:
            n_f += 1
        elif nb == OCEAN:
            n_ocean += 1
    return (TERRAIN_TO_CLASS.get(terrain, 0), min(n_s, 3), min(n_f, 3), int(n_ocean > 0))


# ── Context groups for per-context rescaling ─────────────────────────────────

def get_context_group(terrain, cluster_bin, coastal):
    """Classify a cell into a rescaling context group."""
    if terrain in (SETTLEMENT, PORT):
        if cluster_bin >= 2:
            return "settl_clustered"
        elif coastal:
            return "settl_coastal"
        else:
            return "settl_isolated"
    elif terrain in (PLAINS, EMPTY):
        if coastal:
            return "plains_coastal"
        else:
            return "plains_inland"
    elif terrain == FOREST:
        return "forest"
    return "other"


# ── Model loading and prediction ─────────────────────────────────────────────

def load_v6_model(path="data/replay_model_v2.json"):
    """Load pre-built v2 model with replay data + Markov transitions."""
    from build_replay_model_v2 import load_model
    return load_model(path)


def predict_v2_features(grid, lookup, baseline, regime_lookup=None, regime_baseline=None):
    """Predict using v2 feature lookup with hierarchical fallback."""
    dist_map = compute_settlement_distance(grid)
    cluster_map = compute_settlement_clusters(grid)
    pred = np.zeros((H, W, NUM_CLASSES))

    primary = regime_lookup if regime_lookup else lookup
    primary_base = regime_baseline if regime_baseline else baseline

    for y in range(H):
        for x in range(W):
            key = extract_features_v2(x, y, grid, dist_map, cluster_map)

            # Try primary lookup first (regime-specific or combined)
            if key in primary:
                pred[y, x] = primary[key]
            elif key in lookup:
                pred[y, x] = lookup[key]
            else:
                # Fallback 1: drop adj_plains_bin
                fb1 = key[:6] + (0,)
                if fb1 in primary:
                    pred[y, x] = primary[fb1]
                elif fb1 in lookup:
                    pred[y, x] = lookup[fb1]
                else:
                    # Fallback 2: drop cluster_bin
                    fb2 = key[:5] + (0, 0)
                    if fb2 in primary:
                        pred[y, x] = primary[fb2]
                    elif fb2 in lookup:
                        pred[y, x] = lookup[fb2]
                    else:
                        # Fallback 3: terrain baseline
                        t = grid[y][x]
                        if t in primary_base:
                            pred[y, x] = primary_base[t]
                        elif t in baseline:
                            pred[y, x] = baseline[t]
                        else:
                            pred[y, x] = 1.0 / NUM_CLASSES

    return normalize_pred(pred)


def predict_markov(grid, markov_matrices, markov_direct, n_steps=50,
                   blend_direct=0.3):
    """Predict using Markov transition matrices."""
    pred = np.zeros((H, W, NUM_CLASSES))
    power_cache = {}

    for y in range(H):
        for x in range(W):
            terrain = grid[y][x]
            if terrain == OCEAN:
                pred[y, x, 0] = 1.0
                continue
            if terrain == MOUNTAIN:
                pred[y, x, 5] = 1.0
                continue

            ctx = cell_context_markov(grid, x, y)
            if ctx is None:
                pred[y, x, 0] = 1.0
                continue

            if ctx not in power_cache:
                T = markov_matrices.get(ctx)
                if T is not None:
                    power_cache[ctx] = np.linalg.matrix_power(T, n_steps)
                else:
                    power_cache[ctx] = None

            T_n = power_cache[ctx]
            if T_n is None:
                pred[y, x] = 1.0 / NUM_CLASSES
                continue

            initial_cls = TERRAIN_TO_CLASS.get(int(terrain), 0)
            one_hot = np.zeros(NUM_CLASSES)
            one_hot[initial_cls] = 1.0
            markov_pred = one_hot @ T_n

            if blend_direct > 0 and ctx in markov_direct:
                markov_pred = ((1 - blend_direct) * markov_pred +
                               blend_direct * markov_direct[ctx])

            pred[y, x] = markov_pred

    return normalize_pred(pred)


def ensemble_predict(grid, model, regime="survival", ensemble_alpha=0.7):
    """Combine feature lookup + Markov predictions.

    Args:
        grid: initial terrain grid
        model: loaded v6 model dict
        regime: detected regime ("survival" or "collapse")
        ensemble_alpha: weight for feature model (1-alpha for Markov)
    """
    # Feature lookup prediction
    regime_lookup = model["regime_lookups"].get(regime)
    regime_baseline = model["regime_baselines"].get(regime)
    feature_pred = predict_v2_features(
        grid, model["lookup"], model["baseline"],
        regime_lookup, regime_baseline,
    )

    # Markov prediction
    if model.get("markov_matrices"):
        markov_pred = predict_markov(
            grid, model["markov_matrices"], model["markov_direct"],
        )
        # Blend: higher alpha = more feature model
        pred = ensemble_alpha * feature_pred + (1 - ensemble_alpha) * markov_pred
    else:
        pred = feature_pred

    return normalize_pred(pred)


# ── Viewport planning (entropy-targeted) ─────────────────────────────────────

def plan_viewports(initial_grid, n_viewports, model_pred=None):
    """Plan viewports prioritizing dynamic, high-entropy cells."""
    grid = np.array(initial_grid)

    # Compute importance score per cell
    importance = np.zeros((H, W))
    for y in range(H):
        for x in range(W):
            t = grid[y, x]
            if t in (OCEAN, MOUNTAIN):
                continue
            if t in (SETTLEMENT, PORT):
                importance[y, x] = 20  # settlements are highest priority
            elif t in (PLAINS, EMPTY):
                # Check if near settlements
                for nx, ny in _neighbors(x, y):
                    if grid[ny, nx] in (SETTLEMENT, PORT):
                        importance[y, x] = max(importance[y, x], 5)
                        break
                if importance[y, x] == 0:
                    importance[y, x] = 1
            elif t == FOREST:
                importance[y, x] = 2

    # Add model entropy if available
    if model_pred is not None:
        p_safe = np.maximum(model_pred, 1e-10)
        ent = -np.sum(p_safe * np.log(p_safe), axis=-1)
        importance += ent * 10  # entropy weighting

    candidates = []
    for vy in range(0, H, 3):
        for vx in range(0, W, 3):
            vw = min(15, W - vx)
            vh = min(15, H - vy)
            if vw < 5 or vh < 5:
                continue
            score = importance[vy:vy + vh, vx:vx + vw].sum()
            candidates.append((score, vx, vy, vw, vh))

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


# ── Per-context rate estimation ──────────────────────────────────────────────

def estimate_context_rates(observations, initial_grid):
    """Estimate survival/expansion rates per context group.

    Returns dict with group rates and group_n counts for confidence weighting.
    """
    grid = np.array(initial_grid)
    dist_map = compute_settlement_distance(grid)
    cluster_map = compute_settlement_clusters(grid)

    group_survived = defaultdict(int)
    group_total = defaultdict(int)

    for obs in observations:
        vx, vy = obs["vx"], obs["vy"]
        for dy, row in enumerate(obs["grid"]):
            for dx, cell in enumerate(row):
                y, x = vy + dy, vx + dx
                if y >= H or x >= W:
                    continue
                terrain = grid[y, x]
                cls = map_to_class(cell)

                cluster_bin = cluster_map[y, x]
                cluster_bin = 0 if cluster_bin == 0 else (1 if cluster_bin <= 2 else (2 if cluster_bin <= 5 else 3))
                coastal = 1 if any(grid[ny, nx] == OCEAN for nx, ny in _neighbors(x, y)) else 0

                group = get_context_group(terrain, cluster_bin, coastal)
                group_total[group] += 1
                if cls in (1, 2):  # survived as settlement/port
                    group_survived[group] += 1

    rates = {}
    for group in group_total:
        rates[group] = group_survived[group] / max(group_total[group], 1)
        rates[f"{group}_n"] = group_total[group]

    return rates


def estimate_global_rates(observations, initial_grid):
    """Estimate global survival/expansion rates (fallback)."""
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
        "n_settlements": n_settl,
        "n_plains": n_plains,
    }


# ── Per-context rescaling ───────────────────────────────────────────────────

def rescale_prediction_v6(model_pred, initial_grid, context_rates, global_rates,
                          min_samples_per_group=10):
    """Rescale predictions per context group to match observed rates.

    Falls back to global rates when a context group has too few observed samples.
    """
    grid = np.array(initial_grid)
    pred = model_pred.copy()
    dist_map = compute_settlement_distance(grid)
    cluster_map = compute_settlement_clusters(grid)

    # Compute model average rates per context group
    model_group_sum = defaultdict(float)
    model_group_n = defaultdict(int)

    for y in range(H):
        for x in range(W):
            terrain = grid[y, x]
            if terrain in (OCEAN, MOUNTAIN):
                continue
            cluster_bin = cluster_map[y, x]
            cluster_bin = 0 if cluster_bin == 0 else (1 if cluster_bin <= 2 else (2 if cluster_bin <= 5 else 3))
            coastal = 1 if any(grid[ny, nx] == OCEAN for nx, ny in _neighbors(x, y)) else 0
            group = get_context_group(terrain, cluster_bin, coastal)
            p_settl = pred[y, x, 1] + pred[y, x, 2]
            model_group_sum[group] += p_settl
            model_group_n[group] += 1

    model_group_avg = {}
    for g in model_group_sum:
        model_group_avg[g] = model_group_sum[g] / max(model_group_n[g], 1)

    # Get the global scale factors as fallback
    global_surv_scale = 1.0
    global_exp_scale = 1.0
    all_settl_groups = [g for g in model_group_avg if "settl" in g]
    all_other_groups = [g for g in model_group_avg if "settl" not in g]
    if all_settl_groups:
        avg_settl = np.mean([model_group_avg[g] for g in all_settl_groups])
        if avg_settl > MIN_PROB:
            global_surv_scale = np.clip(global_rates["survival_rate"] / avg_settl, 0.05, 5.0)
    if all_other_groups:
        avg_other = np.mean([model_group_avg[g] for g in all_other_groups])
        if avg_other > MIN_PROB:
            global_exp_scale = np.clip(global_rates["expansion_rate"] / avg_other, 0.05, 5.0)

    # Compute scale factors per group, with fallback
    group_scales = {}
    for group in model_group_avg:
        obs_n = context_rates.get(f"{group}_n", 0)
        obs_rate = context_rates.get(group)

        if obs_rate is not None and obs_n >= min_samples_per_group and model_group_avg[group] > MIN_PROB:
            # Enough samples: use per-context rate, but blend with global
            ctx_scale = obs_rate / model_group_avg[group]
            global_scale = global_surv_scale if "settl" in group else global_exp_scale
            # Blend: more samples → trust context more
            blend = min(1.0, obs_n / 30.0)
            group_scales[group] = np.clip(
                blend * ctx_scale + (1 - blend) * global_scale, 0.05, 5.0)
        else:
            # Not enough samples: use global rate
            group_scales[group] = global_surv_scale if "settl" in group else global_exp_scale

    # Apply rescaling
    for y in range(H):
        for x in range(W):
            terrain = grid[y, x]
            if terrain in (OCEAN, MOUNTAIN):
                continue

            cluster_bin = cluster_map[y, x]
            cluster_bin = 0 if cluster_bin == 0 else (1 if cluster_bin <= 2 else (2 if cluster_bin <= 5 else 3))
            coastal = 1 if any(grid[ny, nx] == OCEAN for nx, ny in _neighbors(x, y)) else 0
            group = get_context_group(terrain, cluster_bin, coastal)
            scale = group_scales.get(group, 1.0)

            p = pred[y, x].copy()
            p_settl = p[1] + p[2]
            new_settl = np.clip(p_settl * scale, MIN_PROB, 1 - 4 * MIN_PROB)

            if p_settl > MIN_PROB:
                port_frac = p[2] / p_settl
            else:
                port_frac = 0.5 if terrain == PORT else 0.0

            p[1] = new_settl * (1 - port_frac)
            p[2] = new_settl * port_frac

            remaining = 1 - new_settl
            if terrain in (SETTLEMENT, PORT):
                death = np.array([p[0], p[3], p[4]])
                death_sum = death.sum()
                if death_sum > MIN_PROB:
                    p[0], p[3], p[4] = death / death_sum * remaining
                else:
                    p[0] = remaining * 0.60
                    p[3] = remaining * 0.05
                    p[4] = remaining * 0.35
                p[5] = 0
            else:
                other = np.array([p[0], p[3], p[4], p[5]])
                other_sum = other.sum()
                if other_sum > MIN_PROB:
                    p[0], p[3], p[4], p[5] = other / other_sum * remaining

            pred[y, x] = p

    return normalize_pred(pred)


# ── Settlement data integration ──────────────────────────────────────────────

def integrate_settlement_data(pred, observations, initial_grid):
    """Lightly adjust predictions based on settlement stats from API.

    Settlement data is from a SINGLE stochastic run — treat it as weak
    evidence, not ground truth. Only make small adjustments.

    Key: a settlement being alive in one observation doesn't mean it always
    survives. Use resource levels as a soft signal.
    """
    grid = np.array(initial_grid)
    result = pred.copy()

    for obs in observations:
        settlements = obs.get("settlements", [])
        if not settlements:
            continue

        for s in settlements:
            sx, sy = s.get("x"), s.get("y")
            if sx is None or sy is None or sy >= H or sx >= W:
                continue

            alive = s.get("alive", True)
            pop = s.get("population", 0.5)
            food = s.get("food", 0.3)
            defense = s.get("defense", 0.3)
            has_port = s.get("has_port", False)

            # Soft nudge (max 15% blend weight)
            if alive:
                resource_score = min(1.0, 0.3 * pop + 0.4 * food + 0.3 * defense)
                nudge_weight = 0.05 + 0.10 * resource_score  # 5-15%

                if has_port:
                    target = np.array([0, 0.1, 0.9, 0, 0, 0], dtype=np.float64)
                else:
                    target = np.array([0, 0.9, 0.1, 0, 0, 0], dtype=np.float64)
                target = np.maximum(target, MIN_PROB)
                target /= target.sum()

                result[sy, sx] = (1 - nudge_weight) * result[sy, sx] + nudge_weight * target
            else:
                # Dead: light nudge toward death outcomes
                nudge_weight = 0.10
                target = np.array([0.50, 0, 0, 0.10, 0.40, 0], dtype=np.float64)
                target = np.maximum(target, MIN_PROB)
                target /= target.sum()
                result[sy, sx] = (1 - nudge_weight) * result[sy, sx] + nudge_weight * target

    return normalize_pred(result)


# ── Bayesian observation blending ────────────────────────────────────────────

def bayesian_blend_observations(pred, observations, initial_grid,
                                 prior_strength=5.0):
    """Bayesian blending using Dirichlet-Categorical conjugate update.

    Model prediction = Dirichlet prior (scaled by prior_strength).
    Each observation = one categorical sample.
    Posterior = updated Dirichlet.

    prior_strength controls how much we trust the model vs observations.
    Higher = trust model more. A single observation carries weight 1.
    With ~10 observations per cell, prior_strength=5 means model is ~1/3 weight.
    """
    grid = np.array(initial_grid)
    obs_counts = np.zeros((H, W, NUM_CLASSES), dtype=np.float64)
    n_obs = np.zeros((H, W), dtype=np.float64)

    for obs in observations:
        vx, vy = obs["vx"], obs["vy"]
        for dy, row in enumerate(obs["grid"]):
            for dx, cell in enumerate(row):
                y, x = vy + dy, vx + dx
                if y >= H or x >= W:
                    continue
                obs_counts[y, x, map_to_class(cell)] += 1
                n_obs[y, x] += 1

    result = pred.copy()
    for y in range(H):
        for x in range(W):
            if n_obs[y, x] == 0:
                continue
            terrain = grid[y, x]
            if terrain in (OCEAN, MOUNTAIN):
                continue

            # Dirichlet prior from model prediction
            alpha_prior = pred[y, x] * prior_strength
            alpha_prior = np.maximum(alpha_prior, MIN_PROB * prior_strength)

            # Posterior = prior + observed counts
            alpha_post = alpha_prior + obs_counts[y, x]

            # Posterior mean
            result[y, x] = alpha_post / alpha_post.sum()

    return normalize_pred(result)


# ── Regime detection from observations ───────────────────────────────────────

def detect_regime(observations, initial_grid):
    """Detect regime from observation data."""
    grid = np.array(initial_grid)
    n_settl = n_surv = 0

    for obs in observations:
        vx, vy = obs["vx"], obs["vy"]
        for dy, row in enumerate(obs["grid"]):
            for dx, cell in enumerate(row):
                y, x = vy + dy, vx + dx
                if y >= H or x >= W:
                    continue
                if grid[y, x] in (SETTLEMENT, PORT):
                    n_settl += 1
                    if map_to_class(cell) in (1, 2):
                        n_surv += 1

    if n_settl < 3:
        return "survival", 0.5  # not enough data
    rate = n_surv / n_settl
    if rate < 0.10:
        return "collapse", min(1.0, n_settl / 10)
    elif rate > 0.20:
        return "survival", min(1.0, n_settl / 10)
    else:
        return "uncertain", min(1.0, n_settl / 10)


# ── Main solver ─────────────────────────────────────────────────────────────

def solve():
    print("=" * 60)
    print("ASTAR ISLAND SOLVER v6")
    print("  feature lookup + XGBoost + observation updates")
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

    # Load model
    print("\n[1] Loading v6 model...")
    model_path = "data/replay_model_v2.json"
    if os.path.exists(model_path):
        model = load_v6_model(model_path)
        has_markov = bool(model.get("markov_matrices"))
        print(f"    Loaded: {model['stats']['n_feature_keys']} feature keys, "
              f"{model['stats'].get('n_markov_contexts', 0)} Markov contexts")
    else:
        # Fallback to GT-only model
        print("    WARNING: No replay model found, falling back to GT-only")
        from feature_predictor import load_cache, extract_seeds, build_terrain_baseline
        from feature_predictor_v2 import build_feature_lookup_v2
        cache = load_cache()
        seeds = extract_seeds(cache)
        lookup = build_feature_lookup_v2(seeds)
        baseline = build_terrain_baseline(seeds)
        model = {
            "lookup": lookup,
            "baseline": baseline,
            "regime_lookups": {},
            "regime_baselines": {},
            "markov_matrices": {},
            "markov_direct": {},
            "stats": {"n_feature_keys": len(lookup), "n_markov_contexts": 0},
        }
        has_markov = False
        print(f"    GT model: {len(seeds)} seeds, {len(lookup)} feature keys")

    # ── Phase 1: Build base predictions for viewport planning ────────
    print("\n[2] Computing base predictions for viewport planning...")
    base_preds = {}
    for seed_idx in range(n_seeds):
        grid = initial_states[seed_idx]["grid"]
        base_preds[seed_idx] = ensemble_predict(grid, model, regime="survival",
                                                 ensemble_alpha=0.7 if has_markov else 1.0)

    # ── Phase 2: OBSERVE with targeted viewports ─────────────────────
    print(f"\n[3] Observing end states ({total_budget} queries)...")

    queries_per_seed = total_budget // n_seeds
    queries_used = 0
    all_observations = {i: [] for i in range(n_seeds)}

    for seed_idx in range(n_seeds):
        grid = initial_states[seed_idx]["grid"]
        n_queries = queries_per_seed
        if seed_idx == n_seeds - 1:
            n_queries = total_budget - queries_used

        viewports = plan_viewports(grid, n_queries, model_pred=base_preds[seed_idx])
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
            total_s = len(result.get("settlements", []))
            print(f"    ({vx},{vy}) {vw}x{vh}: {alive}/{total_s} alive", flush=True)
            time.sleep(0.25)

    from feature_predictor import extract_seeds, load_cache
    training = [s for s in extract_seeds(load_cache()) if s["round_id"] != round_id]
    predictions, global_rates = predict_round(
        round_id, initial_states, all_observations, training
    )
    for seed_idx, pred in enumerate(predictions):
        # Submit
        result = api_submit(round_id, seed_idx, pred)
        print(f"  Seed {seed_idx}: submitted → {result['status']}")

    print(f"\n{'=' * 60}")
    print(f"All {n_seeds} seeds submitted!")
    print(f"Queries used: {queries_used}/{total_budget}")
    print(f"Survival: {global_rates['survival_rate']:.3f}")
    print("=" * 60)


def predict_round(round_id, initial_states, all_observations, training_seeds, *,
                  require_xgb=False):
    """Fit on other rounds and predict from initial terrain and observed windows."""
    if not training_seeds or any(s["round_id"] == round_id for s in training_seeds):
        raise ValueError("Expected training seeds from other rounds only")
    all_seeds = training_seeds
    n_seeds = len(initial_states)
    predictions = []
    # ── Phase 3: Estimate rates + nearest-round matching ───────────
    print(f"\n[4] Estimating rates and finding nearest past rounds...")

    # Pool observations across seeds for rate estimation
    pooled_global = {"n_surv": 0, "n_settl": 0, "n_exp": 0, "n_plains": 0}

    for seed_idx in range(n_seeds):
        grid = initial_states[seed_idx]["grid"]
        glob_rates = estimate_global_rates(all_observations[seed_idx], grid)
        pooled_global["n_surv"] += glob_rates["survival_rate"] * glob_rates["n_settlements"]
        pooled_global["n_settl"] += glob_rates["n_settlements"]
        pooled_global["n_exp"] += glob_rates["expansion_rate"] * glob_rates["n_plains"]
        pooled_global["n_plains"] += glob_rates["n_plains"]

    global_rates = {
        "survival_rate": pooled_global["n_surv"] / max(pooled_global["n_settl"], 1),
        "expansion_rate": pooled_global["n_exp"] / max(pooled_global["n_plains"], 1),
    }
    print(f"    Global survival: {global_rates['survival_rate']:.3f}")
    print(f"    Global expansion: {global_rates['expansion_rate']:.3f}")

    # Find 5 nearest past rounds by observed rates
    from feature_predictor import build_terrain_baseline
    from feature_predictor_v2 import build_feature_lookup_v2

    obs_sig = np.array([global_rates["survival_rate"], global_rates["expansion_rate"]])

    # Compute signatures for each past round from GT
    round_ids_gt = sorted(set(s["round_id"] for s in all_seeds))
    round_sigs = {}
    for rid in round_ids_gt:
        rs = [s for s in all_seeds if s["round_id"] == rid]
        surv = np.mean([np.mean([s["ground_truth"][y, x, 1] + s["ground_truth"][y, x, 2]
                                  for y in range(H) for x in range(W)
                                  if s["initial_grid"][y][x] in (SETTLEMENT, PORT)])
                         for s in rs])
        exp = np.mean([np.mean([s["ground_truth"][y, x, 1] + s["ground_truth"][y, x, 2]
                                 for y in range(H) for x in range(W)
                                 if s["initial_grid"][y][x] in (PLAINS, EMPTY)])
                        for s in rs])
        round_sigs[rid] = np.array([surv, exp])

    dists = sorted([(np.linalg.norm(sig - obs_sig), rid)
                     for rid, sig in round_sigs.items()])
    nearest_5 = set(rid for _, rid in dists[:5])
    nearest_seeds = [s for s in all_seeds if s["round_id"] in nearest_5]

    print(f"    Nearest rounds: {[rid[:8] for _, rid in dists[:5]]}")
    print(f"    Using {len(nearest_seeds)} seeds from nearest 5 rounds")

    # Build regime-matched feature lookups (near-1 + near-5 blend)
    nearest_1_seeds = [s for s in all_seeds if s["round_id"] == dists[0][1]]
    near1_lookup = build_feature_lookup_v2(nearest_1_seeds)

    near_lookup = build_feature_lookup_v2(nearest_seeds)
    near_baseline = build_terrain_baseline(nearest_seeds)

    # ── Phase 4: Key-level Bayesian update from observations ─────────
    print(f"\n[5] Updating feature lookup from observations...")

    from feature_predictor_v2 import extract_features_v2 as _ext_v2
    from feature_predictor_v2 import compute_settlement_distance as _comp_sd
    from feature_predictor_v2 import compute_settlement_clusters as _comp_cl
    from solve_v5 import rescale_prediction

    # Pool observations across all seeds to build per-key empirical updates
    key_obs_counts = defaultdict(lambda: np.zeros(NUM_CLASSES))
    key_obs_n = defaultdict(int)
    for seed_idx in range(n_seeds):
        grid = initial_states[seed_idx]["grid"]
        dm = _comp_sd(grid)
        cm = _comp_cl(grid)
        for obs in all_observations[seed_idx]:
            vx, vy = obs["vx"], obs["vy"]
            for dy, row in enumerate(obs["grid"]):
                for dx, cell in enumerate(row):
                    y, x = vy + dy, vx + dx
                    if y >= H or x >= W:
                        continue
                    if grid[y][x] in (OCEAN, MOUNTAIN):
                        continue
                    key = _ext_v2(x, y, grid, dm, cm)
                    key_obs_counts[key][map_to_class(cell)] += 1
                    key_obs_n[key] += 1

    # Update lookup at key level (ps=80: very light, preserves model prior)
    updated_lookup = dict(near_lookup)
    n_updated = 0
    for key in key_obs_counts:
        if key not in near_lookup or key_obs_n[key] < 2:
            continue
        alpha = near_lookup[key] * 80.0 + key_obs_counts[key]
        updated_lookup[key] = alpha / alpha.sum()
        n_updated += 1
    print(f"    Updated {n_updated}/{len(near_lookup)} feature keys from observations")

    # ── Phase 5: Train regime-conditioned XGBoost on ALL rounds ────
    print(f"\n[6] Training regime-conditioned XGBoost...")

    try:
        from xgboost import XGBRegressor
        from feature_predictor_v2 import compute_settlement_distance as _csd
        from feature_predictor_v2 import compute_settlement_clusters as _ccl

        def _cell_feats(x, y, ig, dm, cm, n_s, n_f, surv_rate, exp_rate):
            t = ig[y][x]
            as_ = af = ao = ap = am = 0
            for dy, dx in [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]:
                nx, ny = x + dx, y + dy
                if 0 <= nx < W and 0 <= ny < H:
                    c = ig[ny][nx]
                    if c in (SETTLEMENT, PORT): as_ += 1
                    elif c == FOREST: af += 1
                    elif c == OCEAN: ao += 1
                    elif c in (PLAINS, EMPTY): ap += 1
                    elif c == MOUNTAIN: am += 1
            tc = {EMPTY:0, OCEAN:0, PLAINS:0, SETTLEMENT:1, PORT:2, RUIN:3, FOREST:4, MOUNTAIN:5}.get(t, 0)
            coastal = 1 if ao > 0 else 0
            dist = min(int(dm[y, x]), 10)
            clust = min(cm[y, x], 10)
            base = [tc, as_, af, ap, am, coastal, dist, clust,
                    n_s, n_f, surv_rate, exp_rate]
            # Interaction terms: capture regime-feature interactions
            interactions = [
                as_ * surv_rate,    # settlement density × survival
                af * surv_rate,     # forest neighbors × survival
                dist * exp_rate,    # distance × expansion
                tc * surv_rate,     # terrain type × survival
                clust * surv_rate,  # cluster size × survival
                as_ * exp_rate,     # settlement neighbors × expansion
                n_s * surv_rate,    # map density × survival
            ]
            return base + interactions

        # Compute GT regime rates for each training round
        round_gt_rates = {}
        for rid in set(s["round_id"] for s in all_seeds):
            rs = [s for s in all_seeds if s["round_id"] == rid]
            sv = np.mean([np.mean([s["ground_truth"][y, x, 1] + s["ground_truth"][y, x, 2]
                                    for y in range(H) for x in range(W)
                                    if s["initial_grid"][y][x] in (SETTLEMENT, PORT)])
                           for s in rs])
            ex = np.mean([np.mean([s["ground_truth"][y, x, 1] + s["ground_truth"][y, x, 2]
                                    for y in range(H) for x in range(W)
                                    if s["initial_grid"][y][x] in (PLAINS, EMPTY)])
                           for s in rs])
            round_gt_rates[rid] = (sv, ex)

        # Train on ALL seeds (not just near-5) with regime rates as features
        X_train = []
        Y_train = []
        for s in all_seeds:
            sg = s["initial_grid"]
            sgt = s["ground_truth"]
            sdm = _csd(sg)
            scm = _ccl(sg)
            ns = sum(1 for y in range(H) for x in range(W) if sg[y][x] in (SETTLEMENT, PORT))
            nf_ = sum(1 for y in range(H) for x in range(W) if sg[y][x] == FOREST)
            sv, ex = round_gt_rates[s["round_id"]]
            for y in range(H):
                for x in range(W):
                    if sg[y][x] not in (OCEAN, MOUNTAIN):
                        X_train.append(_cell_feats(x, y, sg, sdm, scm, ns, nf_, sv, ex))
                        Y_train.append(sgt[y, x])

        X_train = np.array(X_train, dtype=np.float32)
        Y_train = np.array(Y_train, dtype=np.float32)
        xgb_models = []
        for c in range(NUM_CLASSES):
            m = XGBRegressor(n_estimators=250, max_depth=5, learning_rate=0.05,
                             subsample=0.8, verbosity=0)
            m.fit(X_train, Y_train[:, c])
            xgb_models.append(m)
        has_xgb = True
        print(f"    Trained on {len(X_train)} cells from {len(all_seeds)} seeds")
    except Exception as e:
        if require_xgb:
            raise
        has_xgb = False
        xgb_models = None
        print(f"    XGBoost not available: {e}")

    # ── Phase 6: PREDICT ────────────────────────────────────
    print(f"\n[7] Building predictions...")

    from scipy.ndimage import gaussian_filter

    for seed_idx in range(n_seeds):
        grid = initial_states[seed_idx]["grid"]

        # Step 1: Feature lookup prediction (near-1 + near-5 blend)
        pred_near1 = predict_v2_features(grid, near1_lookup, near_baseline)
        pred_near5 = predict_v2_features(grid, updated_lookup, near_baseline)
        pred_lookup = 0.2 * pred_near1 + 0.8 * pred_near5
        pred_lookup = normalize_pred(pred_lookup)

        # Step 2: Rescale lookup only (XGBoost has rates as features — don't double-count)
        pred_rescaled = rescale_prediction(pred_lookup.copy(), grid, global_rates)
        pred_lookup = 0.5 * pred_rescaled + 0.5 * pred_lookup
        pred_lookup = normalize_pred(pred_lookup)

        # Step 5: XGBoost ensemble (if available)
        if has_xgb:
            dm = _csd(grid)
            cm = _ccl(grid)
            ns = sum(1 for y in range(H) for x in range(W) if grid[y][x] in (SETTLEMENT, PORT))
            nf_ = sum(1 for y in range(H) for x in range(W) if grid[y][x] == FOREST)
            X_test = []
            positions = []
            for y in range(H):
                for x in range(W):
                    if grid[y][x] not in (OCEAN, MOUNTAIN):
                        X_test.append(_cell_feats(x, y, grid, dm, cm, ns, nf_,
                                                   global_rates["survival_rate"],
                                                   global_rates["expansion_rate"]))
                        positions.append((x, y))
            X_test = np.array(X_test, dtype=np.float32)

            pred_xgb = np.zeros((H, W, NUM_CLASSES))
            for y in range(H):
                for x in range(W):
                    if grid[y][x] == OCEAN:
                        pred_xgb[y, x, 0] = 1.0
                    elif grid[y][x] == MOUNTAIN:
                        pred_xgb[y, x, 5] = 1.0
            for c in range(NUM_CLASSES):
                pc = xgb_models[c].predict(X_test)
                for i, (x, y) in enumerate(positions):
                    pred_xgb[y, x, c] = max(0, pc[i])
            pred_xgb = normalize_pred(pred_xgb)
            # NO rescaling on XGBoost — it already has rates as features
            # (rescaling would double-count, per Torbjorn's finding)

            # Adaptive blend: more XGBoost for higher ceiling
            near_dist = dists[0][0]
            if near_dist < 0.05:
                xgb_w = 0.50
            elif near_dist < 0.10:
                xgb_w = 0.60
            else:
                xgb_w = 0.70
            pred = (1 - xgb_w) * pred_lookup + xgb_w * pred_xgb
            pred = normalize_pred(pred)
        else:
            pred = pred_lookup

        # Step 6: Spatial smoothing + observation blend (applied ONCE on final pred)
        grid_arr = np.array(grid)
        for c in range(NUM_CLASSES):
            smoothed = gaussian_filter(pred[:, :, c], sigma=0.3)
            for y in range(H):
                for x in range(W):
                    if grid_arr[y, x] not in (OCEAN, MOUNTAIN):
                        pred[y, x, c] = smoothed[y, x]
        pred = normalize_pred(pred)

        pred = bayesian_blend_observations(pred, all_observations[seed_idx],
                                            grid, prior_strength=20.0)

        predictions.append(pred)
    return predictions, global_rates


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backtest", action="store_true", help="Show offline command")
    if parser.parse_args().backtest:
        print("For offline evaluation run python evaluate_v6.py")
    else:
        solve()

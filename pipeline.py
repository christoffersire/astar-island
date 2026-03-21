#!/usr/bin/env python3
"""
Full round orchestrator for Astar Island competition — v5.

Ties together:
  - bayesian_predictor.py — per-cell Dirichlet models
  - viewport_planner.py — viewport placement
  - beta_regime.py — Beta-Binomial continuous regime estimation
  - markov_predictor.py — replay-based transition matrices

v5 improvements over v4:
  1. Beta-Binomial continuous regime detection (replaces discrete regime detector)
  2. Dual endpoint predictors (survival + collapse) with gamma-scaled blending
  3. Spatial smoothing post-processing (+0.7 pts)
  4. Spatial observation propagation (neighbors get discounted updates)
  5. Entropy×importance adaptive viewport selection
"""

import json
import os
import time

import numpy as np
import requests
from scipy.ndimage import gaussian_filter

from bayesian_predictor import (
    BayesianGridPredictor,
    TERRAIN_TO_CLASS,
    NUM_CLASSES,
    W,
    H,
    OCEAN,
    MOUNTAIN,
    SETTLEMENT,
    PORT,
    FOREST,
    PLAINS,
    EMPTY,
    compute_cell_context,
)
from viewport_planner import (
    compute_importance_map,
    greedy_viewport_placement,
    adaptive_viewport_placement,
    allocate_budget,
    identify_dynamic_cells,
)
from feature_predictor import (
    load_cache,
    extract_seeds,
    build_feature_lookup,
    build_terrain_baseline,
    predict_feature_lookup,
    normalize_pred,
)
from feature_predictor_v2 import (
    build_feature_lookup_v2,
    predict_feature_lookup_v2,
)
from collections import defaultdict
from regime_predictor import classify_round_regime
from beta_regime import BetaRegimeEstimator
from markov_predictor import MarkovPredictor

# ── Config ───────────────────────────────────────────────────────────────────

TOKEN = os.environ.get("AINM_TOKEN", "")
BASE = "https://api.ainm.no"
POOL_WEIGHT = 0.13
PRIOR_STRENGTH = 19.2
COVERAGE_FRACTION = 0.3
MIN_FLOOR = 0.035
MAX_FLOOR = 0.05
CALIBRATED_PRIORS_FILE = "calibrated_priors.json"
MARKOV_WEIGHT = 0.4          # blend weight for Markov vs feature lookup (survival only)
MARKOV_WEIGHT_COLLAPSE = 0.0 # don't use Markov for collapse (lookup is better)
SPATIAL_SMOOTH_SIGMA = 0.3   # Gaussian smoothing sigma for post-processing
BLEND_GAMMA = 1.3            # power scaling for blend weight (>1 sharpens extremes)
SPATIAL_PROPAGATION_DISCOUNT = 0.5  # discount per Chebyshev distance for neighbor propagation
RATE_RESCALE = True                 # post-blend rate rescaling (hybrid v5+v5b)
RATE_RESCALE_DAMPING = 0.7          # damping factor: 1.0 = full rescale, 0.0 = no rescale

# Static terrain types that never change
STATIC_TERRAINS = frozenset({OCEAN, MOUNTAIN})

# ── Session ──────────────────────────────────────────────────────────────────

session = requests.Session()
session.headers["Authorization"] = f"Bearer {TOKEN}"


# ── API helpers ──────────────────────────────────────────────────────────────

def get_active_round():
    """GET /astar-island/rounds, find status=='active'."""
    resp = session.get(f"{BASE}/astar-island/rounds")
    resp.raise_for_status()
    for r in resp.json():
        if r.get("status") == "active":
            return r
    raise RuntimeError("No active round")


def get_round_detail(round_id):
    """GET /astar-island/rounds/{round_id}."""
    resp = session.get(f"{BASE}/astar-island/rounds/{round_id}")
    resp.raise_for_status()
    return resp.json()


def get_budget():
    """GET /astar-island/budget."""
    resp = session.get(f"{BASE}/astar-island/budget")
    resp.raise_for_status()
    return resp.json()


def api_simulate(round_id, seed_index, vx, vy, vw=15, vh=15):
    """POST /astar-island/simulate with retry on 429."""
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
    """Save .npy + POST /astar-island/submit with retry on 429."""
    save_dir = os.path.join("data", "runs", round_id)
    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, f"seed_{seed_index}.npy"), prediction)
    print(f"    Saved to data/runs/{round_id[:8]}/seed_{seed_index}.npy")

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


# ── Endpoint prior builder ────────────────────────────────────────────────────

def build_endpoint_prior(grid, lookup, baseline, markov_pred, regime, markov_weight,
                         lookup_v2=None):
    """Build a single endpoint prior from feature lookup + Markov blend.

    Uses v2 features if lookup_v2 is provided, otherwise falls back to v1.
    """
    if lookup_v2 is not None and baseline is not None:
        lookup_pred = predict_feature_lookup_v2(grid, lookup_v2, baseline)
    elif lookup is not None and baseline is not None:
        lookup_pred = predict_feature_lookup(grid, lookup, baseline)
    else:
        lookup_pred = np.full((H, W, NUM_CLASSES), 1.0 / NUM_CLASSES)

    if markov_pred is not None and markov_pred.fitted and markov_weight > 0:
        markov_out = markov_pred.predict(grid, n_steps=50, regime=regime, blend_direct=0.3)
        blended = (1 - markov_weight) * lookup_pred + markov_weight * markov_out
    else:
        blended = lookup_pred

    return normalize_pred(blended)


# ── Spatial smoothing ────────────────────────────────────────────────────────

def spatial_smooth(prediction, initial_grid, sigma=SPATIAL_SMOOTH_SIGMA):
    """Apply light Gaussian spatial smoothing to predictions.

    Only smooths dynamic cells. Static cells (ocean, mountain) are preserved exactly.
    """
    grid = np.asarray(initial_grid)
    result = prediction.copy()

    # Build static mask
    static_mask = np.zeros((H, W), dtype=bool)
    for y in range(H):
        for x in range(W):
            if grid[y, x] in STATIC_TERRAINS:
                static_mask[y, x] = True

    # Smooth each class channel independently
    for cls in range(NUM_CLASSES):
        channel = result[:, :, cls].copy()
        smoothed = gaussian_filter(channel, sigma=sigma)
        # Only apply smoothing to dynamic cells
        channel[~static_mask] = smoothed[~static_mask]
        result[:, :, cls] = channel

    # Re-enforce static cells and normalize
    for y in range(H):
        for x in range(W):
            if grid[y, x] == OCEAN:
                result[y, x] = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            elif grid[y, x] == MOUNTAIN:
                result[y, x] = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]

    return normalize_pred(result)


# ── Spatial observation propagation ──────────────────────────────────────────

_DIRS8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def observe_with_propagation(predictor, vx, vy, vw, vh, obs_grid, initial_grid,
                             discount=SPATIAL_PROPAGATION_DISCOUNT, max_dist=2):
    """Observe viewport and propagate to same-terrain-type neighbors.

    Direct observation: weight 1.0
    Distance 1 neighbors (same terrain): weight = discount
    Distance 2 neighbors (same terrain): weight = discount^2
    """
    grid = np.asarray(initial_grid)

    # First: standard observation (weight 1.0)
    predictor.observe(vx, vy, vw, vh, obs_grid)

    # Then: propagate to neighbors outside the viewport
    for oy in range(vh):
        for ox in range(vw):
            gy = vy + oy
            gx = vx + ox
            if not (0 <= gy < H and 0 <= gx < W):
                continue
            if grid[gy, gx] in STATIC_TERRAINS:
                continue

            raw_terrain = obs_grid[oy][ox]
            cls = TERRAIN_TO_CLASS.get(raw_terrain, 0)
            src_terrain = grid[gy, gx]

            # Propagate to neighbors at distance 1..max_dist
            for dist in range(1, max_dist + 1):
                weight = discount ** dist
                for dy in range(-dist, dist + 1):
                    for dx in range(-dist, dist + 1):
                        if max(abs(dy), abs(dx)) != dist:
                            continue
                        ny, nx = gy + dy, gx + dx
                        if not (0 <= ny < H and 0 <= nx < W):
                            continue
                        # Only propagate to same terrain type
                        if grid[ny, nx] != src_terrain:
                            continue
                        # Skip if this cell is inside the viewport (already observed)
                        if vx <= nx < vx + vw and vy <= ny < vy + vh:
                            continue
                        # Fractional update
                        counts = np.zeros(NUM_CLASSES)
                        counts[cls] = weight
                        predictor.cells[ny][nx].update_batch(counts)


# ── Entropy × importance adaptive viewport ───────────────────────────────────

def entropy_importance_viewport(predictor, initial_grid, num_viewports, vp_size=15):
    """Select viewports by entropy × importance score.

    Better than uncertainty × dynamic mask because it accounts for
    the scoring weight (high-entropy cells matter more for KL score).
    """
    from scipy.signal import convolve2d

    grid = np.asarray(initial_grid)

    # Compute posterior entropy
    ent_map = predictor.get_uncertainty_map()

    # Compute importance (settlement proximity boost)
    imp_map = compute_importance_map(grid)

    # Combined: entropy × importance
    # Cells already observed many times have lower entropy → naturally de-prioritized
    combined = ent_map * imp_map

    kernel = np.ones((vp_size, vp_size), dtype=np.float64)
    viewports = []

    for _ in range(num_viewports):
        scores = convolve2d(combined, kernel, mode='valid')
        idx = np.argmax(scores)
        vy, vx = np.unravel_index(idx, scores.shape)
        viewports.append({'x': int(vx), 'y': int(vy), 'w': vp_size, 'h': vp_size})
        # Reduce (not zero) to allow overlap for depth
        combined[vy:vy + vp_size, vx:vx + vp_size] *= 0.2

    return viewports


# ── Cross-seed pooling ───────────────────────────────────────────────────────

def apply_cross_seed_pooling(predictor, shared_counts, seed_index,
                             own_counts, pool_weight=POOL_WEIGHT):
    """Transfer observations from other seeds into this predictor.

    Args:
        predictor: BayesianGridPredictor for the target seed.
        shared_counts: np.ndarray (H, W, NUM_CLASSES) — sum of all seeds' counts.
        seed_index: int — index of the target seed (to exclude own counts).
        own_counts: np.ndarray (H, W, NUM_CLASSES) — this seed's own counts.
        pool_weight: float — weight applied to other seeds' counts.
    """
    if pool_weight <= 0:
        return

    other_counts = shared_counts - own_counts

    for y in range(predictor.h):
        for x in range(predictor.w):
            cell_other = other_counts[y, x]
            if cell_other.sum() > 0:
                predictor.cells[y][x].update_batch(cell_other * pool_weight)


# ── Calibrated priors I/O ────────────────────────────────────────────────────

def load_calibrated_priors():
    """Load calibrated priors from CALIBRATED_PRIORS_FILE.

    Keys are tuples stored as JSON strings, values are alpha arrays.
    Returns dict or None if file not found.
    """
    if not os.path.exists(CALIBRATED_PRIORS_FILE):
        return None
    with open(CALIBRATED_PRIORS_FILE, "r") as f:
        raw = json.load(f)
    priors = {}
    for key_str, alpha in raw.items():
        key = tuple(json.loads(key_str))
        priors[key] = alpha
    return priors


def save_calibrated_priors(priors):
    """Save calibrated priors to CALIBRATED_PRIORS_FILE.

    Args:
        priors: dict mapping tuple keys to alpha arrays/lists.
    """
    serialisable = {}
    for key, alpha in priors.items():
        key_str = json.dumps(list(key))
        if isinstance(alpha, np.ndarray):
            alpha = alpha.tolist()
        serialisable[key_str] = alpha
    with open(CALIBRATED_PRIORS_FILE, "w") as f:
        json.dump(serialisable, f, indent=2)


# ── Post-round calibration ────────────────────────────────────────────────────

def calibrate_priors_from_ground_truth(initial_grid, ground_truth, alpha_0=3.0):
    """Compute calibrated Dirichlet priors from post-round ground truth.

    Groups cells by (terrain, dist_bucket, adj_forests, is_coastal).
    Returns dict mapping tuple -> alpha array.

    Args:
        initial_grid: 2-D list or array, shape (H, W), raw terrain codes.
        ground_truth: np.ndarray of shape (H, W, NUM_CLASSES) — GT distributions.
        alpha_0: float — total concentration for the Dirichlet prior.

    Returns:
        dict mapping (terrain, dist_bucket, adj_forests, is_coastal) -> np.array of shape (NUM_CLASSES,).
    """
    ground_truth = np.asarray(ground_truth, dtype=np.float64)
    h = len(initial_grid)
    w = len(initial_grid[0]) if h > 0 else 0

    # Accumulate GT distributions per bucket
    bucket_sums = {}
    bucket_counts = {}

    for y in range(h):
        for x in range(w):
            terrain = initial_grid[y][x]
            ctx = compute_cell_context(initial_grid, x, y)

            dist_bucket = min(ctx["dist_to_nearest_settlement"], 10)
            adj_forests = ctx["adjacent_forests"]
            is_coastal = ctx["is_coastal"]

            key = (int(terrain), int(dist_bucket), int(adj_forests), bool(is_coastal))

            if key not in bucket_sums:
                bucket_sums[key] = np.zeros(NUM_CLASSES, dtype=np.float64)
                bucket_counts[key] = 0

            bucket_sums[key] += ground_truth[y, x]
            bucket_counts[key] += 1

    # Convert bucket averages to alpha vectors
    priors = {}
    for key in bucket_sums:
        mean_dist = bucket_sums[key] / bucket_counts[key]
        alpha = mean_dist * alpha_0 + 0.01
        priors[key] = alpha

    return priors


# ── Main solver ──────────────────────────────────────────────────────────────

def estimate_observed_rates(all_observations, initial_states, n_seeds):
    """Pool survival/expansion rates from all viewport observations across seeds."""
    n_surv = n_settl = n_exp = n_plains = 0
    for seed_idx in range(n_seeds):
        grid = np.asarray(initial_states[seed_idx]["grid"])
        for obs in all_observations[seed_idx]:
            vx, vy = obs["vx"], obs["vy"]
            for dy, row in enumerate(obs["grid"]):
                for dx, cell in enumerate(row):
                    y, x = vy + dy, vx + dx
                    if y >= H or x >= W:
                        continue
                    init = grid[y, x]
                    cls = TERRAIN_TO_CLASS.get(cell, 0)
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


def rescale_to_observed_rates(prediction, initial_grid, observed_rates,
                               damping=RATE_RESCALE_DAMPING):
    """Rescale prediction so average survival/expansion rates match observed.

    This is a light post-processing step: compute the ratio between observed
    and predicted rates, then scale settlement probabilities accordingly.
    Damping < 1.0 reduces the correction to avoid over-adjusting.
    """
    grid = np.asarray(initial_grid)
    pred = prediction.copy()

    obs_surv = observed_rates["survival_rate"]
    obs_exp = observed_rates["expansion_rate"]

    # Compute model's predicted average rates
    surv_probs, exp_probs = [], []
    for y in range(H):
        for x in range(W):
            t = grid[y, x]
            p_settl = pred[y, x, 1] + pred[y, x, 2]
            if t in (SETTLEMENT, PORT):
                surv_probs.append(p_settl)
            elif t in (PLAINS, EMPTY):
                exp_probs.append(p_settl)

    model_surv = np.mean(surv_probs) if surv_probs else 0.3
    model_exp = np.mean(exp_probs) if exp_probs else 0.1

    # Compute and damp scale factors
    surv_scale = (obs_surv / model_surv) if model_surv > 0.001 else 1.0
    surv_scale = 1.0 + damping * (surv_scale - 1.0)
    surv_scale = np.clip(surv_scale, 0.1, 5.0)

    exp_scale = (obs_exp / model_exp) if model_exp > 0.001 else 1.0
    exp_scale = 1.0 + damping * (exp_scale - 1.0)
    exp_scale = np.clip(exp_scale, 0.1, 5.0)

    # Apply rescaling
    for y in range(H):
        for x in range(W):
            t = grid[y, x]
            if t in (OCEAN, MOUNTAIN):
                continue

            p = pred[y, x].copy()
            if t in (SETTLEMENT, PORT):
                scale = surv_scale
            elif t in (PLAINS, EMPTY):
                scale = exp_scale
            elif t == FOREST:
                scale = exp_scale  # forests follow expansion dynamics
            else:
                continue

            # Scale settlement+port probability
            p[1] *= scale
            p[2] *= scale
            # Renormalize
            p = np.maximum(p, MIN_FLOOR)
            p /= p.sum()
            pred[y, x] = p

    return pred


def solve():
    """Main pipeline orchestrator — v5.

    1. Fetch active round, initial states, budget
    2. Build survival + collapse endpoint priors
    3. Create shared BetaRegimeEstimator
    4. Create dual BayesianGridPredictors per seed
    5. Allocate full budget across seeds
    6. Query loop: dual updates + regime estimation
    7. Cross-seed pooling
    8. Generate blended predictions and submit
    """
    print("=" * 60)
    print("ASTAR ISLAND PIPELINE v5")
    print("  Beta-Binomial dual-prior + spatial smooth + propagation")
    print("=" * 60)

    # ── Step 1: Fetch round info ──────────────────────────────────────────
    print("\n[1] Fetching active round...")
    round_info = get_active_round()
    round_id = round_info["id"]
    detail = get_round_detail(round_id)
    initial_states = detail["initial_states"]
    budget = get_budget()
    queries_left = budget["queries_max"] - budget["queries_used"]
    n_seeds = len(initial_states)

    print(f"    Round: {round_id}")
    print(f"    Seeds: {n_seeds}, Budget: {queries_left} queries")

    # ── Step 2: Build endpoint priors (survival + collapse) ───────────────
    print("\n[2] Building endpoint priors (feature lookup + Markov)...")
    gt_cache_path = os.path.join("data", "ground_truth_cache.json")
    survival_lookup = collapse_lookup = None
    survival_lookup_v2 = collapse_lookup_v2 = None
    survival_baseline = collapse_baseline = None
    mu_surv = 0.40
    mu_coll = 0.04
    markov_pred = None

    if os.path.exists(gt_cache_path):
        cache = load_cache(gt_cache_path)
        all_seeds = extract_seeds(cache)
        if all_seeds:
            rounds_by_id = defaultdict(list)
            for s in all_seeds:
                rounds_by_id[s["round_id"]].append(s)

            survival_seeds, collapse_seeds = [], []
            surv_rates, coll_rates = [], []
            for round_id_key, round_seeds in rounds_by_id.items():
                regime, surv_rate = classify_round_regime(round_seeds)
                if regime == "collapse":
                    collapse_seeds.extend(round_seeds)
                    coll_rates.append(surv_rate)
                else:
                    survival_seeds.extend(round_seeds)
                    surv_rates.append(surv_rate)

            if survival_seeds:
                survival_lookup = build_feature_lookup(survival_seeds)
                survival_lookup_v2 = build_feature_lookup_v2(survival_seeds)
                survival_baseline = build_terrain_baseline(survival_seeds)
            if collapse_seeds:
                collapse_lookup = build_feature_lookup(collapse_seeds)
                collapse_lookup_v2 = build_feature_lookup_v2(collapse_seeds)
                collapse_baseline = build_terrain_baseline(collapse_seeds)

            if surv_rates:
                mu_surv = float(np.mean(surv_rates))
            if coll_rates:
                mu_coll = float(np.mean(coll_rates))

            print(f"    Survival model: {len(survival_seeds)} seeds, mu_surv={mu_surv:.3f}")
            print(f"    Collapse model: {len(collapse_seeds)} seeds, mu_coll={mu_coll:.3f}")
    else:
        print("    No cached ground truth — using domain-knowledge priors only")

    # Markov predictor from replay data
    replay_dir = os.path.join("data", "replays")
    if os.path.exists(replay_dir):
        markov_pred = MarkovPredictor()
        markov_pred.fit(replay_dir)
        if markov_pred.fitted:
            print(f"    Markov predictor fitted from replays")

    # ── Step 3: Create shared regime estimator ────────────────────────────
    print(f"\n[3] BetaRegimeEstimator (mu_surv={mu_surv:.3f}, mu_coll={mu_coll:.3f}, gamma={BLEND_GAMMA})...")
    regime_estimator = BetaRegimeEstimator(
        mu_surv=mu_surv, mu_coll=mu_coll, gamma=BLEND_GAMMA,
    )

    # ── Step 4: Build dual BayesianGridPredictors per seed ────────────────
    print(f"\n[4] Building dual Bayesian predictors for {n_seeds} seeds "
          f"(prior_strength={PRIOR_STRENGTH})...")
    survival_predictors = []
    collapse_predictors = []

    for seed_idx in range(n_seeds):
        grid = initial_states[seed_idx]["grid"]

        surv_prior = build_endpoint_prior(
            grid, survival_lookup, survival_baseline,
            markov_pred, "survival", MARKOV_WEIGHT,
            lookup_v2=survival_lookup_v2,
        )
        surv_predictor = BayesianGridPredictor(
            grid, prior_predictions=surv_prior, prior_strength=PRIOR_STRENGTH,
        )
        survival_predictors.append(surv_predictor)

        coll_prior = build_endpoint_prior(
            grid, collapse_lookup, collapse_baseline,
            markov_pred, "collapse", MARKOV_WEIGHT_COLLAPSE,
            lookup_v2=collapse_lookup_v2,
        )
        coll_predictor = BayesianGridPredictor(
            grid, prior_predictions=coll_prior, prior_strength=PRIOR_STRENGTH,
        )
        collapse_predictors.append(coll_predictor)

        print(f"    [Seed {seed_idx}] Dual predictors initialized")

    # ── Step 5: Allocate full budget across seeds ─────────────────────────
    print(f"\n[5] Allocating {queries_left} queries across {n_seeds} seeds...")
    grids = [initial_states[i]["grid"] for i in range(n_seeds)]
    seed_budgets = allocate_budget(grids, total_budget=queries_left)
    print(f"    Budgets: {seed_budgets}")

    # ── Step 6: Initialise shared counts for cross-seed pooling ───────────
    grid_h, grid_w = H, W
    shared_counts = np.zeros((grid_h, grid_w, NUM_CLASSES), dtype=np.float64)
    per_seed_counts = [
        np.zeros((grid_h, grid_w, NUM_CLASSES), dtype=np.float64)
        for _ in range(n_seeds)
    ]

    # ── Step 7: Query loop — dual updates + regime estimation ─────────────
    all_observations = {i: [] for i in range(n_seeds)}
    print(f"\n[6] Running queries (all dual-update)...")

    for seed_idx in range(n_seeds):
        seed_budget = seed_budgets[seed_idx]
        if seed_budget <= 0:
            print(f"  [Seed {seed_idx}] No budget, skipping queries")
            continue

        grid = initial_states[seed_idx]["grid"]

        n_coverage = max(1, int(seed_budget * COVERAGE_FRACTION))
        n_adaptive = seed_budget - n_coverage

        print(f"  [Seed {seed_idx}] Budget: {seed_budget} "
              f"(coverage={n_coverage}, adaptive={n_adaptive})")

        # Phase 1: greedy placement on importance map
        imp_map = compute_importance_map(grid)
        coverage_vps = greedy_viewport_placement(imp_map, num_viewports=n_coverage)

        for vp in coverage_vps:
            vx, vy, vw, vh = vp['x'], vp['y'], vp['w'], vp['h']
            vw = min(vw, W - vx)
            vh = min(vh, H - vy)
            result = api_simulate(round_id, seed_idx, vx, vy, vw, vh)
            obs_grid = result["grid"]
            all_observations[seed_idx].append(
                {"vx": vx, "vy": vy, "vw": vw, "vh": vh, "grid": obs_grid})

            # Update BOTH predictors
            observe_with_propagation(
                survival_predictors[seed_idx], vx, vy, vw, vh, obs_grid, grid,
            )
            observe_with_propagation(
                collapse_predictors[seed_idx], vx, vy, vw, vh, obs_grid, grid,
            )

            # Update shared regime estimator
            regime_estimator.update_from_viewport(obs_grid, grid, vx, vy, vw, vh)

            # Update counts for cross-seed pooling
            for oy in range(len(obs_grid)):
                for ox in range(len(obs_grid[0])):
                    gy = vy + oy
                    gx = vx + ox
                    if 0 <= gy < grid_h and 0 <= gx < grid_w:
                        raw_terrain = obs_grid[oy][ox]
                        cls = TERRAIN_TO_CLASS.get(raw_terrain, 0)
                        shared_counts[gy, gx, cls] += 1.0
                        per_seed_counts[seed_idx][gy, gx, cls] += 1.0

            queries_left -= 1
            time.sleep(0.25)

        # Phase 2: entropy x importance adaptive viewport selection
        if n_adaptive > 0:
            adaptive_vps = entropy_importance_viewport(
                survival_predictors[seed_idx], grid, num_viewports=n_adaptive,
            )

            for vp in adaptive_vps:
                vx, vy, vw, vh = vp['x'], vp['y'], vp['w'], vp['h']
                vw = min(vw, W - vx)
                vh = min(vh, H - vy)
                result = api_simulate(round_id, seed_idx, vx, vy, vw, vh)
                obs_grid = result["grid"]
                all_observations[seed_idx].append(
                    {"vx": vx, "vy": vy, "vw": vw, "vh": vh, "grid": obs_grid})

                observe_with_propagation(
                    survival_predictors[seed_idx], vx, vy, vw, vh, obs_grid, grid,
                )
                observe_with_propagation(
                    collapse_predictors[seed_idx], vx, vy, vw, vh, obs_grid, grid,
                )

                regime_estimator.update_from_viewport(obs_grid, grid, vx, vy, vw, vh)

                for oy in range(len(obs_grid)):
                    for ox in range(len(obs_grid[0])):
                        gy = vy + oy
                        gx = vx + ox
                        if 0 <= gy < grid_h and 0 <= gx < grid_w:
                            raw_terrain = obs_grid[oy][ox]
                            cls = TERRAIN_TO_CLASS.get(raw_terrain, 0)
                            shared_counts[gy, gx, cls] += 1.0
                            per_seed_counts[seed_idx][gy, gx, cls] += 1.0

                queries_left -= 1
                time.sleep(0.25)

    print(f"    Regime estimate: {regime_estimator}")

    # ── Step 8: Cross-seed pooling (both predictor sets) ──────────────────
    print(f"\n[7] Cross-seed pooling (weight={POOL_WEIGHT})...")
    for seed_idx in range(n_seeds):
        apply_cross_seed_pooling(
            survival_predictors[seed_idx], shared_counts, seed_idx,
            per_seed_counts[seed_idx], pool_weight=POOL_WEIGHT,
        )
        apply_cross_seed_pooling(
            collapse_predictors[seed_idx], shared_counts, seed_idx,
            per_seed_counts[seed_idx], pool_weight=POOL_WEIGHT,
        )

    # ── Step 9: Estimate observed rates (pooled across seeds) ───────────
    observed_rates = estimate_observed_rates(
        all_observations, initial_states, n_seeds,
    )
    print(f"\n[8] Observed rates: survival={observed_rates['survival_rate']:.3f} "
          f"({observed_rates['n_settlements']} cells), "
          f"expansion={observed_rates['expansion_rate']:.4f} "
          f"({observed_rates['n_plains']} cells)")

    # ── Step 10: Generate blended predictions, rescale, smooth, submit ────
    blend_w = regime_estimator.blend_weight()
    print(f"\n[9] Generating predictions (blend_weight={blend_w:.3f}, "
          f"theta={regime_estimator.mean():.3f}, "
          f"rate_rescale={RATE_RESCALE}, "
          f"spatial smooth sigma={SPATIAL_SMOOTH_SIGMA})...")

    for seed_idx in range(n_seeds):
        surv_pred = survival_predictors[seed_idx].predict_all_adaptive_floor(
            MIN_FLOOR, MAX_FLOOR
        )
        coll_pred = collapse_predictors[seed_idx].predict_all_adaptive_floor(
            MIN_FLOOR, MAX_FLOOR
        )

        prediction = blend_w * surv_pred + (1 - blend_w) * coll_pred

        # Rate rescaling: adjust survival/expansion probs to match observed rates
        if RATE_RESCALE:
            prediction = rescale_to_observed_rates(
                prediction, initial_states[seed_idx]["grid"],
                observed_rates, damping=RATE_RESCALE_DAMPING,
            )

        grid = initial_states[seed_idx]["grid"]
        prediction = spatial_smooth(prediction, grid, sigma=SPATIAL_SMOOTH_SIGMA)

        prediction = np.maximum(prediction, MIN_FLOOR)
        prediction /= prediction.sum(axis=-1, keepdims=True)

        print(f"  [Seed {seed_idx}] Submitting...")
        result = api_submit(round_id, seed_idx, prediction)
        print(f"    -> {result}")

    # ── Done ──────────────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(f"All {n_seeds} seeds submitted!")
    print(f"Queries used: {budget['queries_max'] - queries_left}/{budget['queries_max']}")
    print(f"Strategy: v5 — Beta-Binomial dual-prior (gamma={BLEND_GAMMA}) + spatial smooth")
    print(f"Regime: theta={regime_estimator.mean():.3f}, blend={blend_w:.3f}")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Astar Island Pipeline v5 — Beta-Binomial dual-prior")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print configuration without executing queries")
    parser.add_argument("--pool-weight", type=float, default=POOL_WEIGHT,
                        help=f"Cross-seed pooling weight (default: {POOL_WEIGHT})")
    parser.add_argument("--coverage-fraction", type=float, default=COVERAGE_FRACTION,
                        help=f"Fraction of budget for coverage phase (default: {COVERAGE_FRACTION})")
    parser.add_argument("--prior-strength", type=float, default=PRIOR_STRENGTH,
                        help=f"Dirichlet prior concentration (default: {PRIOR_STRENGTH})")
    args = parser.parse_args()

    if args.dry_run:
        print("DRY RUN — showing configuration only")
        print(f"  Pool weight: {args.pool_weight}")
        print(f"  Prior strength: {args.prior_strength}")
        print(f"  Coverage fraction: {args.coverage_fraction}")
        print(f"  Floor range: [{MIN_FLOOR}, {MAX_FLOOR}]")
        print(f"  Blend gamma: {BLEND_GAMMA}")
    else:
        POOL_WEIGHT = args.pool_weight
        COVERAGE_FRACTION = args.coverage_fraction
        PRIOR_STRENGTH = args.prior_strength
        solve()

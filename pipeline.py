#!/usr/bin/env python3
"""
Full round orchestrator for Astar Island competition — v4.

Ties together:
  - bayesian_predictor.py — per-cell Dirichlet models
  - viewport_planner.py — viewport placement
  - regime_predictor.py — regime detection
  - markov_predictor.py — replay-based transition matrices

v4 improvements over v3:
  1. Markov+Lookup blended prior (Markov is strongest individual model)
  2. Soft regime blending (prevents catastrophic misclassification)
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
from regime_predictor import (
    detect_regime_from_observations,
    select_regime_detection_viewports,
    RegimePredictor,
)
from regime_adjust import adjust_prior_to_regime
from markov_predictor import MarkovPredictor

# ── Config ───────────────────────────────────────────────────────────────────

TOKEN = os.environ.get("AINM_TOKEN", "")
BASE = "https://api.ainm.no"
DETECTION_QUERIES = 5
POOL_WEIGHT = 0.13
PRIOR_STRENGTH = 19.2
COVERAGE_FRACTION = 0.3
MIN_FLOOR = 0.035
MAX_FLOOR = 0.05
CALIBRATED_PRIORS_FILE = "calibrated_priors.json"
MARKOV_WEIGHT = 0.4          # blend weight for Markov vs feature lookup (survival only)
MARKOV_WEIGHT_COLLAPSE = 0.0 # don't use Markov for collapse (lookup is better)
SPATIAL_SMOOTH_SIGMA = 0.3   # Gaussian smoothing sigma for post-processing
COLLAPSE_FLOOR = 0.05        # minimum weight for collapse model in soft blend
SPATIAL_PROPAGATION_DISCOUNT = 0.5  # discount per Chebyshev distance for neighbor propagation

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


# ── Markov + Lookup blended prior ─────────────────────────────────────────────

def build_blended_prior(grid, regime_predictor, markov_predictor,
                        regime, confidence, stats,
                        markov_weight=MARKOV_WEIGHT):
    """Build a blended prior from feature lookup and Markov chain predictions.

    Returns (H, W, NUM_CLASSES) probability array.
    """
    # Feature lookup prior (regime-conditional)
    if regime_predictor is not None:
        lookup_pred = regime_predictor.predict(grid, regime=regime, confidence=confidence)
        if regime in ("collapse", "survival") and confidence > 0.3:
            lookup_pred = adjust_prior_to_regime(lookup_pred, grid, stats)
    else:
        lookup_pred = np.full((H, W, NUM_CLASSES), 1.0 / NUM_CLASSES)

    # Markov chain prior
    if markov_predictor is not None and markov_predictor.fitted:
        markov_pred = markov_predictor.predict(
            grid, n_steps=50, regime=regime,
            blend_direct=0.3,
        )
        # Blend: (1-w)*lookup + w*markov
        blended = (1 - markov_weight) * lookup_pred + markov_weight * markov_pred
    else:
        blended = lookup_pred

    return normalize_pred(blended)


# ── Soft regime blending ─────────────────────────────────────────────────────

def build_soft_regime_prior(grid, regime_predictor, markov_predictor,
                            regime, confidence, stats,
                            collapse_floor=COLLAPSE_FLOOR):
    """Build prior using soft regime blending to prevent catastrophic misclassification.

    Even when confident about survival, blend in collapse_floor weight from
    the collapse model. This caps the downside when detection is wrong.
    """
    if regime_predictor is None:
        return build_blended_prior(grid, regime_predictor, markov_predictor,
                                   regime, confidence, stats)

    # Get predictions for both regimes (Markov only for survival)
    survival_pred = build_blended_prior(
        grid, regime_predictor, markov_predictor,
        "survival", 1.0, stats, markov_weight=MARKOV_WEIGHT,
    )
    collapse_pred = build_blended_prior(
        grid, regime_predictor, markov_predictor,
        "collapse", 1.0, stats, markov_weight=MARKOV_WEIGHT_COLLAPSE,
    )

    # Compute regime weights with floor
    if regime == "collapse":
        w_collapse = max(confidence, collapse_floor)
    elif regime == "survival":
        w_collapse = max(1.0 - confidence, collapse_floor)
    else:
        w_collapse = 0.5  # uncertain — equal blend

    w_survival = 1.0 - w_collapse

    blended = w_survival * survival_pred + w_collapse * collapse_pred
    print(f"      Soft blend: survival={w_survival:.2f}, collapse={w_collapse:.2f}")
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

def solve():
    """Main pipeline orchestrator.

    1. Fetch active round, initial states, budget
    2. Load calibrated priors if available
    3. Regime detection: 5 queries on seed 0
    4. Build BayesianGridPredictor per seed (with calibrated_priors)
    5. Feed regime detection observations into seed 0's predictor
    6. Allocate remaining budget across seeds
    7. Track shared_counts and per_seed_counts for cross-seed pooling
    8. Two-phase queries per seed
    9. Cross-seed pooling for all seeds
    10. Generate predictions and submit
    """
    print("=" * 60)
    print("ASTAR ISLAND PIPELINE")
    print("  bayesian predictor + viewport planner + regime detection")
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

    # ── Step 2: Build per-regime feature-lookup + Markov priors ─────────
    print("\n[2] Building per-regime priors (feature lookup + Markov)...")
    gt_cache_path = os.path.join("data", "ground_truth_cache.json")
    regime_predictor = None
    markov_pred = None

    if os.path.exists(gt_cache_path):
        cache = load_cache(gt_cache_path)
        all_seeds = extract_seeds(cache)
        if all_seeds:
            regime_predictor = RegimePredictor()
            regime_predictor.train(all_seeds)
            print(f"    Trained per-regime lookup from {len(all_seeds)} seeds")

    # Markov predictor from replay data
    replay_dir = os.path.join("data", "replays")
    if os.path.exists(replay_dir):
        markov_pred = MarkovPredictor()
        markov_pred.fit(replay_dir)
        if markov_pred.fitted:
            print(f"    Markov predictor fitted from replays")
    if regime_predictor is None:
        print("    No cached ground truth — using domain-knowledge priors only")

    # ── Step 3: Regime detection on seed 0 ────────────────────────────────
    print(f"\n[3] Regime detection ({DETECTION_QUERIES} queries on seed 0)...")
    seed0_grid = initial_states[0]["grid"]
    viewports = select_regime_detection_viewports(
        seed0_grid, n_viewports=DETECTION_QUERIES
    )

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

    regime, confidence, stats = detect_regime_from_observations(
        detection_obs, seed0_grid
    )
    print(f"    Regime: {regime} (confidence={confidence:.2f})")
    if stats:
        for k, v in stats.items():
            if isinstance(v, float):
                print(f"      {k}: {v:.3f}")

    # ── Step 4: Build BayesianGridPredictor per seed ──────────────────────
    print(f"\n[4] Building Bayesian predictors for {n_seeds} seeds "
          f"(prior_strength={PRIOR_STRENGTH}, markov_weight={MARKOV_WEIGHT})...")
    predictors = []
    for seed_idx in range(n_seeds):
        grid = initial_states[seed_idx]["grid"]

        # Soft regime blending: Markov + Lookup, hedged across regimes
        prior_pred = build_soft_regime_prior(
            grid, regime_predictor, markov_pred,
            regime, confidence, stats,
            collapse_floor=COLLAPSE_FLOOR,
        )
        print(f"    [Seed {seed_idx}] Soft-blended {regime} prior "
              f"(confidence={confidence:.2f})")

        predictor = BayesianGridPredictor(
            grid,
            prior_predictions=prior_pred,
            prior_strength=PRIOR_STRENGTH,
        )
        predictors.append(predictor)

    # ── Step 5: Feed regime detection obs into seed 0's predictor ─────────
    print("\n[5] Feeding regime detection observations into seed 0 "
          "(with spatial propagation)...")
    for obs in detection_obs:
        observe_with_propagation(
            predictors[0], obs["vx"], obs["vy"], obs["vw"], obs["vh"],
            obs["grid"], initial_states[0]["grid"],
        )

    # ── Step 6: Allocate remaining budget across seeds ────────────────────
    print(f"\n[6] Allocating {queries_left} remaining queries across {n_seeds} seeds...")
    grids = [initial_states[i]["grid"] for i in range(n_seeds)]
    seed_budgets = allocate_budget(grids, total_budget=queries_left)
    print(f"    Budgets: {seed_budgets}")

    # ── Step 7: Initialise shared and per-seed counts ─────────────────────
    grid_h = predictors[0].h
    grid_w = predictors[0].w
    shared_counts = np.zeros((grid_h, grid_w, NUM_CLASSES), dtype=np.float64)
    per_seed_counts = [
        np.zeros((grid_h, grid_w, NUM_CLASSES), dtype=np.float64)
        for _ in range(n_seeds)
    ]

    # Add regime detection observations to seed 0's counts
    for obs in detection_obs:
        vx, vy = obs["vx"], obs["vy"]
        obs_grid = obs["grid"]
        for oy in range(len(obs_grid)):
            for ox in range(len(obs_grid[0])):
                gy = vy + oy
                gx = vx + ox
                if 0 <= gy < grid_h and 0 <= gx < grid_w:
                    raw_terrain = obs_grid[oy][ox]
                    cls = TERRAIN_TO_CLASS.get(raw_terrain, 0)
                    shared_counts[gy, gx, cls] += 1.0
                    per_seed_counts[0][gy, gx, cls] += 1.0

    # ── Step 8: Two-phase queries per seed ────────────────────────────────
    print(f"\n[7] Running two-phase queries per seed...")

    for seed_idx in range(n_seeds):
        seed_budget = seed_budgets[seed_idx]
        if seed_budget <= 0:
            print(f"  [Seed {seed_idx}] No budget, skipping queries")
            continue

        grid = initial_states[seed_idx]["grid"]
        predictor = predictors[seed_idx]

        # Phase 1: Coverage viewports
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
            observe_with_propagation(
                predictor, vx, vy, vw, vh, result["grid"], grid,
            )

            # Update counts
            for oy in range(len(result["grid"])):
                for ox in range(len(result["grid"][0])):
                    gy = vy + oy
                    gx = vx + ox
                    if 0 <= gy < grid_h and 0 <= gx < grid_w:
                        raw_terrain = result["grid"][oy][ox]
                        cls = TERRAIN_TO_CLASS.get(raw_terrain, 0)
                        shared_counts[gy, gx, cls] += 1.0
                        per_seed_counts[seed_idx][gy, gx, cls] += 1.0

            queries_left -= 1
            time.sleep(0.25)

        # Phase 2: entropy × importance adaptive viewport selection
        if n_adaptive > 0:
            adaptive_vps = entropy_importance_viewport(
                predictor, grid, num_viewports=n_adaptive,
            )

            for vp in adaptive_vps:
                vx, vy, vw, vh = vp['x'], vp['y'], vp['w'], vp['h']
                vw = min(vw, W - vx)
                vh = min(vh, H - vy)
                result = api_simulate(round_id, seed_idx, vx, vy, vw, vh)
                observe_with_propagation(
                    predictor, vx, vy, vw, vh, result["grid"], grid,
                )

                # Update counts
                for oy in range(len(result["grid"])):
                    for ox in range(len(result["grid"][0])):
                        gy = vy + oy
                        gx = vx + ox
                        if 0 <= gy < grid_h and 0 <= gx < grid_w:
                            raw_terrain = result["grid"][oy][ox]
                            cls = TERRAIN_TO_CLASS.get(raw_terrain, 0)
                            shared_counts[gy, gx, cls] += 1.0
                            per_seed_counts[seed_idx][gy, gx, cls] += 1.0

                queries_left -= 1
                time.sleep(0.25)

    # ── Step 9: Cross-seed pooling ────────────────────────────────────────
    print(f"\n[8] Cross-seed pooling (weight={POOL_WEIGHT})...")
    for seed_idx in range(n_seeds):
        apply_cross_seed_pooling(
            predictors[seed_idx], shared_counts, seed_idx,
            per_seed_counts[seed_idx], pool_weight=POOL_WEIGHT,
        )

    # ── Step 10: Generate predictions, smooth, and submit ──────────────
    print(f"\n[9] Generating predictions (spatial smooth σ={SPATIAL_SMOOTH_SIGMA})...")
    for seed_idx in range(n_seeds):
        prediction = predictors[seed_idx].predict_all_adaptive_floor(
            MIN_FLOOR, MAX_FLOOR
        )

        # Spatial smoothing post-processing
        grid = initial_states[seed_idx]["grid"]
        prediction = spatial_smooth(prediction, grid, sigma=SPATIAL_SMOOTH_SIGMA)

        # Re-enforce floors after smoothing
        prediction = np.maximum(prediction, MIN_FLOOR)
        prediction /= prediction.sum(axis=-1, keepdims=True)

        print(f"  [Seed {seed_idx}] Submitting...")
        result = api_submit(round_id, seed_idx, prediction)
        print(f"    -> {result}")

    # ── Done ──────────────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print(f"All {n_seeds} seeds submitted!")
    print(f"Queries used: {budget['queries_max'] - queries_left}/{budget['queries_max']}")
    print(f"Strategy: v4 — Markov+Lookup soft-regime + spatial smooth + propagation")
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Astar Island Pipeline v4 — Markov+Lookup soft-regime")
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
        print(f"  Detection queries: {DETECTION_QUERIES}")
    else:
        POOL_WEIGHT = args.pool_weight
        COVERAGE_FRACTION = args.coverage_fraction
        PRIOR_STRENGTH = args.prior_strength
        solve()

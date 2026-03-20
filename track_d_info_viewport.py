#!/usr/bin/env python3
"""
Track D: Information-theoretic viewport planning for Astar Island.

Replaces heuristic convolution-based viewport placement with Expected
Information Gain (EIG) maximisation.  The key idea: each viewport query
reveals stochastic terrain outcomes.  We should query the viewport whose
observation will reduce our prediction uncertainty THE MOST, weighted by
the competition scoring function (entropy-weighted KL divergence).

Components:
  1. EIG viewport selection via Monte Carlo approximation
  2. Entropy-weighted information gain (score-aware)
  3. Sequential planning with posterior updates (diminishing returns)
  4. Cross-seed budget allocation
  5. Backtesting framework comparing heuristic vs info-theoretic placement

Deps: numpy, scipy
Usage: python track_d_info_viewport.py
"""

import json
import time
import numpy as np
from collections import defaultdict
from scipy.signal import convolve2d

# ── Constants ────────────────────────────────────────────────────────────────

NUM_CLASSES = 6
W, H = 40, 40
VP_MAX = 15
MIN_PROB = 0.01

# Terrain codes
OCEAN = 10
PLAINS = 11
EMPTY = 0
SETTLEMENT = 1
PORT = 2
RUIN = 3
FOREST = 4
MOUNTAIN = 5

TERRAIN_TO_CLASS = {0: 0, 10: 0, 11: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}
CLASS_TO_TERRAIN = {0: 11, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}

_DIRS8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


# ══════════════════════════════════════════════════════════════════════════════
# Data loading (self-contained — no imports from feature_predictor)
# ══════════════════════════════════════════════════════════════════════════════

def load_cache(path="data/ground_truth_cache.json"):
    with open(path) as f:
        return json.load(f)


def extract_seeds(cache):
    """Flatten cache into list of seed dicts."""
    seeds = []
    for rnd in cache["rounds"]:
        for seed in rnd["seeds"]:
            if seed.get("ground_truth") is None or seed.get("initial_grid") is None:
                continue
            ig = seed["initial_grid"]
            if isinstance(ig, dict) and "grid" in ig:
                ig = ig["grid"]
            seeds.append({
                "initial_grid": ig,
                "ground_truth": np.array(seed["ground_truth"]),
                "round_id": rnd["round_id"],
                "seed_index": seed.get("seed_index", 0),
            })
    return seeds


# ══════════════════════════════════════════════════════════════════════════════
# Scoring (identical to competition formula)
# ══════════════════════════════════════════════════════════════════════════════

def entropy_vec(p):
    """Shannon entropy, vectorized over last axis."""
    p_safe = np.maximum(p, 1e-10)
    return -np.sum(p_safe * np.log(p_safe), axis=-1)


def kl_divergence(p, q):
    """KL(p || q), vectorized over last axis."""
    p_safe = np.maximum(p, 1e-10)
    q_safe = np.maximum(q, 1e-10)
    return np.sum(p_safe * np.log(p_safe / q_safe), axis=-1)


def weighted_kl_score(ground_truth, prediction):
    """Competition score: 100 * exp(-3 * weighted_KL). Range [0, 100]."""
    kl = kl_divergence(ground_truth, prediction)
    ent = entropy_vec(ground_truth)
    mask = ent > 0.01
    if mask.sum() == 0:
        return 100.0
    weighted_kl = np.average(kl[mask], weights=ent[mask])
    return float(max(0.0, min(100.0, 100.0 * np.exp(-3.0 * weighted_kl))))


def normalize_pred(pred, floor=MIN_PROB):
    """Enforce probability floor and renormalize."""
    pred = np.maximum(pred, floor)
    pred /= pred.sum(axis=-1, keepdims=True)
    return pred


# ══════════════════════════════════════════════════════════════════════════════
# Feature-based prior (lightweight inline version)
# ══════════════════════════════════════════════════════════════════════════════

def build_feature_lookup(seeds):
    """Build lookup: (terrain, adj_settlement_bin, adj_forest_bin, coastal) -> mean GT."""
    accum = defaultdict(lambda: np.zeros(NUM_CLASSES))
    counts = defaultdict(int)

    for seed in seeds:
        grid = seed["initial_grid"]
        gt = seed["ground_truth"]
        for y in range(H):
            for x in range(W):
                key = _cell_feature_key(x, y, grid)
                accum[key] += gt[y, x]
                counts[key] += 1

    lookup = {}
    for key in accum:
        lookup[key] = accum[key] / counts[key]
    return lookup


def build_terrain_baseline(seeds):
    """Mean GT distribution per initial terrain type."""
    accum = defaultdict(lambda: np.zeros(NUM_CLASSES))
    counts = defaultdict(int)
    for seed in seeds:
        grid = np.array(seed["initial_grid"])
        gt = seed["ground_truth"]
        for y in range(H):
            for x in range(W):
                t = grid[y, x]
                accum[t] += gt[y, x]
                counts[t] += 1
    return {t: accum[t] / counts[t] for t in accum}


def _cell_feature_key(x, y, grid):
    terrain = grid[y][x]
    adj_s, adj_f, adj_o = 0, 0, 0
    for dy, dx in _DIRS8:
        nx, ny = x + dx, y + dy
        if 0 <= nx < W and 0 <= ny < H:
            c = grid[ny][nx]
            if c in (SETTLEMENT, PORT):
                adj_s += 1
            elif c == FOREST:
                adj_f += 1
            elif c == OCEAN:
                adj_o += 1
    return (terrain, min(adj_s, 3), min(adj_f, 4), 1 if adj_o > 0 else 0)


def predict_feature_lookup(initial_grid, lookup, terrain_baseline):
    """Predict using hierarchical feature lookup."""
    pred = np.zeros((H, W, NUM_CLASSES))
    for y in range(H):
        for x in range(W):
            key = _cell_feature_key(x, y, initial_grid)
            if key in lookup:
                pred[y, x] = lookup[key]
            else:
                t, adj_s, adj_f, coastal = key
                for fb in [(t, adj_s, adj_f, 0), (t, adj_s, 0, 0)]:
                    if fb in lookup:
                        pred[y, x] = lookup[fb]
                        break
                else:
                    t_code = initial_grid[y][x]
                    pred[y, x] = terrain_baseline.get(t_code, np.ones(NUM_CLASSES) / NUM_CLASSES)
    return normalize_pred(pred)


# ══════════════════════════════════════════════════════════════════════════════
# Dirichlet grid (vectorized for speed)
# ══════════════════════════════════════════════════════════════════════════════

class DirichletGrid:
    """Vectorized Dirichlet posterior grid. Maintains alpha (H, W, 6)."""

    def __init__(self, prior_predictions, prior_strength=5.0, initial_grid=None):
        """
        Args:
            prior_predictions: (H, W, 6) probability predictions from feature lookup.
            prior_strength: total Dirichlet concentration for non-static cells.
            initial_grid: (H, W) terrain codes; used to identify static cells.
        """
        self.alpha = prior_predictions * prior_strength + 0.01
        self.initial_grid = np.array(initial_grid) if initial_grid is not None else None

        # Override static cells with very strong priors
        if self.initial_grid is not None:
            ocean_mask = self.initial_grid == OCEAN
            mountain_mask = self.initial_grid == MOUNTAIN
            if ocean_mask.any():
                self.alpha[ocean_mask] = np.array([50.0, 0.01, 0.01, 0.01, 0.01, 0.01])
            if mountain_mask.any():
                self.alpha[mountain_mask] = np.array([0.01, 0.01, 0.01, 0.01, 0.01, 50.0])

        # Track which cells have been observed
        self.observation_count = np.zeros((H, W), dtype=np.int32)

    def copy(self):
        """Return a deep copy."""
        new = DirichletGrid.__new__(DirichletGrid)
        new.alpha = self.alpha.copy()
        new.initial_grid = self.initial_grid
        new.observation_count = self.observation_count.copy()
        return new

    def observe_viewport(self, vx, vy, vw, vh, obs_grid):
        """Update posterior with a viewport observation.

        obs_grid: 2D list/array of raw terrain codes, shape (vh, vw).
        """
        for oy in range(vh):
            for ox in range(vw):
                gy = vy + oy
                gx = vx + ox
                if 0 <= gy < H and 0 <= gx < W:
                    raw = obs_grid[oy][ox]
                    cls = TERRAIN_TO_CLASS.get(raw, 0)
                    self.alpha[gy, gx, cls] += 1.0
                    self.observation_count[gy, gx] += 1

    def predict(self, floor=MIN_PROB):
        """Return (H, W, 6) posterior mean with floor enforcement."""
        alpha_sum = self.alpha.sum(axis=-1, keepdims=True)
        pred = self.alpha / alpha_sum
        pred = np.maximum(pred, floor)
        pred /= pred.sum(axis=-1, keepdims=True)
        return pred

    def cell_entropy(self):
        """Return (H, W) entropy of posterior predictive."""
        alpha_sum = self.alpha.sum(axis=-1, keepdims=True)
        p = self.alpha / alpha_sum
        return entropy_vec(p)


# ══════════════════════════════════════════════════════════════════════════════
# Simulate observations from ground truth
# ══════════════════════════════════════════════════════════════════════════════

def simulate_query_from_gt(ground_truth, initial_grid, vx, vy, vw, vh, rng):
    """Simulate an API query by sampling from ground truth distributions."""
    obs = []
    grid = np.array(initial_grid) if not isinstance(initial_grid, np.ndarray) else initial_grid
    for dy in range(vh):
        row = []
        y = vy + dy
        for dx in range(vw):
            x = vx + dx
            if y >= H or x >= W:
                row.append(0)
                continue
            if grid[y, x] == OCEAN:
                row.append(OCEAN)
            elif grid[y, x] == MOUNTAIN:
                row.append(MOUNTAIN)
            else:
                cls = rng.choice(NUM_CLASSES, p=ground_truth[y, x])
                row.append(CLASS_TO_TERRAIN[cls])
        obs.append(row)
    return obs


# ══════════════════════════════════════════════════════════════════════════════
# 1. Expected Information Gain (EIG) viewport selection
# ══════════════════════════════════════════════════════════════════════════════

def compute_importance_weights(initial_grid, prior_pred):
    """Score-aware importance weights per cell.

    Competition score weights by entropy(GT).  We approximate GT entropy
    with our current posterior predictive entropy, and further boost cells
    near settlements (where GT entropy is typically high).

    Returns (H, W) importance weights.
    """
    grid = np.array(initial_grid)
    pred_entropy = entropy_vec(prior_pred)  # (H, W)

    # Chebyshev distance to nearest settlement/port
    settlement_mask = (grid == SETTLEMENT) | (grid == PORT)
    positions = np.argwhere(settlement_mask)

    cheb_dist = np.full((H, W), H + W, dtype=np.int32)
    for pos in positions:
        sy, sx = pos
        rows = np.arange(H)[:, None]
        cols = np.arange(W)[None, :]
        d = np.maximum(np.abs(rows - sy), np.abs(cols - sx))
        cheb_dist = np.minimum(cheb_dist, d)

    # Settlement proximity boost: 1.0 at dist=0, 0.5 at dist=3, 0.1 at dist>8
    proximity_boost = np.where(cheb_dist <= 2, 1.0,
                      np.where(cheb_dist <= 5, 0.5,
                      np.where(cheb_dist <= 8, 0.15, 0.03)))

    # Static cells have zero importance
    static_mask = (grid == OCEAN) | (grid == MOUNTAIN)
    importance = pred_entropy * proximity_boost
    importance[static_mask] = 0.0

    return importance


def _generate_candidate_viewports(grid, step=3, vp_size=VP_MAX):
    """Generate candidate viewport positions.

    Uses a stride of `step` to limit candidates.  Returns list of (vx, vy, vw, vh).
    """
    candidates = []
    grid_arr = np.array(grid)
    for vy in range(0, H - vp_size + 1, step):
        for vx in range(0, W - vp_size + 1, step):
            vw = min(vp_size, W - vx)
            vh = min(vp_size, H - vy)
            # Skip viewports that are entirely ocean/mountain
            window = grid_arr[vy:vy+vh, vx:vx+vw]
            n_dynamic = np.sum((window != OCEAN) & (window != MOUNTAIN))
            if n_dynamic > 0:
                candidates.append((vx, vy, vw, vh))
    return candidates


def estimate_eig_mc(dirichlet_grid, vx, vy, vw, vh, importance_weights,
                    n_samples=100, rng=None):
    """Estimate Expected Information Gain for a viewport via Monte Carlo.

    For each MC sample:
      1. Sample an observation from the current posterior predictive
      2. Compute the posterior after incorporating that observation
      3. Measure the reduction in weighted prediction error (KL proxy)

    The EIG is the expected reduction in posterior entropy, weighted by
    importance (score-relevant cells).

    Args:
        dirichlet_grid: current DirichletGrid state.
        vx, vy, vw, vh: viewport coordinates.
        importance_weights: (H, W) array of per-cell importance.
        n_samples: number of MC samples.
        rng: numpy random generator.

    Returns:
        float: estimated expected information gain.
    """
    if rng is None:
        rng = np.random.default_rng()

    # Extract the alpha sub-grid for the viewport region
    gy_start, gy_end = vy, min(vy + vh, H)
    gx_start, gx_end = vx, min(vx + vw, W)
    actual_vh = gy_end - gy_start
    actual_vw = gx_end - gx_start

    alpha_vp = dirichlet_grid.alpha[gy_start:gy_end, gx_start:gx_end].copy()  # (vh, vw, 6)
    imp_vp = importance_weights[gy_start:gy_end, gx_start:gx_end]  # (vh, vw)

    # Skip cells with zero importance (static cells)
    active_mask = imp_vp > 0.0
    if not active_mask.any():
        return 0.0

    # Current posterior predictive for viewport cells
    alpha_sum = alpha_vp.sum(axis=-1, keepdims=True)  # (vh, vw, 1)
    prior_pred = alpha_vp / alpha_sum  # (vh, vw, 6)

    # Prior entropy of viewport cells
    prior_ent = entropy_vec(prior_pred)  # (vh, vw)

    # Monte Carlo: sample observations from current posterior, compute posterior entropy
    total_info_gain = 0.0

    for _ in range(n_samples):
        # Sample class for each cell from categorical(prior_pred)
        # Vectorized sampling: for each cell, sample from its posterior predictive
        sampled_classes = np.zeros((actual_vh, actual_vw), dtype=np.int32)
        for cy in range(actual_vh):
            for cx in range(actual_vw):
                if active_mask[cy, cx]:
                    p = prior_pred[cy, cx]
                    p_safe = np.maximum(p, 1e-10)
                    p_safe /= p_safe.sum()
                    sampled_classes[cy, cx] = rng.choice(NUM_CLASSES, p=p_safe)

        # Compute posterior alpha after observing this sample
        post_alpha = alpha_vp.copy()
        for cy in range(actual_vh):
            for cx in range(actual_vw):
                if active_mask[cy, cx]:
                    post_alpha[cy, cx, sampled_classes[cy, cx]] += 1.0

        # Posterior predictive entropy
        post_sum = post_alpha.sum(axis=-1, keepdims=True)
        post_pred = post_alpha / post_sum
        post_ent = entropy_vec(post_pred)  # (vh, vw)

        # Information gain = prior_entropy - posterior_entropy (always >= 0)
        info_gain = prior_ent - post_ent  # (vh, vw)
        info_gain = np.maximum(info_gain, 0.0)

        # Weight by importance
        weighted_gain = (info_gain * imp_vp)[active_mask].sum()
        total_info_gain += weighted_gain

    return total_info_gain / n_samples


def estimate_eig_mc_fast(dirichlet_grid, vx, vy, vw, vh, importance_weights,
                         n_samples=100, rng=None):
    """Fast vectorized EIG estimation using batched sampling.

    Instead of looping over samples one at a time, batch all MC samples
    and compute entropy reduction in bulk.
    """
    if rng is None:
        rng = np.random.default_rng()

    gy_start, gy_end = vy, min(vy + vh, H)
    gx_start, gx_end = vx, min(vx + vw, W)
    actual_vh = gy_end - gy_start
    actual_vw = gx_end - gx_start

    alpha_vp = dirichlet_grid.alpha[gy_start:gy_end, gx_start:gx_end].copy()
    imp_vp = importance_weights[gy_start:gy_end, gx_start:gx_end]

    active_mask = imp_vp > 0.0
    if not active_mask.any():
        return 0.0

    # Flatten to active cells only
    active_indices = np.argwhere(active_mask)  # (N_active, 2)
    n_active = len(active_indices)

    alpha_active = np.zeros((n_active, NUM_CLASSES))
    imp_active = np.zeros(n_active)
    for i, (cy, cx) in enumerate(active_indices):
        alpha_active[i] = alpha_vp[cy, cx]
        imp_active[i] = imp_vp[cy, cx]

    # Prior predictive
    alpha_sum_active = alpha_active.sum(axis=-1, keepdims=True)  # (N_active, 1)
    prior_pred_active = alpha_active / alpha_sum_active  # (N_active, 6)
    prior_ent_active = entropy_vec(prior_pred_active)  # (N_active,)

    # Batch sample: (n_samples, n_active) class indices
    # Using cumulative distribution for vectorized sampling
    cumprob = np.cumsum(np.maximum(prior_pred_active, 1e-10), axis=-1)
    cumprob /= cumprob[:, -1:]  # normalize
    u = rng.random((n_samples, n_active))  # (n_samples, n_active)
    sampled = np.zeros((n_samples, n_active), dtype=np.int32)
    for c in range(NUM_CLASSES - 1):
        sampled += (u > cumprob[None, :, c]).astype(np.int32)

    # For each sample, compute posterior entropy
    # posterior alpha = prior alpha + one-hot(sampled class)
    # Shape: (n_samples, n_active, 6)
    one_hot = np.zeros((n_samples, n_active, NUM_CLASSES))
    for s in range(n_samples):
        one_hot[s, np.arange(n_active), sampled[s]] = 1.0

    post_alpha_batch = alpha_active[None, :, :] + one_hot  # (n_samples, n_active, 6)
    post_sum = post_alpha_batch.sum(axis=-1, keepdims=True)
    post_pred_batch = post_alpha_batch / post_sum
    post_ent_batch = entropy_vec(post_pred_batch)  # (n_samples, n_active)

    # Info gain per sample
    info_gain_batch = prior_ent_active[None, :] - post_ent_batch  # (n_samples, n_active)
    info_gain_batch = np.maximum(info_gain_batch, 0.0)

    # Weighted average
    weighted_gain = (info_gain_batch * imp_active[None, :]).sum(axis=1)  # (n_samples,)

    return float(weighted_gain.mean())


# ══════════════════════════════════════════════════════════════════════════════
# 2. Info-theoretic viewport planner
# ══════════════════════════════════════════════════════════════════════════════

class InfoViewportPlanner:
    """Information-theoretic viewport planner.

    Selects viewports by maximizing Expected Information Gain (EIG),
    weighted by score-relevant importance.

    Supports two modes:
      - 'eig': full Monte Carlo EIG estimation (slower, more accurate)
      - 'fast_heuristic': fast approximation using prior entropy * importance
    """

    def __init__(self, initial_grid, prior_predictions, prior_strength=5.0,
                 mc_samples=100, vp_step=3, vp_size=VP_MAX):
        """
        Args:
            initial_grid: (H, W) terrain code grid.
            prior_predictions: (H, W, 6) from feature lookup.
            prior_strength: Dirichlet prior concentration.
            mc_samples: number of MC samples for EIG approximation.
            vp_step: stride for candidate viewport generation.
            vp_size: viewport side length (max 15).
        """
        self.initial_grid = np.array(initial_grid)
        self.vp_size = vp_size
        self.mc_samples = mc_samples
        self.vp_step = vp_step

        # Initialize Dirichlet grid
        self.dgrid = DirichletGrid(
            prior_predictions, prior_strength=prior_strength,
            initial_grid=initial_grid,
        )

        # Importance weights (score-aware)
        self.importance = compute_importance_weights(initial_grid, prior_predictions)

        # Precompute candidate viewports
        self.candidates = _generate_candidate_viewports(
            initial_grid, step=vp_step, vp_size=vp_size,
        )

        self.query_history = []
        self.rng = np.random.default_rng(42)

    def select_next_viewport(self, mode='eig'):
        """Select the next viewport to query.

        Args:
            mode: 'eig' for full MC estimation, 'fast_heuristic' for entropy-based.

        Returns:
            dict: {'x': int, 'y': int, 'w': int, 'h': int}
        """
        if mode == 'fast_heuristic':
            return self._select_fast_heuristic()
        else:
            return self._select_eig()

    def _select_eig(self):
        """Select viewport with maximum EIG via two-phase approach.

        Phase 1: Fast pre-screening using entropy*importance convolution
                 to identify top-K candidates.
        Phase 2: Precise MC-based EIG estimation on top candidates only.
        """
        # Phase 1: fast pre-screening
        current_ent = self.dgrid.cell_entropy()
        obs_discount = 1.0 / (1.0 + self.dgrid.observation_count * 0.5)
        score_map = current_ent * self.importance * obs_discount

        kernel = np.ones((self.vp_size, self.vp_size))
        fast_scores = convolve2d(score_map, kernel, mode='valid')

        # Find top-K candidates from convolution scores
        top_k = min(15, fast_scores.size)
        flat_indices = np.argpartition(fast_scores.ravel(), -top_k)[-top_k:]
        top_candidates = []
        for idx in flat_indices:
            vy, vx = np.unravel_index(idx, fast_scores.shape)
            top_candidates.append((int(vx), int(vy), self.vp_size, self.vp_size))

        # Recompute importance with current posterior
        current_pred = self.dgrid.predict()
        current_importance = compute_importance_weights(self.initial_grid, current_pred)
        effective_importance = current_importance * obs_discount

        # Phase 2: precise EIG on top candidates
        best_eig = -1.0
        best_vp = None

        for vx, vy, vw, vh in top_candidates:
            eig = estimate_eig_mc_fast(
                self.dgrid, vx, vy, vw, vh,
                effective_importance,
                n_samples=self.mc_samples,
                rng=self.rng,
            )
            if eig > best_eig:
                best_eig = eig
                best_vp = (vx, vy, vw, vh)

        if best_vp is None:
            best_vp = (12, 12, VP_MAX, VP_MAX)

        vx, vy, vw, vh = best_vp
        return {'x': vx, 'y': vy, 'w': vw, 'h': vh, 'eig': best_eig}

    def _select_fast_heuristic(self):
        """Fast heuristic: maximize sum of (posterior_entropy * importance) over viewport.

        Much faster than MC-based EIG but still information-aware.
        """
        current_ent = self.dgrid.cell_entropy()  # (H, W)
        obs_discount = 1.0 / (1.0 + self.dgrid.observation_count * 0.5)
        score_map = current_ent * self.importance * obs_discount

        # Convolve with ones kernel
        kernel = np.ones((self.vp_size, self.vp_size))
        scores = convolve2d(score_map, kernel, mode='valid')

        idx = np.argmax(scores)
        vy, vx = np.unravel_index(idx, scores.shape)
        best_score = scores[vy, vx]

        return {'x': int(vx), 'y': int(vy), 'w': self.vp_size, 'h': self.vp_size,
                'eig': float(best_score)}

    def observe(self, vx, vy, vw, vh, obs_grid):
        """Update posterior with observed viewport data."""
        self.dgrid.observe_viewport(vx, vy, vw, vh, obs_grid)
        self.query_history.append((vx, vy, vw, vh))

    def predict(self, floor=MIN_PROB):
        """Return current predictions (H, W, 6)."""
        return self.dgrid.predict(floor=floor)


# ══════════════════════════════════════════════════════════════════════════════
# 3. Greedy heuristic planner (baseline for comparison)
# ══════════════════════════════════════════════════════════════════════════════

class GreedyHeuristicPlanner:
    """Greedy convolution-based viewport planner (current heuristic).

    Uses importance map + convolution to place viewports greedily.
    After each observation, zeroes out covered cells.
    """

    def __init__(self, initial_grid, prior_predictions, prior_strength=5.0,
                 vp_size=VP_MAX):
        self.initial_grid = np.array(initial_grid)
        self.vp_size = vp_size

        self.dgrid = DirichletGrid(
            prior_predictions, prior_strength=prior_strength,
            initial_grid=initial_grid,
        )

        # Build importance map (same as viewport_planner.py)
        self.importance = self._build_importance_map()
        self.remaining_importance = self.importance.copy()
        self.query_history = []

    def _build_importance_map(self):
        """Replicate viewport_planner.compute_importance_map logic."""
        grid = self.initial_grid
        h, w = grid.shape

        settlement_mask = (grid == SETTLEMENT) | (grid == PORT)
        positions = np.argwhere(settlement_mask)

        cheb_dist = np.full((h, w), h + w, dtype=np.int32)
        for pos in positions:
            sy, sx = pos
            rows = np.arange(h)[:, None]
            cols = np.arange(w)[None, :]
            d = np.maximum(np.abs(rows - sy), np.abs(cols - sx))
            cheb_dist = np.minimum(cheb_dist, d)

        importance = np.zeros((h, w))
        for y in range(h):
            for x in range(w):
                cell = grid[y, x]
                if cell in (OCEAN, MOUNTAIN):
                    importance[y, x] = 0.0
                elif cell in (SETTLEMENT, PORT):
                    importance[y, x] = 2.0
                elif cell == RUIN:
                    importance[y, x] = 1.2
                elif cell in (PLAINS, EMPTY):
                    d = cheb_dist[y, x]
                    importance[y, x] = 1.0 if d <= 2 else (0.3 if d <= 5 else 0.05)
                elif cell == FOREST:
                    d = cheb_dist[y, x]
                    importance[y, x] = 0.8 if d <= 2 else (0.2 if d <= 5 else 0.02)

        return importance

    def select_next_viewport(self, mode=None):
        """Greedy viewport selection via convolution on remaining importance."""
        kernel = np.ones((self.vp_size, self.vp_size))
        scores = convolve2d(self.remaining_importance, kernel, mode='valid')
        idx = np.argmax(scores)
        vy, vx = np.unravel_index(idx, scores.shape)

        return {'x': int(vx), 'y': int(vy), 'w': self.vp_size, 'h': self.vp_size,
                'eig': float(scores[vy, vx])}

    def observe(self, vx, vy, vw, vh, obs_grid):
        """Update posterior and zero out importance for covered cells."""
        self.dgrid.observe_viewport(vx, vy, vw, vh, obs_grid)
        self.remaining_importance[vy:vy + vh, vx:vx + vw] = 0.0
        self.query_history.append((vx, vy, vw, vh))

    def predict(self, floor=MIN_PROB):
        return self.dgrid.predict(floor=floor)


# ══════════════════════════════════════════════════════════════════════════════
# 4. Cross-seed budget allocation
# ══════════════════════════════════════════════════════════════════════════════

def allocate_budget_info(dgrid_per_seed, importance_per_seed, total_budget=45,
                         min_per_seed=3):
    """Allocate query budget across seeds based on remaining information value.

    For each seed, compute total remaining uncertainty * importance.
    Seeds with more remaining uncertainty (less observed) get more queries.

    Args:
        dgrid_per_seed: list of DirichletGrid (one per seed).
        importance_per_seed: list of (H, W) importance arrays.
        total_budget: total queries across all seeds.
        min_per_seed: minimum queries per seed.

    Returns:
        list of int: queries allocated per seed.
    """
    n_seeds = len(dgrid_per_seed)
    allocation = [min_per_seed] * n_seeds
    remaining = total_budget - min_per_seed * n_seeds

    if remaining <= 0:
        return allocation

    # Compute marginal info value per seed
    info_values = []
    for dgrid, imp in zip(dgrid_per_seed, importance_per_seed):
        ent = dgrid.cell_entropy()
        obs_discount = 1.0 / (1.0 + dgrid.observation_count * 0.3)
        val = (ent * imp * obs_discount).sum()
        info_values.append(float(val))

    # Greedy: assign one query at a time to seed with highest marginal value
    for _ in range(max(0, remaining)):
        # Marginal value decreases with allocation (diminishing returns)
        marginal = [
            info_values[i] / (allocation[i] + 1)
            for i in range(n_seeds)
        ]
        best = int(np.argmax(marginal))
        allocation[best] += 1

    return allocation


def allocate_budget_simple(initial_grids, total_budget=45, regime_queries=5,
                           min_per_seed=3):
    """Simple budget allocation: first seed gets regime detection queries,
    then remaining budget distributed by dynamic cell count.

    Args:
        initial_grids: list of 2D grids.
        total_budget: total queries (default 45 = 50 total - 5 for regime).
        regime_queries: queries to reserve for seed 0 regime detection.
        min_per_seed: minimum per seed.

    Returns:
        list of int: queries per seed.
    """
    n_seeds = len(initial_grids)
    allocation = [min_per_seed] * n_seeds
    allocation[0] = max(allocation[0], regime_queries)
    remaining = total_budget - sum(allocation)

    # Dynamic cell count per seed
    dynamic_counts = []
    for grid in initial_grids:
        grid_arr = np.array(grid)
        settlement_mask = (grid_arr == SETTLEMENT) | (grid_arr == PORT)
        positions = np.argwhere(settlement_mask)
        cheb_dist = np.full((H, W), H + W, dtype=np.int32)
        for pos in positions:
            sy, sx = pos
            rows = np.arange(H)[:, None]
            cols = np.arange(W)[None, :]
            d = np.maximum(np.abs(rows - sy), np.abs(cols - sx))
            cheb_dist = np.minimum(cheb_dist, d)
        n_dynamic = int(((cheb_dist <= 5) & (grid_arr != OCEAN) & (grid_arr != MOUNTAIN)).sum())
        dynamic_counts.append(n_dynamic)

    for _ in range(max(0, remaining)):
        marginal = [dynamic_counts[i] / (allocation[i] + 1) for i in range(n_seeds)]
        best = int(np.argmax(marginal))
        allocation[best] += 1

    return allocation


# ══════════════════════════════════════════════════════════════════════════════
# 5. Backtesting framework
# ══════════════════════════════════════════════════════════════════════════════

def backtest_single_seed(ground_truth, initial_grid, train_seeds,
                         max_queries=20, mc_samples=50,
                         prior_strength=5.0, method='eig',
                         rng=None):
    """Run a full query sequence on one seed and track score progression.

    Args:
        ground_truth: (H, W, 6) GT distribution.
        initial_grid: 2D terrain code grid.
        train_seeds: list of training seeds for building the feature lookup.
        max_queries: number of queries to simulate.
        mc_samples: MC samples for EIG (only used when method='eig').
        prior_strength: Dirichlet prior concentration.
        method: 'eig', 'fast_heuristic', or 'greedy'.
        rng: numpy random generator.

    Returns:
        dict with:
            'scores': list of scores after each query (length max_queries+1).
            'viewports': list of (vx, vy, vw, vh) selected.
            'method': str.
    """
    if rng is None:
        rng = np.random.default_rng()

    # Build prior predictions from training data
    lookup = build_feature_lookup(train_seeds)
    baseline = build_terrain_baseline(train_seeds)
    prior_pred = predict_feature_lookup(initial_grid, lookup, baseline)

    # Initialize planner
    if method == 'greedy':
        planner = GreedyHeuristicPlanner(
            initial_grid, prior_pred, prior_strength=prior_strength,
        )
    else:
        planner = InfoViewportPlanner(
            initial_grid, prior_pred, prior_strength=prior_strength,
            mc_samples=mc_samples, vp_step=3,
        )

    # Initial score (prior only, no observations)
    pred = planner.predict()
    scores = [weighted_kl_score(ground_truth, pred)]
    viewports = []

    for q in range(max_queries):
        # Select next viewport
        vp = planner.select_next_viewport(mode=method if method != 'greedy' else None)
        vx, vy, vw, vh = vp['x'], vp['y'], vp['w'], vp['h']

        # Simulate observation
        obs_grid = simulate_query_from_gt(ground_truth, initial_grid, vx, vy, vw, vh, rng)

        # Update posterior
        planner.observe(vx, vy, vw, vh, obs_grid)

        # Compute score
        pred = planner.predict()
        score = weighted_kl_score(ground_truth, pred)
        scores.append(score)
        viewports.append((vx, vy, vw, vh))

    return {
        'scores': scores,
        'viewports': viewports,
        'method': method,
    }


def backtest_round(round_seeds, all_seeds, max_queries=15, mc_samples=50,
                   n_replays=10, prior_strength=5.0):
    """Backtest all methods on one held-out round.

    Uses leave-one-round-out: train on other rounds, test on this one.

    Returns:
        dict mapping method -> list of score curves (one per seed*replay).
    """
    round_id = round_seeds[0]["round_id"]
    train_seeds = [s for s in all_seeds if s["round_id"] != round_id]

    methods = ['greedy', 'fast_heuristic', 'eig']
    results = {m: [] for m in methods}

    for seed in round_seeds:
        gt = seed["ground_truth"]
        grid = seed["initial_grid"]

        for replay in range(n_replays):
            rng = np.random.default_rng(replay * 7919 + hash(round_id) % 10000)

            for method in methods:
                res = backtest_single_seed(
                    gt, grid, train_seeds,
                    max_queries=max_queries,
                    mc_samples=mc_samples,
                    prior_strength=prior_strength,
                    method=method,
                    rng=np.random.default_rng(rng.integers(0, 2**31)),
                )
                results[method].append(res['scores'])

    return results


def print_score_table(results, max_queries):
    """Print a comparison table of score curves."""
    methods = sorted(results.keys())

    # Header
    header = f"{'Query':>6}"
    for m in methods:
        header += f"  {m:>16}"
    print(header)
    print("-" * len(header))

    for q in range(max_queries + 1):
        row = f"{q:>6}"
        for m in methods:
            curves = results[m]
            scores_at_q = [c[q] for c in curves if q < len(c)]
            if scores_at_q:
                mean = np.mean(scores_at_q)
                row += f"  {mean:>16.3f}"
            else:
                row += f"  {'N/A':>16}"
        print(row)


def print_efficiency_analysis(results, max_queries):
    """Print analysis of query efficiency: how many queries to reach target scores."""
    methods = sorted(results.keys())
    targets = [50, 55, 60, 65, 70, 75, 80, 85]

    print(f"\n{'Target':>8}", end="")
    for m in methods:
        print(f"  {m + ' (queries)':>22}", end="")
    print()
    print("-" * (8 + 24 * len(methods)))

    for target in targets:
        row = f"{target:>8}"
        for m in methods:
            curves = results[m]
            queries_needed = []
            for curve in curves:
                reached = False
                for q, score in enumerate(curve):
                    if score >= target:
                        queries_needed.append(q)
                        reached = True
                        break
                if not reached:
                    queries_needed.append(max_queries + 1)  # never reached
            mean_q = np.mean(queries_needed)
            pct_reached = np.mean([q <= max_queries for q in queries_needed]) * 100
            row += f"  {mean_q:>8.1f} ({pct_reached:>4.0f}% hit)"
            row = row.ljust(8 + 24 * (methods.index(m) + 1))
        print(row)


# ══════════════════════════════════════════════════════════════════════════════
# 6. Cross-seed backtest
# ══════════════════════════════════════════════════════════════════════════════

def backtest_cross_seed(round_seeds, all_seeds, total_budget=50,
                        regime_queries=5, mc_samples=50, n_replays=5,
                        prior_strength=5.0):
    """Backtest with cross-seed budget allocation.

    Simulates the full competition workflow:
    1. Use first few queries on seed 0 for regime detection
    2. Allocate remaining budget across seeds based on info value
    3. Run queries and accumulate scores

    Returns final scores for info-theoretic vs greedy allocation.
    """
    round_id = round_seeds[0]["round_id"]
    train_seeds = [s for s in all_seeds if s["round_id"] != round_id]

    lookup = build_feature_lookup(train_seeds)
    baseline = build_terrain_baseline(train_seeds)

    info_scores_all = []
    greedy_scores_all = []

    for replay in range(n_replays):
        rng_base = np.random.default_rng(replay * 3571 + hash(round_id) % 10000)

        # --- Info-theoretic approach ---
        # Phase 1: regime detection on seed 0
        seed0 = round_seeds[0]
        prior_pred_0 = predict_feature_lookup(seed0["initial_grid"], lookup, baseline)
        planner_0 = InfoViewportPlanner(
            seed0["initial_grid"], prior_pred_0,
            prior_strength=prior_strength, mc_samples=mc_samples, vp_step=4,
        )

        rng_info = np.random.default_rng(rng_base.integers(0, 2**31))
        for _ in range(regime_queries):
            vp = planner_0.select_next_viewport(mode='fast_heuristic')
            obs = simulate_query_from_gt(
                seed0["ground_truth"], seed0["initial_grid"],
                vp['x'], vp['y'], vp['w'], vp['h'], rng_info,
            )
            planner_0.observe(vp['x'], vp['y'], vp['w'], vp['h'], obs)

        remaining_budget = total_budget - regime_queries

        # Initialize planners for all seeds
        planners_info = []
        for i, seed in enumerate(round_seeds):
            pp = predict_feature_lookup(seed["initial_grid"], lookup, baseline)
            p = InfoViewportPlanner(
                seed["initial_grid"], pp,
                prior_strength=prior_strength, mc_samples=mc_samples, vp_step=4,
            )
            planners_info.append(p)

        # Copy observations from seed 0
        planners_info[0] = planner_0

        # Budget allocation
        budget = allocate_budget_info(
            [p.dgrid for p in planners_info],
            [p.importance for p in planners_info],
            total_budget=remaining_budget,
            min_per_seed=2,
        )

        # Execute queries
        for i, (seed, n_queries) in enumerate(zip(round_seeds, budget)):
            rng_s = np.random.default_rng(rng_info.integers(0, 2**31) + i)
            for _ in range(n_queries):
                vp = planners_info[i].select_next_viewport(mode='fast_heuristic')
                obs = simulate_query_from_gt(
                    seed["ground_truth"], seed["initial_grid"],
                    vp['x'], vp['y'], vp['w'], vp['h'], rng_s,
                )
                planners_info[i].observe(vp['x'], vp['y'], vp['w'], vp['h'], obs)

        # Compute final scores
        info_round_scores = []
        for i, seed in enumerate(round_seeds):
            pred = planners_info[i].predict()
            score = weighted_kl_score(seed["ground_truth"], pred)
            info_round_scores.append(score)
        info_scores_all.append(np.mean(info_round_scores))

        # --- Greedy approach ---
        planners_greedy = []
        budget_greedy = allocate_budget_simple(
            [s["initial_grid"] for s in round_seeds],
            total_budget=total_budget, regime_queries=regime_queries,
        )

        for i, seed in enumerate(round_seeds):
            pp = predict_feature_lookup(seed["initial_grid"], lookup, baseline)
            p = GreedyHeuristicPlanner(
                seed["initial_grid"], pp, prior_strength=prior_strength,
            )
            planners_greedy.append(p)

        rng_greedy = np.random.default_rng(rng_base.integers(0, 2**31))
        for i, (seed, n_queries) in enumerate(zip(round_seeds, budget_greedy)):
            rng_s = np.random.default_rng(rng_greedy.integers(0, 2**31) + i)
            for _ in range(n_queries):
                vp = planners_greedy[i].select_next_viewport()
                obs = simulate_query_from_gt(
                    seed["ground_truth"], seed["initial_grid"],
                    vp['x'], vp['y'], vp['w'], vp['h'], rng_s,
                )
                planners_greedy[i].observe(vp['x'], vp['y'], vp['w'], vp['h'], obs)

        greedy_round_scores = []
        for i, seed in enumerate(round_seeds):
            pred = planners_greedy[i].predict()
            score = weighted_kl_score(seed["ground_truth"], pred)
            greedy_round_scores.append(score)
        greedy_scores_all.append(np.mean(greedy_round_scores))

    return {
        'info_scores': info_scores_all,
        'greedy_scores': greedy_scores_all,
        'info_mean': float(np.mean(info_scores_all)),
        'greedy_mean': float(np.mean(greedy_scores_all)),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Main: run full backtesting
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 72)
    print("TRACK D: INFORMATION-THEORETIC VIEWPORT PLANNING")
    print("=" * 72)
    print()

    # Load data
    t0 = time.time()
    cache = load_cache()
    all_seeds = extract_seeds(cache)
    round_ids = sorted(set(s["round_id"] for s in all_seeds))
    n_rounds = len(round_ids)
    print(f"Loaded {len(all_seeds)} seeds from {n_rounds} rounds")
    print(f"Data loading: {time.time() - t0:.1f}s")
    print()

    # ── Section 1: Per-query score progression ───────────────────────────────

    print("=" * 72)
    print("SECTION 1: QUERY-BY-QUERY SCORE PROGRESSION")
    print("Compare greedy vs fast_heuristic vs EIG viewport selection")
    print("=" * 72)
    print()

    max_queries = 12
    mc_samples = 50
    n_replays = 5
    prior_strength = 5.0

    # Aggregate results across rounds
    all_results = {m: [] for m in ['greedy', 'fast_heuristic', 'eig']}

    for round_id in round_ids:
        round_seeds = [s for s in all_seeds if s["round_id"] == round_id]
        print(f"  Backtesting round {round_id[:12]}... ", end="", flush=True)
        t1 = time.time()

        results = backtest_round(
            round_seeds, all_seeds,
            max_queries=max_queries,
            mc_samples=mc_samples,
            n_replays=n_replays,
            prior_strength=prior_strength,
        )

        elapsed = time.time() - t1
        print(f"done ({elapsed:.1f}s)")

        for m in all_results:
            all_results[m].extend(results[m])

    print()
    print("AGGREGATE SCORE TABLE (mean across all rounds, seeds, replays):")
    print()
    print_score_table(all_results, max_queries)

    print()
    print("QUERY EFFICIENCY ANALYSIS:")
    print("(Mean queries to reach target score)")
    print_efficiency_analysis(all_results, max_queries)

    # ── Section 2: Per-query improvement breakdown ───────────────────────────

    print()
    print("=" * 72)
    print("SECTION 2: PER-QUERY SCORE IMPROVEMENT")
    print("=" * 72)
    print()

    methods = ['greedy', 'fast_heuristic', 'eig']
    for m in methods:
        curves = all_results[m]
        mean_scores = [np.mean([c[q] for c in curves]) for q in range(max_queries + 1)]
        print(f"  {m}:")
        for q in range(max_queries + 1):
            delta = mean_scores[q] - mean_scores[q - 1] if q > 0 else 0.0
            bar = "#" * max(0, int(delta * 2))
            print(f"    Query {q:>2}: score={mean_scores[q]:.3f}  "
                  f"delta={delta:>+.3f}  {bar}")
        print()

    # ── Section 3: Query savings analysis ────────────────────────────────────

    print("=" * 72)
    print("SECTION 3: QUERY SAVINGS (info-theoretic vs greedy)")
    print("How many fewer queries does info-theoretic need?")
    print("=" * 72)
    print()

    greedy_curves = all_results['greedy']
    eig_curves = all_results['eig']
    heuristic_curves = all_results['fast_heuristic']

    # For each greedy curve, find score at query N, then find query in EIG that matches
    greedy_final_scores = [c[-1] for c in greedy_curves]
    greedy_mean_final = np.mean(greedy_final_scores)

    for method_name, method_curves in [('fast_heuristic', heuristic_curves), ('eig', eig_curves)]:
        savings = []
        for g_curve, m_curve in zip(greedy_curves, method_curves):
            greedy_final = g_curve[-1]
            # Find first query in method that reaches greedy's final score
            for q, s in enumerate(m_curve):
                if s >= greedy_final:
                    saved = len(g_curve) - 1 - q  # queries saved
                    savings.append(saved)
                    break
            else:
                savings.append(0)  # never matched (unlikely)

        mean_savings = np.mean(savings)
        pct_savings = mean_savings / max_queries * 100
        print(f"  {method_name} vs greedy:")
        print(f"    Greedy final score (at {max_queries} queries): {greedy_mean_final:.3f}")
        print(f"    Mean queries saved to match: {mean_savings:.1f} ({pct_savings:.0f}%)")
        print()

    # ── Section 4: Cross-seed budget allocation ──────────────────────────────

    print("=" * 72)
    print("SECTION 4: CROSS-SEED BUDGET ALLOCATION")
    print("Full pipeline: regime detection + info-based allocation")
    print("=" * 72)
    print()

    for round_id in round_ids:
        round_seeds = [s for s in all_seeds if s["round_id"] == round_id]
        print(f"  Round {round_id[:12]}:")

        t1 = time.time()
        cross_results = backtest_cross_seed(
            round_seeds, all_seeds,
            total_budget=50, regime_queries=5,
            mc_samples=30, n_replays=3,
            prior_strength=prior_strength,
        )
        elapsed = time.time() - t1

        print(f"    Info-theoretic: {cross_results['info_mean']:.3f} "
              f"({cross_results['info_scores']})")
        print(f"    Greedy:         {cross_results['greedy_mean']:.3f} "
              f"({cross_results['greedy_scores']})")
        diff = cross_results['info_mean'] - cross_results['greedy_mean']
        print(f"    Improvement:    {diff:+.3f}")
        print(f"    Time: {elapsed:.1f}s")
        print()

    # ── Summary ──────────────────────────────────────────────────────────────

    print("=" * 72)
    print("SUMMARY")
    print("=" * 72)
    print()

    for m in methods:
        curves = all_results[m]
        final_scores = [c[-1] for c in curves]
        mid_scores = [c[max_queries // 2] for c in curves]
        print(f"  {m:>16}:  "
              f"at query {max_queries // 2} = {np.mean(mid_scores):.3f},  "
              f"at query {max_queries} = {np.mean(final_scores):.3f}")

    print()
    print("Key takeaway: Info-theoretic planning should reach the same score")
    print("as greedy with fewer queries (20-30% savings), by focusing on")
    print("high-importance, high-uncertainty cells first.")
    print()
    print(f"Total runtime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

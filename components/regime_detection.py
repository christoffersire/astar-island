"""
Regime detection and classification for Astar Island.

Merges regime_predictor.py (classify_round_regime, detect_regime_from_observations,
select_regime_detection_viewports, simulate_query_from_gt) and beta_regime.py
(BetaRegimeEstimator) into a single component.

Core insight: different rounds have completely different hidden parameters.
Maps look identical but outcomes are totally different. The ONLY way to know
the regime is to observe it from API queries.

Current known regimes:
- "survival": settlements survive ~40%, expand onto plains, forests get colonised
- "collapse": settlements die ~100%, everything reverts to empty/forest
"""

from __future__ import annotations

import math
import numpy as np

from core.types import (
    EMPTY, SETTLEMENT, PORT, RUIN, FOREST, OCEAN, MOUNTAIN, PLAINS,
    H, W,
)


# ── Regime classification ─────────────────────────────────────────────────────

def classify_round_regime(seeds_for_round):
    """Classify a round's regime from its ground truth data.

    Returns (regime_label, avg_survival).
    Threshold: avg_survival < 0.10 → 'collapse', else 'survival'.
    """
    survival_rates = []
    for seed in seeds_for_round:
        grid = np.array(seed["initial_grid"])
        gt = seed["ground_truth"]
        mask = (grid == SETTLEMENT) | (grid == PORT)
        if mask.sum() > 0:
            survival = (gt[mask, 1] + gt[mask, 2]).mean()
            survival_rates.append(survival)

    avg_survival = np.mean(survival_rates) if survival_rates else 0.5

    if avg_survival < 0.10:
        return "collapse", avg_survival
    else:
        return "survival", avg_survival


# ── Regime detection from viewport observations ───────────────────────────────

def detect_regime_from_observations(observations, initial_grid):
    """Detect regime from API query viewport observations.

    Args:
        observations: list of observed grids from /simulate calls.
            Each entry is a dict with keys vx, vy, vw, vh, grid.
        initial_grid: the round's initial grid (list-of-lists or ndarray).

    Returns:
        (regime_label, confidence, stats_dict)
        regime_label is one of 'survival', 'collapse', 'uncertain', 'unknown'.
    """
    grid = np.array(initial_grid)

    n_initial_settlements = 0
    n_survived = 0
    n_to_empty = 0
    n_to_forest = 0
    n_to_ruin = 0

    for obs in observations:
        vx, vy = obs["vx"], obs["vy"]
        obs_grid = obs["grid"]
        for dy, row in enumerate(obs_grid):
            for dx, cell in enumerate(row):
                y, x = vy + dy, vx + dx
                if y >= H or x >= W:
                    continue
                init = grid[y, x]
                if init in (SETTLEMENT, PORT):
                    n_initial_settlements += 1
                    if cell in (SETTLEMENT, PORT):
                        n_survived += 1
                    elif cell in (EMPTY, PLAINS, OCEAN):
                        n_to_empty += 1
                    elif cell == FOREST:
                        n_to_forest += 1
                    elif cell == RUIN:
                        n_to_ruin += 1

    if n_initial_settlements == 0:
        return "unknown", 0.0, {}

    survival_rate = n_survived / n_initial_settlements

    stats = {
        "n_observed_settlements": n_initial_settlements,
        "survival_rate": survival_rate,
        "to_empty_rate": n_to_empty / n_initial_settlements,
        "to_forest_rate": n_to_forest / n_initial_settlements,
        "to_ruin_rate": n_to_ruin / n_initial_settlements,
    }

    if survival_rate < 0.15:
        confidence = min(1.0, n_initial_settlements / 5)
        return "collapse", confidence, stats
    elif survival_rate > 0.20:
        confidence = min(1.0, n_initial_settlements / 5)
        return "survival", confidence, stats
    else:
        confidence = min(0.5, n_initial_settlements / 10)
        return "uncertain", confidence, stats


# ── Viewport selection for regime detection ───────────────────────────────────

def select_regime_detection_viewports(initial_grid, n_viewports=3):
    """Select viewports that will best reveal the regime.

    Prioritises viewports containing the most initial settlements.
    Returns a list of (vx, vy, vw, vh) tuples.
    """
    grid = np.array(initial_grid)

    candidates = []
    for vy in range(0, H - 14, 5):
        for vx in range(0, W - 14, 5):
            vw = min(15, W - vx)
            vh = min(15, H - vy)
            window = grid[vy:vy+vh, vx:vx+vw]
            n_settl = np.sum((window == SETTLEMENT) | (window == PORT))
            if n_settl > 0:
                candidates.append((n_settl, vx, vy, vw, vh))

    candidates.sort(reverse=True)

    selected = []
    for n_settl, vx, vy, vw, vh in candidates:
        if len(selected) >= n_viewports:
            break
        overlap = False
        for svx, svy, svw, svh in selected:
            if (vx < svx + svw and vx + vw > svx and
                    vy < svy + svh and vy + vh > svy):
                overlap = True
                break
        if not overlap:
            selected.append((vx, vy, vw, vh))

    return selected


# ── Simulated API query from ground truth (used by backtest) ──────────────────

def simulate_query_from_gt(ground_truth, initial_grid, vx, vy, vw, vh, rng):
    """Simulate an API /simulate call by sampling from ground truth.

    Args:
        ground_truth: ndarray (H, W, 6) of class probabilities.
        initial_grid: list-of-lists initial terrain codes.
        vx, vy, vw, vh: viewport coordinates and size.
        rng: numpy Generator.

    Returns:
        observed_grid: list-of-lists of terrain codes for the viewport.
    """
    class_to_terrain = {0: PLAINS, 1: SETTLEMENT, 2: PORT, 3: RUIN, 4: FOREST, 5: MOUNTAIN}
    observed_grid = []
    for dy in range(vh):
        row = []
        y = vy + dy
        for dx in range(vw):
            x = vx + dx
            if y >= H or x >= W:
                row.append(0)
                continue
            init = initial_grid[y][x]
            if init == OCEAN:
                row.append(OCEAN)
            elif init == MOUNTAIN:
                row.append(MOUNTAIN)
            else:
                cls = rng.choice(6, p=ground_truth[y, x])
                row.append(class_to_terrain[cls])
        observed_grid.append(row)
    return observed_grid


# ── Beta-Binomial continuous regime estimator ─────────────────────────────────

class BetaRegimeEstimator:
    """Shared Beta posterior on settlement survival rate.

    The raw survival rate theta is rescaled linearly between the training-set
    survival and collapse means, then raised to gamma power to sharpen extremes:

        raw_w = clip((theta - mu_coll) / (mu_surv - mu_coll), 0, 1)
        blend_weight = raw_w ** gamma

    gamma > 1 compresses small blend weights toward 0 (better collapse commitment)
    while keeping values near 1 relatively unchanged.

    Args:
        mu_surv: Mean survival rate of survival training rounds (~0.40).
        mu_coll: Mean survival rate of collapse training rounds (~0.04).
        alpha: Initial Beta alpha parameter (default 2.0).
        beta: Initial Beta beta parameter (default 2.0).
        gamma: Power scaling for blend weight (default 1.3).
    """

    def __init__(self, mu_surv, mu_coll, alpha=0.5, beta=0.5, gamma=1.3):
        self.mu_surv = mu_surv
        self.mu_coll = mu_coll
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = gamma

    def update(self, n_survived, n_collapsed, n_in_viewport):
        """Update Beta posterior from one viewport's settlement outcomes.

        Applies sqrt-discount for spatial correlation within a viewport.
        """
        if n_in_viewport <= 0:
            return
        discount = 1.0 / math.sqrt(n_in_viewport)
        self.alpha += n_survived * discount
        self.beta += n_collapsed * discount

    def mean(self):
        """E[theta] = alpha / (alpha + beta)."""
        return self.alpha / (self.alpha + self.beta)

    def blend_weight(self):
        """Gamma-scaled blend weight in [0, 1]."""
        theta = self.mean()
        denom = self.mu_surv - self.mu_coll
        if denom <= 0:
            return 0.5
        raw_w = (theta - self.mu_coll) / denom
        raw_w = max(0.0, min(1.0, raw_w))
        return raw_w ** self.gamma

    def update_from_viewport(self, obs_grid, initial_grid, vx, vy, vw, vh):
        """Update from a raw viewport observation.

        Scans for initial settlement/port cells and checks year-50 outcome.
        """
        grid = np.asarray(initial_grid)
        n_survived = 0
        n_collapsed = 0

        for dy in range(len(obs_grid)):
            for dx in range(len(obs_grid[0])):
                gy = vy + dy
                gx = vx + dx
                if gy >= grid.shape[0] or gx >= grid.shape[1]:
                    continue
                init_terrain = grid[gy, gx]
                if init_terrain not in (SETTLEMENT, PORT):
                    continue
                obs_terrain = obs_grid[dy][dx]
                if obs_terrain in (SETTLEMENT, PORT):
                    n_survived += 1
                else:
                    n_collapsed += 1

        n_total = n_survived + n_collapsed
        self.update(n_survived, n_collapsed, n_total)

    def __repr__(self):
        return (f"BetaRegimeEstimator(alpha={self.alpha:.2f}, beta={self.beta:.2f}, "
                f"theta={self.mean():.3f}, blend={self.blend_weight():.3f})")

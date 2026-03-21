"""Ensemble blending, observation constraints, and post-processing for v7."""
import numpy as np
from shared_types import (
    Scenario, Observation, NUM_CLASSES, H, W,
    TERRAIN_TO_CLASS, SETTLEMENT, PORT, is_dynamic,
)

MIN_FLOOR = 0.005
MAX_FLOOR = 0.01


def blend_scenarios(scenarios, weights):
    preds = np.stack([s.prediction for s in scenarios])
    return np.tensordot(weights, preds, axes=([0], [0]))


def apply_observations(prediction, observations, initial_grid=None):
    """Bayesian update of predictions using viewport observations.

    Each observation is a single stochastic sample from the ground truth
    distribution — NOT a deterministic reveal. We treat the ensemble
    prediction as a Dirichlet prior and accumulate observation counts as
    evidence, then compute the posterior mean.

    For static cells (ocean/mountain) the observation is deterministic,
    so we keep one-hot there.
    """
    pred = prediction.copy()
    h, w = pred.shape[:2]
    grid = np.asarray(initial_grid) if initial_grid is not None else None

    # Accumulate observation counts per cell
    obs_counts = np.zeros((h, w, NUM_CLASSES), dtype=np.float64)
    obs_n = np.zeros((h, w), dtype=np.int32)

    for obs in observations:
        for dy in range(obs.vh):
            for dx in range(obs.vw):
                y = obs.vy + dy
                x = obs.vx + dx
                if 0 <= y < h and 0 <= x < w:
                    c = TERRAIN_TO_CLASS.get(obs.grid[dy][dx], 0)
                    obs_counts[y, x, c] += 1.0
                    obs_n[y, x] += 1

    # Bayesian update: treat prediction as Dirichlet prior with
    # effective concentration proportional to its confidence.
    # prior_strength controls how many observations it takes to
    # override the ensemble prediction.
    prior_strength = 10.0  # equivalent pseudo-count for the prior

    observed = obs_n > 0
    for y in range(h):
        for x in range(w):
            if not observed[y, x]:
                continue

            # Static cells: keep one-hot (observation is deterministic)
            if grid is not None and not is_dynamic(int(grid[y, x])):
                c = int(np.argmax(obs_counts[y, x]))
                pred[y, x] = 0.0
                pred[y, x, c] = 1.0
                continue

            # Dirichlet posterior: alpha = prior_strength * pred + counts
            alpha = prior_strength * pred[y, x] + obs_counts[y, x]
            alpha_sum = alpha.sum()
            if alpha_sum > 0:
                pred[y, x] = alpha / alpha_sum

    return pred


def compute_observed_regime_stats(per_seed_observations, initial_grid):
    grid = np.asarray(initial_grid)
    settl_mask = (grid == SETTLEMENT) | (grid == PORT)
    n_survived = 0
    n_total = 0
    for seed_idx, obs_list in per_seed_observations.items():
        for obs in obs_list:
            for dy in range(obs.vh):
                for dx in range(obs.vw):
                    y = obs.vy + dy
                    x = obs.vx + dx
                    if 0 <= y < grid.shape[0] and 0 <= x < grid.shape[1]:
                        if settl_mask[y, x]:
                            n_total += 1
                            if obs.grid[dy][dx] in (SETTLEMENT, PORT):
                                n_survived += 1
    stats = {}
    if n_total > 0:
        stats["survival_rate"] = n_survived / n_total
        stats["n_observed_settlements"] = n_total
    return stats


def _enforce_floor(prediction):
    pred = prediction.copy()
    h, w = pred.shape[:2]
    for y in range(h):
        for x in range(w):
            p = pred[y, x]
            cell_ent = -np.sum(p * np.log(np.clip(p, 1e-10, 1.0)))
            floor = MIN_FLOOR + (MAX_FLOOR - MIN_FLOOR) * min(cell_ent / 1.5, 1.0)
            pred[y, x] = np.maximum(p, floor)
            pred[y, x] /= pred[y, x].sum()
    return pred


def blend_and_finalize(scenarios, weights, observations, initial_grid,
                        observed_stats=None):
    pred = blend_scenarios(scenarios, weights)
    pred = apply_observations(pred, observations, initial_grid=initial_grid)
    # Note: regime_adjust is intentionally disabled. The Bayesian observation
    # update in apply_observations already incorporates regime evidence at
    # observed cells. Applying regime_adjust on top double-counts the evidence
    # and consistently degrades scores (~8 points across all folds).
    pred = _enforce_floor(pred)
    return pred

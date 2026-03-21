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


def apply_observations(prediction, observations):
    pred = prediction.copy()
    for obs in observations:
        for dy in range(obs.vh):
            for dx in range(obs.vw):
                y = obs.vy + dy
                x = obs.vx + dx
                h, w = pred.shape[:2]
                if 0 <= y < h and 0 <= x < w:
                    c = TERRAIN_TO_CLASS.get(obs.grid[dy][dx], 0)
                    one_hot = np.zeros(NUM_CLASSES)
                    one_hot[c] = 1.0
                    pred[y, x] = one_hot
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
    pred = apply_observations(pred, observations)
    if observed_stats:
        try:
            from regime_adjust import adjust_prior_to_regime
            pred = adjust_prior_to_regime(pred, initial_grid, observed_stats)
        except (ImportError, Exception):
            pass
    pred = _enforce_floor(pred)
    return pred

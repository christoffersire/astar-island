#!/usr/bin/env python3
"""
Regime-level adjustment: rescale prior probabilities based on
observed survival rate from API queries.

Instead of blending at the cell level (noisy), we adjust the entire
prior by the ratio between observed and expected regime statistics.
"""

import numpy as np
from feature_predictor import normalize_pred, NUM_CLASSES, W, H, MIN_PROB

# Terrain codes
OCEAN = 10
PLAINS = 11
EMPTY = 0
SETTLEMENT = 1
PORT = 2
RUIN = 3
FOREST = 4
MOUNTAIN = 5


def compute_prior_regime_stats(prior, initial_grid):
    """Compute the regime stats implied by the prior prediction."""
    grid = np.array(initial_grid)
    settl_mask = (grid == SETTLEMENT) | (grid == PORT)

    stats = {}
    if settl_mask.sum() > 0:
        stats["survival"] = float((prior[settl_mask, 1] + prior[settl_mask, 2]).mean())
        stats["to_empty"] = float(prior[settl_mask, 0].mean())
        stats["to_forest"] = float(prior[settl_mask, 4].mean())
        stats["to_ruin"] = float(prior[settl_mask, 3].mean())

    plains_mask = (grid == PLAINS) | (grid == EMPTY)
    if plains_mask.sum() > 0:
        stats["expansion"] = float((prior[plains_mask, 1] + prior[plains_mask, 2]).mean())

    forest_mask = grid == FOREST
    if forest_mask.sum() > 0:
        stats["forest_stability"] = float(prior[forest_mask, 4].mean())
        stats["forest_colonized"] = float((prior[forest_mask, 1] + prior[forest_mask, 2]).mean())

    return stats


def adjust_prior_to_regime(prior, initial_grid, observed_stats):
    """Adjust prior probabilities based on observed regime statistics.

    For each observed stat, compute the ratio observed/expected and
    scale the relevant class probabilities accordingly. Then renormalize.

    observed_stats: dict with keys like 'survival_rate', 'to_empty_rate', etc.
    from detect_regime_from_observations().
    """
    grid = np.array(initial_grid)
    result = prior.copy()

    # Get what the prior expects
    prior_stats = compute_prior_regime_stats(prior, initial_grid)

    # Settlement cells and their neighbors: adjust survival/empty/forest balance
    observed_survival = observed_stats.get("survival_rate")
    prior_survival = prior_stats.get("survival")

    if observed_survival is not None and prior_survival is not None and prior_survival > 0.01:
        survival_ratio = observed_survival / prior_survival

        # Only adjust if the difference is large enough to matter
        # Small deviations are likely query noise, not real regime difference
        n_samples = observed_stats.get("n_observed_settlements", 0)
        # Expected noise: std ≈ sqrt(p(1-p)/n)
        noise_std = np.sqrt(max(prior_survival * (1 - prior_survival), 0.01) / max(n_samples, 1))
        deviation = abs(observed_survival - prior_survival)

        if deviation < noise_std * 1.5:
            # Within noise — don't adjust, trust the prior
            return result

        # Scale adjustment strength by confidence
        # Larger deviation from prior = stronger adjustment
        # More samples = more confident
        confidence = min(1.0, deviation / max(noise_std * 3, 0.01))
        confidence *= min(1.0, n_samples / 10)

        # Dampen the ratio toward 1.0 based on confidence
        survival_ratio = 1.0 + (survival_ratio - 1.0) * confidence
        survival_ratio = np.clip(survival_ratio, 0.2, 3.0)

        # Also compute ratios for other destination classes
        observed_to_empty = observed_stats.get("to_empty_rate", 0)
        prior_to_empty = prior_stats.get("to_empty", 0.01)
        empty_ratio = observed_to_empty / max(prior_to_empty, 0.01)
        empty_ratio = 1.0 + (empty_ratio - 1.0) * confidence
        empty_ratio = np.clip(empty_ratio, 0.3, 3.0)

        observed_to_forest = observed_stats.get("to_forest_rate", 0)
        prior_to_forest = prior_stats.get("to_forest", 0.01)
        forest_ratio = observed_to_forest / max(prior_to_forest, 0.01)
        forest_ratio = 1.0 + (forest_ratio - 1.0) * confidence
        forest_ratio = np.clip(forest_ratio, 0.3, 3.0)

        # Apply to all dynamic cells (not just settlements — the regime affects everything)
        for y in range(H):
            for x in range(W):
                if grid[y, x] in (OCEAN, MOUNTAIN):
                    continue

                p = result[y, x].copy()

                # Scale settlement/port probability
                p[1] *= survival_ratio
                p[2] *= survival_ratio

                # Scale empty probability
                p[0] *= empty_ratio

                # Scale forest probability
                p[4] *= forest_ratio

                # Ruin stays roughly the same (small component)

                result[y, x] = p

    result = np.maximum(result, MIN_PROB)
    result /= result.sum(axis=-1, keepdims=True)
    return result

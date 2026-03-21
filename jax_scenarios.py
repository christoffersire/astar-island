"""JAX-powered gap-fill scenario generation for v7 pipeline.

Generates predictions at interpolated parameter sets to cover regime
zones not represented in the replay data.
Falls back gracefully if JAX is not available.
"""
import json
import os
import numpy as np
from shared_types import Scenario, NUM_CLASSES, TERRAIN_TO_CLASS, is_dynamic

REGIME_KEYS = [
    "raid_prob_base", "global_stress_prob", "winter_food_loss_base",
    "expansion_prob", "collapse_threshold",
]


def build_gap_fill_params(base_params, n_interpolation=10, n_extrapolation=5):
    survival_mods = {
        "raid_prob_base": 0.5, "global_stress_prob": 0.3,
        "winter_food_loss_base": 0.6, "expansion_prob": 2.0, "collapse_threshold": 0.3,
    }
    collapse_mods = {
        "raid_prob_base": 3.0, "global_stress_prob": 4.0,
        "winter_food_loss_base": 2.0, "expansion_prob": 0.3, "collapse_threshold": 2.5,
    }
    param_sets = []
    total = n_interpolation + n_extrapolation
    for i in range(total):
        if i < n_interpolation:
            t = i / max(n_interpolation - 1, 1)
        else:
            t = 1.0 + (i - n_interpolation + 1) * 0.2
        params = dict(base_params)
        for key in REGIME_KEYS:
            if key in base_params:
                base_val = base_params[key]
                surv_val = base_val * survival_mods.get(key, 1.0)
                coll_val = base_val * collapse_mods.get(key, 1.0)
                params[key] = surv_val + t * (coll_val - surv_val)
        param_sets.append(params)
    return param_sets


def _compute_fingerprint_from_prediction(prediction, initial_grid):
    grid = np.asarray(initial_grid)
    settl_mask = (grid == 1) | (grid == 2)
    fp = {}
    if settl_mask.sum() > 0:
        fp["survival_rate"] = float(
            (prediction[settl_mask, 1] + prediction[settl_mask, 2]).mean())
    return fp


def generate_jax_scenarios(initial_grid, base_params, gap_fill_params,
                            n_sims_per=1000):
    try:
        from local_sim_jax import monte_carlo_jax
    except ImportError:
        print("  JAX not available — skipping gap-fill scenarios")
        return []
    grid = np.asarray(initial_grid)
    scenarios = []
    for i, params in enumerate(gap_fill_params):
        try:
            prediction = monte_carlo_jax(grid, params_dict=params, n_runs=n_sims_per)
            prediction = np.asarray(prediction, dtype=np.float64)
            prediction = np.maximum(prediction, 0.001)
            prediction /= prediction.sum(axis=-1, keepdims=True)
            p = np.clip(prediction, 1e-10, 1.0)
            uncertainty = -np.sum(p * np.log(p), axis=-1)
            fingerprint = _compute_fingerprint_from_prediction(prediction, grid)
            scenarios.append(Scenario(
                name=f"jax_gap_{i}", source="jax",
                prediction=prediction, uncertainty=uncertainty,
                fingerprint=fingerprint, prior_weight=0.5,
            ))
        except Exception as e:
            print(f"  JAX scenario {i} failed: {e}")
            continue
    return scenarios

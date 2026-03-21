"""Covariance-based weight optimization for ensemble blending.

Implements portfolio-theory-inspired weight optimization:
1. Compute per-strategy errors from prediction tensors
2. Build shrunk covariance matrices (Ledoit-Wolf)
3. Optimize blend weights to minimize worst-fold KL
"""
from __future__ import annotations

import os
import json
import numpy as np
from core.types import (
    SETTLEMENT, PORT, FOREST, OCEAN, MOUNTAIN,
    H, W, NUM_CLASSES,
)
from core.scoring import weighted_kl_score


def classify_cell_context(terrain_code: int) -> str | None:
    """Map terrain code to context group. Returns None for static cells."""
    if terrain_code in (SETTLEMENT, PORT):
        return "settlement"
    elif terrain_code == FOREST:
        return "forest"
    elif terrain_code in (OCEAN, MOUNTAIN):
        return None
    else:
        return "other"


def compute_strategy_errors(
    data: dict,
    context_groups: bool = True,
) -> dict:
    """Compute per-strategy mean KL errors per round, grouped by cell context.

    Used to build covariance matrices for initial weight estimation.

    Args:
        data: Output of load_collected_predictions().
        context_groups: If True, compute errors per context group.
            If False, only compute global errors.

    Returns:
        errors[group_name][round_id] = np.array of shape (n_strategies,)
    """
    strategy_names = None
    groups = {"global": {}}
    if context_groups:
        groups.update({"settlement": {}, "forest": {}, "other": {}})

    for round_id, entry in data.items():
        if strategy_names is None:
            strategy_names = sorted(entry["predictions"].keys())
        n_strats = len(strategy_names)

        group_kl_sums = {g: np.zeros(n_strats) for g in groups}
        group_counts = {g: 0 for g in groups}

        for seed_idx in range(len(entry["ground_truths"])):
            gt = np.array(entry["ground_truths"][seed_idx])
            grid = np.array(entry["initial_grids"][seed_idx])

            for s_idx, s_name in enumerate(strategy_names):
                pred = entry["predictions"][s_name][seed_idx]
                gt_safe = np.maximum(gt, 1e-10)
                pred_safe = np.maximum(pred, 1e-10)
                cell_kl = np.sum(gt_safe * np.log(gt_safe / pred_safe), axis=-1)

                group_kl_sums["global"][s_idx] += cell_kl.sum()

                if context_groups:
                    for y in range(H):
                        for x in range(W):
                            ctx = classify_cell_context(int(grid[y, x]))
                            if ctx is not None:
                                group_kl_sums[ctx][s_idx] += cell_kl[y, x]

            for y in range(H):
                for x in range(W):
                    ctx = classify_cell_context(int(grid[y, x]))
                    if ctx is not None:
                        group_counts["global"] += 1
                        if context_groups:
                            group_counts[ctx] += 1

        for g in groups:
            if group_counts[g] > 0:
                groups[g][round_id] = group_kl_sums[g] / group_counts[g]
            else:
                groups[g][round_id] = np.zeros(n_strats)

    return groups


def compute_shrunk_covariance(
    errors: np.ndarray,
) -> np.ndarray:
    """Ledoit-Wolf shrinkage toward scaled identity.

    Args:
        errors: shape (n_rounds, n_strategies)

    Returns:
        Shrunk covariance matrix, shape (n_strategies, n_strategies)
    """
    n, p = errors.shape
    if n < 2:
        return np.eye(p)

    sample_cov = np.cov(errors.T, ddof=1)
    if sample_cov.ndim == 0:
        return np.array([[float(sample_cov)]])

    mu = np.trace(sample_cov) / p
    target = mu * np.eye(p)

    x_centered = errors - errors.mean(axis=0)
    sum_sq = 0.0
    for i in range(n):
        diff = np.outer(x_centered[i], x_centered[i]) - sample_cov
        sum_sq += np.sum(diff ** 2)
    beta = sum_sq / (n * n)
    delta = np.sum((sample_cov - target) ** 2)

    if delta == 0:
        return sample_cov

    shrinkage = min(beta / delta, 1.0)
    return (1 - shrinkage) * sample_cov + shrinkage * target


from scipy.optimize import minimize


def blend_predictions(predictions: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    """Weighted average of prediction tensors."""
    stacked = np.stack(predictions)
    return np.tensordot(weights, stacked, axes=([0], [0]))


def _evaluate_blend_kl(weights, data, round_ids, strategy_names):
    """Compute worst-fold weighted KL for a given weight vector."""
    weights = np.array(weights)
    worst_kl = 0.0
    for rid in round_ids:
        entry = data[rid]
        fold_scores = []
        for seed_idx in range(len(entry["ground_truths"])):
            gt = np.array(entry["ground_truths"][seed_idx])
            preds = [entry["predictions"][s][seed_idx] for s in strategy_names]
            blend = blend_predictions(preds, weights)
            score = weighted_kl_score(gt, blend)
            fold_scores.append(score)
        mean_score = np.mean(fold_scores)
        worst_kl = max(worst_kl, 100.0 - mean_score)
    return worst_kl


def optimize_weights(data, covariances, objective="worst_fold_kl"):
    """Find optimal blend weights per context group.

    Uses numerical optimization with actual KL objective.
    Initial point from inverse-covariance (minimum variance portfolio).
    """
    strategy_names = sorted(next(iter(data.values()))["predictions"].keys())
    n_strats = len(strategy_names)
    all_round_ids = sorted(data.keys())

    survival_rounds = [rid for rid in all_round_ids if data[rid]["survival_rate"] >= 0.15]
    collapse_rounds = [rid for rid in all_round_ids if data[rid]["survival_rate"] < 0.15]
    if len(collapse_rounds) < 2:
        collapse_rounds = all_round_ids

    result = {}
    for group_name, cov in covariances.items():
        group_weights = {}
        for regime_label, round_subset in [
            ("survival_weights", survival_rounds),
            ("collapse_weights", collapse_rounds),
        ]:
            try:
                cov_inv = np.linalg.inv(cov)
                ones = np.ones(n_strats)
                w0 = cov_inv @ ones / (ones @ cov_inv @ ones)
                w0 = np.clip(w0, 0, None)
                w0 /= w0.sum()
            except np.linalg.LinAlgError:
                w0 = np.ones(n_strats) / n_strats

            constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
            bounds = [(0.0, 1.0)] * n_strats

            res = minimize(
                _evaluate_blend_kl, w0,
                args=(data, round_subset, strategy_names),
                method="SLSQP", bounds=bounds, constraints=constraints,
                options={"maxiter": 200, "ftol": 1e-8},
            )

            w = res.x
            w = np.clip(w, 0, None)
            w /= w.sum()
            group_weights[regime_label] = w.tolist()
        result[group_name] = group_weights
    return result


def save_weights(weights, strategy_names, path):
    """Save optimized weights as JSON with strategy name mapping."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {"strategy_names": strategy_names, "weights": weights}
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def load_weights(path):
    """Load pre-computed weight tables."""
    with open(path) as f:
        return json.load(f)

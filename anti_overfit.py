"""Anti-overfitting utilities: ensembling, smoothing, complexity caps, stratified reporting."""
import numpy as np


def ensemble_predictions(predictions, weights=None):
    if weights is None:
        weights = [1.0 / len(predictions)] * len(predictions)
    else:
        total = sum(weights)
        weights = [w / total for w in weights]
    result = sum(w * p for w, p in zip(weights, predictions))
    result = np.maximum(result, 1e-8)
    result /= result.sum(axis=-1, keepdims=True)
    return result


def apply_label_smoothing(dist, epsilon=0.05):
    n_classes = dist.shape[-1]
    uniform = np.ones_like(dist) / n_classes
    smoothed = (1 - epsilon) * dist + epsilon * uniform
    smoothed /= smoothed.sum(axis=-1, keepdims=True)
    return smoothed


def cap_model_complexity(n_training_cells, max_params_ratio=0.1):
    max_params = int(n_training_cells * max_params_ratio)
    return {
        "max_params": max_params,
        "suggested_lgb_leaves": min(63, max(7, max_params // 6)),
        "suggested_lgb_rounds": min(300, max(50, max_params // 2)),
        "n_training_cells": n_training_cells,
    }


def regime_stratified_report(fold_scores, regime_map):
    by_regime = {}
    for round_id, score in fold_scores.items():
        regime = regime_map.get(round_id, "unknown")
        by_regime.setdefault(regime, []).append(score)
    report = {}
    for regime, scores in by_regime.items():
        report[f"{regime}_mean"] = float(np.mean(scores))
        report[f"{regime}_scores"] = scores
    all_scores = list(fold_scores.values())
    report["overall_mean"] = float(np.mean(all_scores))
    report["overall_worst"] = float(np.min(all_scores))
    report["overall_std"] = float(np.std(all_scores))
    return report

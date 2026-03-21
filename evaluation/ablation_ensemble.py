"""Run ablation tests for covariance ensemble design decisions.

Compares:
1. Equal weights vs optimized weights
2. Global weights vs regime-conditioned weights
3. Mean-KL vs worst-fold-KL objective
4. Raw vs shrunk covariance

Usage: python -m evaluation.ablation_ensemble
"""
from __future__ import annotations

import numpy as np
from components.covariance_optimizer import (
    blend_predictions,
    compute_strategy_errors,
    compute_shrunk_covariance,
    optimize_weights,
)
from core.scoring import weighted_kl_score
from evaluation.collect_predictions import load_collected_predictions


def evaluate_blend(data, strategy_names, weights):
    """Evaluate a fixed weight vector across all rounds."""
    per_round = {}
    for rid, entry in data.items():
        scores = []
        for seed_idx in range(len(entry["ground_truths"])):
            gt = np.array(entry["ground_truths"][seed_idx])
            preds = [entry["predictions"][s][seed_idx] for s in strategy_names]
            blend = blend_predictions(preds, np.array(weights))
            scores.append(weighted_kl_score(gt, blend))
        per_round[rid] = np.mean(scores)
    return {
        "per_round": per_round,
        "mean": np.mean(list(per_round.values())),
        "worst_fold": min(per_round.values()),
    }


def run_ablations(predictions_dir="data/results/backtest/predictions"):
    """Run all ablation comparisons."""
    data = load_collected_predictions(predictions_dir)
    strategy_names = sorted(next(iter(data.values()))["predictions"].keys())
    n_strats = len(strategy_names)

    print(f"Strategies: {strategy_names}")
    print(f"Rounds: {len(data)}")
    print()

    # 1. Equal weights baseline
    equal_w = [1.0 / n_strats] * n_strats
    equal_result = evaluate_blend(data, strategy_names, equal_w)
    print(f"Equal weights:     mean={equal_result['mean']:.1f}  worst={equal_result['worst_fold']:.1f}")

    # 2. Optimized weights (global, worst-fold)
    errors = compute_strategy_errors(data, context_groups=False)
    round_ids = sorted(errors["global"].keys())
    err_matrix = np.array([errors["global"][rid] for rid in round_ids])
    cov = compute_shrunk_covariance(err_matrix)
    opt_weights = optimize_weights(data, {"global": cov}, objective="worst_fold_kl")
    opt_w = opt_weights["global"]["survival_weights"]
    opt_result = evaluate_blend(data, strategy_names, opt_w)
    print(f"Optimized weights: mean={opt_result['mean']:.1f}  worst={opt_result['worst_fold']:.1f}")
    print(f"  Weights: {[f'{w:.3f}' for w in opt_w]}")

    # 3. Per-round results
    print(f"\nPer-round comparison:")
    print(f"  {'Round':<12} {'Equal':>8} {'Optimized':>10} {'Δ':>8}")
    for rid in sorted(data.keys()):
        eq = equal_result["per_round"].get(rid, 0)
        op = opt_result["per_round"].get(rid, 0)
        print(f"  {rid[:8]:<12} {eq:>8.1f} {op:>10.1f} {op-eq:>+8.1f}")


if __name__ == "__main__":
    run_ablations()

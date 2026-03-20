#!/usr/bin/env python3
"""Full competition-realistic evaluation with all anti-overfitting measures.

Usage:
    python run_full_eval.py                     # default config
    python run_full_eval.py --prior-strength 50 # override param
    python run_full_eval.py --augment           # enable D4 augmentation
"""
import argparse
import json
import numpy as np

from feature_predictor import (
    load_cache, extract_seeds, build_feature_lookup,
    predict_feature_lookup, build_terrain_baseline,
)
from viewport_masked_eval import ViewportMaskedEvaluator
from anti_overfit import regime_stratified_report, ensemble_predictions
from augment import augment_pair


def main():
    parser = argparse.ArgumentParser(description="Competition-realistic evaluation")
    parser.add_argument("--prior-strength", type=float, default=30.0)
    parser.add_argument("--pool-weight", type=float, default=0.3)
    parser.add_argument("--n-queries", type=int, default=50)
    parser.add_argument("--n-stochastic", type=int, default=10)
    parser.add_argument("--augment", action="store_true", help="Use D4 augmentation for training")
    args = parser.parse_args()

    cache = load_cache()
    seeds = extract_seeds(cache)
    print(f"Loaded {len(seeds)} seeds from {len(set(s['round_id'] for s in seeds))} rounds")

    def prior_builder(train_seeds):
        # Optionally augment training data
        effective_seeds = train_seeds
        if args.augment:
            aug_seeds = []
            for s in train_seeds:
                grid_arr = np.array(s["initial_grid"])
                for aug_grid, aug_dist in augment_pair(grid_arr, s["ground_truth"]):
                    aug_seeds.append({
                        "initial_grid": aug_grid.tolist(),
                        "ground_truth": aug_dist,
                        "round_id": s["round_id"],
                    })
            effective_seeds = aug_seeds

        # Build lookup and baseline from (augmented) training seeds
        baseline = build_terrain_baseline(effective_seeds)
        lookup = build_feature_lookup(effective_seeds)
        return lambda grid: predict_feature_lookup(grid, lookup, baseline)

    evaluator = ViewportMaskedEvaluator(
        n_queries=args.n_queries,
        viewport_size=15,
        prior_strength=args.prior_strength,
        pool_weight=args.pool_weight,
        n_stochastic=args.n_stochastic,
    )

    print("Running leave-one-round-out evaluation...")
    results = evaluator.leave_one_round_out(seeds, build_prior_func=prior_builder)

    # Detect regimes from ground truth
    regime_map = {}
    for s in seeds:
        rid = s["round_id"]
        if rid not in regime_map:
            gt = s["ground_truth"]
            settl_prob = gt[:, :, 1].mean() + gt[:, :, 2].mean()
            regime_map[rid] = "collapse" if settl_prob < 0.02 else "survival"

    # Extract fold mean scores for stratified report
    fold_scores = {rid: fold["mean_score"] for rid, fold in results["per_fold"].items()}
    stratified = regime_stratified_report(fold_scores, regime_map)

    print(f"\n{'='*50}")
    print(f"RESULTS (viewport-masked, leave-one-round-out)")
    print(f"{'='*50}")
    print(f"Mean score:     {results['mean_score']:.1f}")
    print(f"Worst fold:     {results['worst_fold']}")
    print(f"\nPer fold:")
    for rid, fold in results["per_fold"].items():
        regime = regime_map.get(rid, "?")
        print(f"  {rid[:8]} ({regime:>8}): {fold['mean_score']:.1f}")
    print(f"\nStratified: {json.dumps(stratified, indent=2)}")
    print(f"\nConfig: prior_strength={args.prior_strength}, "
          f"pool_weight={args.pool_weight}, augment={args.augment}")


if __name__ == "__main__":
    main()

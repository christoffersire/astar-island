#!/usr/bin/env python3
"""Train entropy-weighted CellTransitionModel on GPU.

Usage:
    python gcp/train_xgboost.py --tree-method gpu_hist --max-replays 500
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--replay-dir', type=str, default='data/replays')
    parser.add_argument('--output-dir', type=str, default='results/xgb_training')
    parser.add_argument('--tree-method', type=str, default='gpu_hist')
    parser.add_argument('--max-replays', type=int, default=500)
    parser.add_argument('--n-estimators', type=int, default=200)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    from components.cell_transition_model import CellTransitionModel
    import numpy as np

    # Determine validation rounds
    round_dirs = sorted([d for d in os.listdir(args.replay_dir) if os.path.isdir(os.path.join(args.replay_dir, d))])
    validation_rounds = round_dirs[-2:] if len(round_dirs) > 2 else []
    train_rounds = [r for r in round_dirs if r not in validation_rounds]

    print(f"[train_xgb] Training on {len(train_rounds)} rounds, validating on {len(validation_rounds)}")
    print(f"[train_xgb] tree_method={args.tree_method}, n_estimators={args.n_estimators}, max_replays={args.max_replays}")

    start = time.time()
    model = CellTransitionModel()
    model.fit(
        replay_dir=args.replay_dir,
        include_rounds=train_rounds,
        max_replays_per_seed=args.max_replays,
        entropy_weighted=True,
        xgb_params={
            'tree_method': args.tree_method,
            'n_estimators': args.n_estimators,
            'max_depth': 8,
            'learning_rate': 0.1,
        },
    )
    train_time = time.time() - start

    # Save model
    if model.fitted and model.model_ is not None:
        model_path = os.path.join(args.output_dir, 'model.json')
        model.model_.save_model(model_path)

        # Feature importances
        importances = dict(zip(model.FEATURE_NAMES, model.model_.feature_importances_.tolist()))
        with open(os.path.join(args.output_dir, 'feature_importances.json'), 'w') as f:
            json.dump(importances, f, indent=2)

    # Evaluate on validation rounds
    from core.scoring import weighted_kl_score
    from components.feature_lookup import load_cache, extract_seeds
    from core.types import SETTLEMENT, PORT, OCEAN, H, W, DIRS8

    val_scores = {}
    if os.path.exists('data/ground_truth/cache.json'):
        cache = load_cache('data/ground_truth/cache.json')
        all_seeds = extract_seeds(cache)
        for rid in validation_rounds:
            test_seeds = [s for s in all_seeds if s['round_id'] == rid]
            if not test_seeds:
                continue
            grid = np.array(test_seeds[0]['initial_grid'])
            n_ports = int(np.sum(grid == PORT))
            n_settlements = int(np.sum(grid == SETTLEMENT))
            n_coastal = 0
            for y in range(H):
                for x in range(W):
                    if grid[y, x] == SETTLEMENT:
                        for dy, dx in DIRS8:
                            ny, nx = y + dy, x + dx
                            if 0 <= ny < H and 0 <= nx < W and grid[ny, nx] == OCEAN:
                                n_coastal += 1; break
            rf = {"n_ports": n_ports, "n_settlements": n_settlements, "n_coastal": n_coastal}
            seed_scores = []
            for seed in test_seeds:
                pred = model.predict(np.array(seed['initial_grid']), rf)
                score = weighted_kl_score(seed['ground_truth'], pred)
                seed_scores.append(score)
            val_scores[rid[:8]] = float(np.mean(seed_scores))

    results = {
        'tree_method': args.tree_method,
        'n_estimators': args.n_estimators,
        'max_replays_per_seed': args.max_replays,
        'entropy_weighted': True,
        'train_time_seconds': train_time,
        'validation_scores': val_scores,
        'mean_val_score': float(np.mean(list(val_scores.values()))) if val_scores else None,
    }
    with open(os.path.join(args.output_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print(f"[train_xgb] Training complete in {train_time:.1f}s")
    print(f"[train_xgb] Validation scores: {val_scores}")


if __name__ == '__main__':
    main()

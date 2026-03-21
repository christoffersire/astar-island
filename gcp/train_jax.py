#!/usr/bin/env python3
"""Train JaxPredictor on GPU with given hyperparameters.

Usage:
    python gcp/train_jax.py --hidden-dims 128,64 --lr 1e-3 --epochs 100
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hidden-dims', type=str, default='64,32', help='Comma-separated hidden layer dims')
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--batch-size', type=int, default=4096)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--replay-dir', type=str, default='data/replays')
    parser.add_argument('--output-dir', type=str, default='results/jax_training')
    args = parser.parse_args()

    hidden_dims = tuple(int(x) for x in args.hidden_dims.split(','))
    config_name = f"config_{'_'.join(str(d) for d in hidden_dims)}_lr{args.lr}"
    output_dir = os.path.join(args.output_dir, config_name)
    os.makedirs(output_dir, exist_ok=True)

    print(f"[train_jax] Config: {config_name}")
    print(f"[train_jax] Hidden dims: {hidden_dims}, LR: {args.lr}, Batch: {args.batch_size}, Epochs: {args.epochs}")

    # Determine validation rounds (last 2 alphabetically)
    round_dirs = sorted([d for d in os.listdir(args.replay_dir) if os.path.isdir(os.path.join(args.replay_dir, d))])
    validation_rounds = round_dirs[-2:] if len(round_dirs) > 2 else []
    print(f"[train_jax] Training rounds: {len(round_dirs) - len(validation_rounds)}, Validation: {len(validation_rounds)}")

    from components.jax_predictor import JaxPredictor

    start = time.time()
    predictor = JaxPredictor(hidden_dims=hidden_dims)
    predictor.fit(
        replay_dir=args.replay_dir,
        validation_rounds=validation_rounds,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
    )
    train_time = time.time() - start

    # Save model
    model_path = os.path.join(output_dir, 'model_weights.eqx')
    predictor.save(model_path)

    # Evaluate on validation rounds using competition metric
    from core.scoring import weighted_kl_score
    from components.feature_lookup import load_cache, extract_seeds
    from core.types import SETTLEMENT, PORT, OCEAN, H, W, DIRS8
    import numpy as np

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
                pred = predictor.predict(np.array(seed['initial_grid']), rf)
                score = weighted_kl_score(seed['ground_truth'], pred)
                seed_scores.append(score)
            val_scores[rid[:8]] = float(np.mean(seed_scores))

    # Save results
    results = {
        'config_name': config_name,
        'hidden_dims': list(hidden_dims),
        'lr': args.lr,
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'train_time_seconds': train_time,
        'validation_scores': val_scores,
        'mean_val_score': float(np.mean(list(val_scores.values()))) if val_scores else None,
        'fitted': predictor.fitted,
    }
    with open(os.path.join(output_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print(f"[train_jax] Training complete in {train_time:.1f}s")
    print(f"[train_jax] Validation scores: {val_scores}")
    print(f"[train_jax] Mean val score: {results['mean_val_score']}")
    print(f"[train_jax] Results saved to {output_dir}")


if __name__ == '__main__':
    main()

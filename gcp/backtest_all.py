#!/usr/bin/env python3
"""Run full backtest + diversity analysis across all strategies.

Usage:
    python gcp/backtest_all.py --output-dir results/backtest --n-jobs 44
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def backtest_one_strategy(args_tuple):
    """Run backtest for a single strategy. Used with ProcessPoolExecutor."""
    strategy_name, cache_path, replay_dir, budget = args_tuple
    from strategies.registry import get_strategy
    from evaluation.backtest import backtest_strategy

    # Map name to class
    strategy = get_strategy(strategy_name, cache_path=cache_path, replay_dir=replay_dir)
    strategy_cls = type(strategy)

    result = backtest_strategy(
        strategy_cls,
        cache_path=cache_path,
        replay_dir=replay_dir,
        budget=budget,
    )
    return {
        'strategy_name': result.strategy_name,
        'per_round': result.per_round,
        'per_regime': result.per_regime,
        'overall_mean': result.overall_mean,
        'worst_fold': result.worst_fold,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache-path', type=str, default='data/ground_truth/cache.json')
    parser.add_argument('--replay-dir', type=str, default='data/replays')
    parser.add_argument('--output-dir', type=str, default='results/backtest')
    parser.add_argument('--budget', type=int, default=50)
    parser.add_argument('--n-jobs', type=int, default=4)
    args = parser.parse_args()

    os.makedirs(os.path.join(args.output_dir, 'per_strategy'), exist_ok=True)

    from strategies.registry import list_strategies

    strategies = list_strategies(cache_path=args.cache_path, replay_dir=args.replay_dir)
    strategy_names = [s.name for s in strategies]

    print(f"[backtest] Running backtest for {len(strategy_names)} strategies: {strategy_names}")
    print(f"[backtest] Using {args.n_jobs} parallel workers")

    start = time.time()

    # Parallel backtest
    tasks = [(name, args.cache_path, args.replay_dir, args.budget) for name in strategy_names]

    results = {}
    with ProcessPoolExecutor(max_workers=args.n_jobs) as executor:
        for result in executor.map(backtest_one_strategy, tasks):
            name = result['strategy_name']
            results[name] = result
            print(f"[backtest] {name}: mean={result['overall_mean']:.1f}, worst={result['worst_fold']:.1f}")

            # Save per-strategy results
            with open(os.path.join(args.output_dir, 'per_strategy', f'{name}.json'), 'w') as f:
                json.dump(result, f, indent=2)

    backtest_time = time.time() - start
    print(f"\n[backtest] All backtests complete in {backtest_time:.1f}s")

    # Diversity analysis
    print("\n[backtest] Running diversity analysis...")
    from evaluation.diversity import StrategyDiversityAnalyzer
    import numpy as np

    analyzer = StrategyDiversityAnalyzer()
    strategy_classes = [type(s) for s in strategies]
    analyzer.collect_predictions(
        strategy_classes=strategy_classes,
        cache_path=args.cache_path,
        replay_dir=args.replay_dir,
        budget=args.budget,
    )

    report = analyzer.report()
    print(report)

    # Save diversity results
    with open(os.path.join(args.output_dir, 'diversity_report.md'), 'w') as f:
        f.write(report)

    corr = analyzer.error_correlation_matrix()
    np.save(os.path.join(args.output_dir, 'correlation_matrix.npy'), corr)

    pca = analyzer.pca_analysis()
    with open(os.path.join(args.output_dir, 'pca_analysis.json'), 'w') as f:
        json.dump(pca, f, indent=2)

    # Summary
    summary = {
        'n_strategies': len(strategy_names),
        'strategy_names': strategy_names,
        'backtest_time_seconds': backtest_time,
        'per_strategy_mean': {name: r['overall_mean'] for name, r in results.items()},
        'per_strategy_worst': {name: r['worst_fold'] for name, r in results.items()},
        'pca_effective_dimensions': pca['n_effective_dimensions'],
    }
    with open(os.path.join(args.output_dir, 'summary.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\n[backtest] Results saved to {args.output_dir}")


if __name__ == '__main__':
    main()

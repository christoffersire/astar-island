#!/usr/bin/env python3
"""Measure the value of queries for V10: budget=0 vs 10 vs 25 vs 50.

Runs realistic LOO backtest at each budget level with multiple realizations.
All (round, budget, realization) combinations run in parallel.

Usage:
    python gcp/query_value_experiment.py --n-jobs 58 --output results/query_value.json
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

BUDGETS = [0, 10, 25, 50]
N_REALIZATIONS = 5


def run_one_fold(args_tuple):
    """Run a single (round, budget, realization) backtest fold."""
    held_out_id, all_round_ids, budget, realization, cache_path, replay_dir = args_tuple

    from strategies.v10_validated import V10Strategy
    from evaluation.backtest import make_realistic_query_fn
    from components.feature_lookup import load_cache, extract_seeds
    from core.scoring import weighted_kl_score
    import numpy as np

    cache = load_cache(cache_path)
    all_seeds = extract_seeds(cache)

    train_ids = [rid for rid in all_round_ids if rid != held_out_id]
    test_seeds = [s for s in all_seeds if s["round_id"] == held_out_id]

    strategy = V10Strategy(
        cache_path=cache_path,
        replay_dir=replay_dir,
        train_round_ids=train_ids,
    )

    initial_states = [{"grid": s["initial_grid"]} for s in test_seeds]
    ground_truths = [s["ground_truth"] for s in test_seeds]
    initial_grids = [s["initial_grid"] for s in test_seeds]

    mock_fn = make_realistic_query_fn(
        ground_truths, initial_grids, seed=realization * 1000 + 42
    )

    result = strategy.predict(held_out_id, initial_states, mock_fn, budget)

    seed_scores = []
    for i, seed in enumerate(test_seeds):
        gt = seed["ground_truth"]
        pred = result.predictions[i]
        score = weighted_kl_score(gt, pred)
        seed_scores.append(score)

    mean_score = float(np.mean(seed_scores))
    return {
        "round_id": held_out_id,
        "budget": budget,
        "realization": realization,
        "score": mean_score,
        "per_seed": [float(s) for s in seed_scores],
        "queries_used": result.queries_used,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache-path', type=str, default='data/ground_truth_cache.json')
    parser.add_argument('--replay-dir', type=str, default='data/replays')
    parser.add_argument('--output', type=str, default='results/query_value.json')
    parser.add_argument('--n-jobs', type=int, default=58)
    args = parser.parse_args()

    from components.feature_lookup import load_cache, extract_seeds

    cache = load_cache(args.cache_path)
    all_seeds = extract_seeds(cache)
    all_round_ids = sorted(set(s["round_id"] for s in all_seeds))

    # Build all tasks: (round, budget, realization) triples
    tasks = []
    for held_out_id in all_round_ids:
        for budget in BUDGETS:
            for r in range(N_REALIZATIONS):
                tasks.append((
                    held_out_id, all_round_ids, budget, r,
                    args.cache_path, args.replay_dir,
                ))

    print(f"[query_value] {len(tasks)} tasks = {len(all_round_ids)} rounds × "
          f"{len(BUDGETS)} budgets × {N_REALIZATIONS} realizations")
    print(f"[query_value] Using {args.n_jobs} parallel workers")

    start = time.time()
    results = []
    done = 0

    with ProcessPoolExecutor(max_workers=args.n_jobs) as executor:
        for result in executor.map(run_one_fold, tasks):
            results.append(result)
            done += 1
            if done % 20 == 0:
                elapsed = time.time() - start
                print(f"[query_value] {done}/{len(tasks)} done ({elapsed:.0f}s)")

    elapsed = time.time() - start
    print(f"\n[query_value] All {len(tasks)} tasks complete in {elapsed:.1f}s")

    # Aggregate results
    import numpy as np
    from collections import defaultdict

    by_budget = defaultdict(list)
    by_budget_round = defaultdict(lambda: defaultdict(list))

    for r in results:
        by_budget[r["budget"]].append(r["score"])
        by_budget_round[r["budget"]][r["round_id"]].append(r["score"])

    print("\n=== QUERY VALUE SUMMARY ===")
    print(f"{'Budget':>8} {'Mean':>8} {'Std':>8} {'Worst':>8}")
    print("-" * 36)

    budget_means = {}
    for budget in BUDGETS:
        scores = by_budget[budget]
        # Per-round means (average over realizations first)
        round_means = [np.mean(by_budget_round[budget][rid]) for rid in all_round_ids]
        mean = np.mean(round_means)
        std = np.std(round_means)
        worst = np.min(round_means)
        budget_means[budget] = mean
        print(f"{budget:>8} {mean:>8.2f} {std:>8.2f} {worst:>8.2f}")

    print("\n=== DELTA vs budget=0 ===")
    for budget in BUDGETS[1:]:
        delta = budget_means[budget] - budget_means[0]
        print(f"  budget={budget:>2}: {delta:+.2f} pts")

    print("\n=== PER-ROUND DETAIL ===")
    header = f"{'Round':>10}" + "".join(f"  b={b:>2}" for b in BUDGETS) + "  delta"
    print(header)
    print("-" * len(header))
    for rid in all_round_ids:
        row = f"{rid[:10]}"
        scores_at_budget = []
        for budget in BUDGETS:
            s = np.mean(by_budget_round[budget][rid])
            scores_at_budget.append(s)
            row += f"  {s:5.1f}"
        delta = scores_at_budget[-1] - scores_at_budget[0]
        row += f"  {delta:+.1f}"
        print(row)

    # Save full results
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    output = {
        "budgets": BUDGETS,
        "n_realizations": N_REALIZATIONS,
        "n_rounds": len(all_round_ids),
        "budget_means": {str(b): float(budget_means[b]) for b in BUDGETS},
        "raw_results": results,
        "elapsed_seconds": elapsed,
    }
    with open(args.output, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\n[query_value] Results saved to {args.output}")


if __name__ == '__main__':
    main()

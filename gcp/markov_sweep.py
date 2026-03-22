#!/usr/bin/env python3
"""Markov hyperparameter sweep with realistic backtest.

Tests confidence-dependent Markov blending:
  weight = markov_base + markov_uncertainty_bonus * (1 - confidence)
"""
import sys, os, time, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from concurrent.futures import ProcessPoolExecutor
from itertools import product


def run_config(args):
    name, kwargs = args
    import sys, os, time
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    from evaluation.backtest import backtest_strategy_realistic
    from strategies.v10_validated import V10Strategy

    t0 = time.time()
    result = backtest_strategy_realistic(V10Strategy, n_realizations=5, **kwargs)
    return {
        "name": name,
        "kwargs": kwargs,
        "mean": result.overall_mean,
        "worst": result.worst_fold,
        "per_regime": result.per_regime,
        "elapsed": time.time() - t0,
    }


def main():
    configs = []

    # Baseline: no Markov
    configs.append(("no_markov", {
        "cross_seed_weight": 0.25,
        "markov_base": 0.0,
        "markov_uncertainty_bonus": 0.0,
    }))

    # Sweep markov_base × markov_uncertainty_bonus
    for mb in [0.05, 0.10, 0.15, 0.20, 0.25]:
        for mub in [0.0, 0.10, 0.15, 0.20, 0.30]:
            name = f"mb={mb}_mub={mub}"
            configs.append((name, {
                "cross_seed_weight": 0.25,
                "markov_base": mb,
                "markov_uncertainty_bonus": mub,
            }))

    n_workers = min(len(configs), os.cpu_count() or 4)
    print(f"Markov sweep: {len(configs)} configs, {n_workers} workers", flush=True)
    print(f"Using realistic backtest (5 realizations)\n", flush=True)
    t0 = time.time()

    results = []
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        for r in executor.map(run_config, configs):
            results.append(r)
            surv = r['per_regime'].get('survival', 0)
            coll = r['per_regime'].get('collapse', 0)
            print(f"  {r['name']:>20}: mean={r['mean']:.2f}  worst={r['worst']:.2f}  "
                  f"surv={surv:.2f}  coll={coll:.2f}  ({r['elapsed']:.0f}s)", flush=True)

    results.sort(key=lambda r: r["mean"], reverse=True)

    print(f"\nTotal: {time.time()-t0:.0f}s", flush=True)
    print(f"\n{'='*60}", flush=True)
    print("TOP 10:", flush=True)
    for i, r in enumerate(results[:10]):
        print(f"  {i+1}. {r['name']:>20}: mean={r['mean']:.2f}  worst={r['worst']:.2f}", flush=True)

    baseline = next((r for r in results if r['name'] == 'no_markov'), None)
    if baseline:
        best = results[0]
        print(f"\n  No Markov baseline: {baseline['mean']:.2f}", flush=True)
        print(f"  Best Markov: {best['mean']:.2f} ({best['mean'] - baseline['mean']:+.2f})", flush=True)

    with open("markov_sweep_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved to markov_sweep_results.json", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Quick V10 hyperparameter sweep on GCP (no replays needed).

Sweeps bandwidth and cross_seed_weight using LOO backtest.
Runs all configs in parallel for speed.
"""
import sys, os, time, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from concurrent.futures import ProcessPoolExecutor
from itertools import product


def run_config(args):
    name, kwargs = args
    import sys, os, time
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    from evaluation.backtest import backtest_strategy
    from strategies.v10_validated import V10Strategy

    t0 = time.time()
    result = backtest_strategy(V10Strategy, **kwargs)
    return {
        "name": name,
        "kwargs": {k: v for k, v in kwargs.items()},
        "mean": result.overall_mean,
        "worst": result.worst_fold,
        "per_regime": result.per_regime,
        "elapsed": time.time() - t0,
    }


def main():
    # Parameter grid
    bandwidths = [0.05, 0.07, 0.10, 0.15, 0.20, 0.30]
    cross_seed_weights = [0.0, 0.25, 0.5, 0.75, 1.0]

    configs = []
    for bw, csw in product(bandwidths, cross_seed_weights):
        name = f"bw={bw}_csw={csw}"
        kwargs = {
            "bandwidth": (bw, float('inf')),  # 1D regime (no replays)
            "cross_seed_weight": csw,
            "regime_dims": 1,
            "markov_base": 0.0,  # no replays
            "markov_uncertainty_bonus": 0.0,
        }
        configs.append((name, kwargs))

    print(f"Sweeping {len(configs)} configs with {os.cpu_count()} workers", flush=True)
    t0 = time.time()

    results = []
    with ProcessPoolExecutor(max_workers=min(len(configs), os.cpu_count() or 4)) as executor:
        for r in executor.map(run_config, configs):
            results.append(r)
            print(f"  {r['name']:>25}: mean={r['mean']:.2f}  worst={r['worst']:.2f}", flush=True)

    results.sort(key=lambda r: r["mean"], reverse=True)

    print(f"\nTotal: {time.time()-t0:.1f}s", flush=True)
    print(f"\n{'='*60}", flush=True)
    print("TOP 10 CONFIGS:", flush=True)
    for i, r in enumerate(results[:10]):
        print(f"  {i+1}. {r['name']:>25}: mean={r['mean']:.2f}  worst={r['worst']:.2f}  "
              f"surv={r['per_regime'].get('survival', 0):.2f}  "
              f"coll={r['per_regime'].get('collapse', 0):.2f}", flush=True)

    print(f"\nBOTTOM 5:", flush=True)
    for r in results[-5:]:
        print(f"  {r['name']:>25}: mean={r['mean']:.2f}  worst={r['worst']:.2f}", flush=True)

    # Save results
    with open("sweep_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved to sweep_results.json", flush=True)


if __name__ == "__main__":
    main()

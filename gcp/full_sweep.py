#!/usr/bin/env python3
"""Full V10 sweep with replays: 2D kernel + Markov + cross-seed weight."""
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
        "kwargs": kwargs,
        "mean": result.overall_mean,
        "worst": result.worst_fold,
        "per_regime": result.per_regime,
        "elapsed": time.time() - t0,
    }


def main():
    # Focused grid around known best values
    configs = []

    # Sweep 1: bandwidth_0 x bandwidth_1 (with best csw=0.25)
    for bw0 in [0.07, 0.10, 0.15]:
        for bw1 in [0.03, 0.05, 0.08, float('inf')]:
            name = f"bw=({bw0},{bw1})_csw=0.25"
            dims = 2 if bw1 != float('inf') else 1
            configs.append((name, {
                "bandwidth": (bw0, bw1),
                "cross_seed_weight": 0.25,
                "regime_dims": dims,
                "markov_base": 0.0,
                "markov_uncertainty_bonus": 0.0,
            }))

    # Sweep 2: Markov params (with best bw and csw)
    for mb in [0.0, 0.10, 0.15, 0.20]:
        for mub in [0.0, 0.10, 0.20]:
            if mb == 0.0 and mub == 0.0:
                continue  # already tested above
            name = f"markov_b={mb}_ub={mub}"
            configs.append((name, {
                "bandwidth": (0.10, float('inf')),
                "cross_seed_weight": 0.25,
                "regime_dims": 1,
                "markov_base": mb,
                "markov_uncertainty_bonus": mub,
            }))

    n_workers = min(len(configs), os.cpu_count() or 4)
    print(f"Sweeping {len(configs)} configs with {n_workers} workers", flush=True)
    t0 = time.time()

    results = []
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        for r in executor.map(run_config, configs):
            results.append(r)
            print(f"  {r['name']:>35}: mean={r['mean']:.2f}  worst={r['worst']:.2f}  ({r['elapsed']:.0f}s)", flush=True)

    results.sort(key=lambda r: r["mean"], reverse=True)

    print(f"\nTotal: {time.time()-t0:.1f}s", flush=True)
    print(f"\n{'='*60}", flush=True)
    print("TOP 10 CONFIGS:", flush=True)
    for i, r in enumerate(results[:10]):
        surv = r['per_regime'].get('survival', 0)
        coll = r['per_regime'].get('collapse', 0)
        print(f"  {i+1}. {r['name']:>35}: mean={r['mean']:.2f}  worst={r['worst']:.2f}  surv={surv:.2f}  coll={coll:.2f}", flush=True)

    print(f"\nBOTTOM 5:", flush=True)
    for r in results[-5:]:
        print(f"  {r['name']:>35}: mean={r['mean']:.2f}  worst={r['worst']:.2f}", flush=True)

    # Save
    with open("full_sweep_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print("\nSaved to full_sweep_results.json", flush=True)


if __name__ == "__main__":
    main()

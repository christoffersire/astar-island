#!/usr/bin/env python3
"""Component ablation: test each V10 improvement in isolation.

Uses realistic backtest (fixed year-50 realizations) to measure the
marginal contribution of each component:
  - Class-aware floors (vs uniform floor)
  - Cross-seed pooling (csw=0.25 vs csw=0)
  - Detection obs accumulation (V10 accumulates, V9 doesn't)
  - Bandwidth tuning
"""
import sys, os, time, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from concurrent.futures import ProcessPoolExecutor


def run_config(args):
    name, cls_module, cls_name, n_real, kwargs = args
    import sys, os, time
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    from evaluation.backtest import backtest_strategy_realistic

    mod = __import__(cls_module, fromlist=[cls_name])
    cls = getattr(mod, cls_name)

    t0 = time.time()
    result = backtest_strategy_realistic(cls, n_realizations=n_real, **kwargs)
    return {
        "name": name,
        "mean": result.overall_mean,
        "worst": result.worst_fold,
        "per_regime": result.per_regime,
        "elapsed": time.time() - t0,
    }


def main():
    n_real = 5  # 5 realizations for speed (still stable enough)

    configs = [
        # Baselines
        ("V3Plus (baseline)", "strategies.v3_plus", "V3PlusStrategy", n_real, {}),
        ("V9 (baseline)", "strategies.v9_continuous", "V9Strategy", n_real, {}),

        # V10 full (best config)
        ("V10 full (csw=0.25)", "strategies.v10_validated", "V10Strategy", n_real, {
            "cross_seed_weight": 0.25,
        }),

        # V10 without cross-seed pooling (isolates floor effect)
        ("V10 no pooling", "strategies.v10_validated", "V10Strategy", n_real, {
            "cross_seed_weight": 0.0,
        }),

        # V10 with different bandwidths
        ("V10 bw=0.05", "strategies.v10_validated", "V10Strategy", n_real, {
            "cross_seed_weight": 0.25, "bandwidth": (0.05, float('inf')), "regime_dims": 1,
        }),
        ("V10 bw=0.15", "strategies.v10_validated", "V10Strategy", n_real, {
            "cross_seed_weight": 0.25, "bandwidth": (0.15, float('inf')), "regime_dims": 1,
        }),
        ("V10 bw=0.20", "strategies.v10_validated", "V10Strategy", n_real, {
            "cross_seed_weight": 0.25, "bandwidth": (0.20, float('inf')), "regime_dims": 1,
        }),

        # V10 with different pooling weights
        ("V10 csw=0.10", "strategies.v10_validated", "V10Strategy", n_real, {
            "cross_seed_weight": 0.10,
        }),
        ("V10 csw=0.50", "strategies.v10_validated", "V10Strategy", n_real, {
            "cross_seed_weight": 0.50,
        }),
    ]

    n_workers = min(len(configs), os.cpu_count() or 4)
    print(f"Component ablation: {len(configs)} configs × {n_real} realizations, {n_workers} workers", flush=True)
    print(f"Using realistic backtest (fixed year-50 state per seed)\n", flush=True)

    t0 = time.time()

    results = []
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        for r in executor.map(run_config, configs):
            results.append(r)
            surv = r['per_regime'].get('survival', 0)
            coll = r['per_regime'].get('collapse', 0)
            print(f"  {r['name']:>25}: mean={r['mean']:.2f}  worst={r['worst']:.2f}  "
                  f"surv={surv:.2f}  coll={coll:.2f}  ({r['elapsed']:.0f}s)", flush=True)

    results.sort(key=lambda r: r["mean"], reverse=True)

    print(f"\nTotal: {time.time()-t0:.0f}s", flush=True)

    # Analysis
    print(f"\n{'='*70}", flush=True)
    print("RANKING:", flush=True)
    baseline = None
    for i, r in enumerate(results):
        if r['name'] == 'V9 (baseline)':
            baseline = r['mean']
        delta = f"  ({r['mean'] - baseline:+.2f} vs V9)" if baseline else ""
        print(f"  {i+1}. {r['name']:>25}: {r['mean']:.2f}{delta}", flush=True)

    # Component contributions
    v10_full = next((r for r in results if r['name'] == 'V10 full (csw=0.25)'), None)
    v10_nopool = next((r for r in results if r['name'] == 'V10 no pooling'), None)
    v9 = next((r for r in results if r['name'] == 'V9 (baseline)'), None)

    if v10_full and v10_nopool and v9:
        print(f"\n{'='*70}", flush=True)
        print("COMPONENT CONTRIBUTIONS:", flush=True)
        total_gain = v10_full['mean'] - v9['mean']
        floor_gain = v10_nopool['mean'] - v9['mean']
        pool_gain = v10_full['mean'] - v10_nopool['mean']
        print(f"  Total V10 gain over V9:      {total_gain:+.2f}", flush=True)
        print(f"  Class-aware floors:          {floor_gain:+.2f} ({floor_gain/total_gain*100:.0f}%)" if total_gain > 0 else f"  Class-aware floors:          {floor_gain:+.2f}", flush=True)
        print(f"  Cross-seed pooling (csw=0.25):{pool_gain:+.2f} ({pool_gain/total_gain*100:.0f}%)" if total_gain > 0 else f"  Cross-seed pooling:          {pool_gain:+.2f}", flush=True)

    with open("component_ablation_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved to component_ablation_results.json", flush=True)


if __name__ == "__main__":
    main()

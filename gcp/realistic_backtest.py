#!/usr/bin/env python3
"""Realistic backtest: fixed year-50 realizations, competition-style queries.

Unlike standard backtest (which re-samples every query), this pre-samples
ONE year-50 state per seed and returns consistent viewport observations —
exactly like the real competition API.

Runs multiple realizations per round and averages for stability.
"""
import sys, os, time, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from concurrent.futures import ProcessPoolExecutor


def run_strategy(args):
    name, cls_module, cls_name, n_realizations, kwargs = args
    import sys, os, time
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    from evaluation.backtest import backtest_strategy_realistic

    mod = __import__(cls_module, fromlist=[cls_name])
    cls = getattr(mod, cls_name)

    t0 = time.time()
    result = backtest_strategy_realistic(cls, n_realizations=n_realizations, **kwargs)
    return {
        "name": name,
        "mean": result.overall_mean,
        "worst": result.worst_fold,
        "per_round": result.per_round,
        "per_round_std": result.per_round_std,
        "per_regime": result.per_regime,
        "n_realizations": n_realizations,
        "elapsed": time.time() - t0,
    }


def main():
    n_realizations = 10  # average over 10 stochastic realizations per round

    configs = [
        ("V3Plus", "strategies.v3_plus", "V3PlusStrategy", n_realizations, {}),
        ("V9", "strategies.v9_continuous", "V9Strategy", n_realizations, {}),
        ("V10", "strategies.v10_validated", "V10Strategy", n_realizations, {}),
        ("V10_no_pool", "strategies.v10_validated", "V10Strategy", n_realizations,
         {"cross_seed_weight": 0.0}),
    ]

    print(f"Realistic backtest: {len(configs)} strategies × {n_realizations} realizations", flush=True)
    print(f"Each fold simulates competition: fixed year-50 state, consistent viewport queries\n", flush=True)

    t0 = time.time()

    results = {}
    with ProcessPoolExecutor(max_workers=len(configs)) as executor:
        futures = {executor.submit(run_strategy, c): c[0] for c in configs}
        for future in futures:
            name = futures[future]
            try:
                r = future.result()
                results[name] = r
                print(f"=== {name} === ({r['elapsed']:.0f}s)", flush=True)
                print(f"  Mean: {r['mean']:.2f} ± (worst={r['worst']:.2f})", flush=True)
                print(f"  Per regime: surv={r['per_regime'].get('survival', 0):.2f}  "
                      f"coll={r['per_regime'].get('collapse', 0):.2f}", flush=True)

                # Show per-round with std
                for rid in sorted(r['per_round']):
                    score = r['per_round'][rid]
                    std = r['per_round_std'].get(rid, 0)
                    print(f"    {rid[:8]}: {score:.2f} ±{std:.2f}", flush=True)
                print(flush=True)
            except Exception as e:
                import traceback
                print(f"ERROR {name}: {e}", flush=True)
                traceback.print_exc()

    total = time.time() - t0
    print(f"\n{'='*60}", flush=True)
    print(f"COMPARISON (realistic, {n_realizations} realizations avg):", flush=True)
    for name in ["V3Plus", "V9", "V10", "V10_no_pool"]:
        if name in results:
            r = results[name]
            print(f"  {name:>12}: mean={r['mean']:.2f}  worst={r['worst']:.2f}", flush=True)

    if "V9" in results and "V10" in results:
        d = results["V10"]["mean"] - results["V9"]["mean"]
        print(f"\n  V10 - V9: {d:+.2f}", flush=True)
    if "V3Plus" in results and "V10" in results:
        d2 = results["V10"]["mean"] - results["V3Plus"]["mean"]
        print(f"  V10 - V3Plus: {d2:+.2f}", flush=True)

    print(f"\nTotal: {total:.0f}s", flush=True)

    with open("realistic_backtest_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved to realistic_backtest_results.json", flush=True)


if __name__ == "__main__":
    main()

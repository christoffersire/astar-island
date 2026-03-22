#!/usr/bin/env python3
"""Quick parallel backtest: V3Plus vs V9 vs V10."""
import sys, os, time, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from concurrent.futures import ProcessPoolExecutor


def run_backtest(strategy_name):
    import sys, os, time
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    from evaluation.backtest import backtest_strategy

    if strategy_name == "v9":
        from strategies.v9_continuous import V9Strategy as cls
    elif strategy_name == "v10":
        from strategies.v10_validated import V10Strategy as cls
    elif strategy_name == "v3_plus":
        from strategies.v3_plus import V3PlusStrategy as cls
    else:
        raise ValueError(strategy_name)

    t0 = time.time()
    result = backtest_strategy(cls)
    elapsed = time.time() - t0
    return {
        "name": strategy_name,
        "mean": result.overall_mean,
        "worst": result.worst_fold,
        "per_round": result.per_round,
        "per_regime": result.per_regime,
        "elapsed": elapsed,
    }


def main():
    names = ["v3_plus", "v9", "v10"]
    print(f"Starting parallel backtest: {names}", flush=True)
    t0 = time.time()

    results = {}
    with ProcessPoolExecutor(max_workers=3) as executor:
        futures = {executor.submit(run_backtest, n): n for n in names}
        for future in futures:
            name = futures[future]
            try:
                r = future.result()
                results[name] = r
                print(f"\n=== {name} === (took {r['elapsed']:.1f}s)", flush=True)
                print(f"  Mean: {r['mean']:.2f}, Worst: {r['worst']:.2f}", flush=True)
                for rid, score in sorted(r["per_round"].items()):
                    print(f"    {rid[:8]}: {score:.2f}", flush=True)
                print(f"  Per regime: {r['per_regime']}", flush=True)
            except Exception as e:
                import traceback
                print(f"ERROR {name}: {e}", flush=True)
                traceback.print_exc()

    total = time.time() - t0
    print(f"\nTotal time: {total:.1f}s", flush=True)

    print("\n=== COMPARISON ===", flush=True)
    for name in names:
        if name in results:
            r = results[name]
            print(f"  {name:>10}: mean={r['mean']:.2f}  worst={r['worst']:.2f}", flush=True)

    if "v9" in results and "v10" in results:
        d = results["v10"]["mean"] - results["v9"]["mean"]
        print(f"\n  V10 - V9 delta: {d:+.2f}", flush=True)
    if "v3_plus" in results and "v10" in results:
        d2 = results["v10"]["mean"] - results["v3_plus"]["mean"]
        print(f"  V10 - V3Plus delta: {d2:+.2f}", flush=True)

    with open("backtest_comparison.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nResults saved to backtest_comparison.json", flush=True)


if __name__ == "__main__":
    main()

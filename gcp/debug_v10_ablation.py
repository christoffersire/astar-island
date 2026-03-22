#!/usr/bin/env python3
"""Ablation test: V10 with components disabled to find the bug."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from concurrent.futures import ProcessPoolExecutor
from evaluation.backtest import backtest_strategy


def run_config(config):
    name, kwargs = config
    import sys, os, time
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    from evaluation.backtest import backtest_strategy
    from strategies.v10_validated import V10Strategy

    t0 = time.time()
    result = backtest_strategy(V10Strategy, **kwargs)
    elapsed = time.time() - t0
    return {
        "name": name,
        "mean": result.overall_mean,
        "worst": result.worst_fold,
        "elapsed": elapsed,
    }


configs = [
    # V10 default
    ("V10_default", {}),
    # V10 without cross-seed pooling
    ("V10_no_pooling", {"cross_seed_weight": 0.0}),
    # V10 without cross-seed pooling + 1D regime
    ("V10_no_pool_1D", {"cross_seed_weight": 0.0, "regime_dims": 1}),
    # V10 with lower Markov
    ("V10_no_pool_no_markov", {"cross_seed_weight": 0.0, "markov_base": 0.0, "markov_uncertainty_bonus": 0.0}),
]

print("Starting ablation tests...", flush=True)
t0 = time.time()

with ProcessPoolExecutor(max_workers=len(configs)) as executor:
    futures = {executor.submit(run_config, c): c[0] for c in configs}
    results = {}
    for future in futures:
        name = futures[future]
        r = future.result()
        results[name] = r
        print(f"  {r['name']:>25}: mean={r['mean']:.2f}  worst={r['worst']:.2f}  ({r['elapsed']:.1f}s)", flush=True)

print(f"\nTotal: {time.time()-t0:.1f}s", flush=True)

# Also run V9 and V3Plus for reference
print("\nRunning references...", flush=True)
from strategies.v9_continuous import V9Strategy
from strategies.v3_plus import V3PlusStrategy

v9 = backtest_strategy(V9Strategy)
print(f"  {'V9':>25}: mean={v9.overall_mean:.2f}  worst={v9.worst_fold:.2f}", flush=True)

v3p = backtest_strategy(V3PlusStrategy)
print(f"  {'V3Plus':>25}: mean={v3p.overall_mean:.2f}  worst={v3p.worst_fold:.2f}", flush=True)

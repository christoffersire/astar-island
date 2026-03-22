#!/usr/bin/env python3
"""Quick test: can the new mechanics produce collapse and expansion?"""

import numpy as np
import json
from local_sim import monte_carlo
from fit_families import macro_to_params, compute_fingerprint_from_sim


def main():
    with open('data/ground_truth_cache.json') as f:
        cache = json.load(f)
    grid_raw = cache['rounds'][0]['seeds'][0]['initial_grid']
    if isinstance(grid_raw, dict):
        grid_raw = grid_raw['grid']

    # Test extreme collapse
    collapse_macro = {
        "winter_severity": 0.9,
        "raid_intensity": 0.8,
        "settlement_resilience": 0.0,
        "expansion_pressure": 0.0,
        "forest_reclaim_speed": 0.5,
        "ruin_persistence": 0.0,
        "port_trade_strength": 0.0,
    }
    params = macro_to_params(collapse_macro)
    print(f"Collapse params: stress_prob={params['global_stress_prob']:.3f}, "
          f"stress_sev={params['global_stress_severity']:.3f}, "
          f"base_pop={params['base_population']:.1f}")

    fp = compute_fingerprint_from_sim(grid_raw, params, n_runs=30)
    print(f"\nCollapse fingerprint (target: surv=0.018, exp=0.002, forest=0.971):")
    for k, v in fp.items():
        print(f"  {k:25s}: {v:.4f}")

    # Test survival with expansion
    print("\n" + "=" * 60)
    survival_macro = {
        "winter_severity": 0.2,
        "raid_intensity": 0.3,
        "settlement_resilience": 0.6,
        "expansion_pressure": 0.7,
        "forest_reclaim_speed": 0.1,
        "ruin_persistence": 0.5,
        "port_trade_strength": 0.3,
    }
    params2 = macro_to_params(survival_macro)
    fp2 = compute_fingerprint_from_sim(grid_raw, params2, n_runs=30)
    print(f"\nSurvival fingerprint (target: surv=0.418, exp=0.205, forest=0.663):")
    for k, v in fp2.items():
        print(f"  {k:25s}: {v:.4f}")


if __name__ == "__main__":
    main()

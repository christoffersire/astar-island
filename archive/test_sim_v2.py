#!/usr/bin/env python3
"""Test sim_v2 with different base_death_rate values per round."""
import json, numpy as np
from collections import defaultdict
from sim_v2 import monte_carlo, PARAMS
from feature_predictor import load_cache, extract_seeds, weighted_kl_score
from regime_predictor import classify_round_regime


def main():
    cache = load_cache()
    seeds = extract_seeds(cache)
    rounds = defaultdict(list)
    for s in seeds:
        rounds[s["round_id"]].append(s)

    # From replay analysis:
    # R1 (survival 0.42): overall death 5.2%, base ~0.02
    # R3 (collapse 0.02): overall death 14.9%, base ~0.08
    # R5 (intermediate 0.33): overall death 7.5%, base ~0.03
    # R6 (survival 0.44): overall death 9.3%, base ~0.03

    round_death_rates = {
        "71451d74": 0.02,  # R1 survival
        "76909e29": 0.02,  # R2 survival (similar to R1)
        "f1dac9a9": 0.08,  # R3 collapse
        "8e839974": 0.04,  # R4 harsh survival
        "fd3c92ff": 0.03,  # R5 intermediate
        "ae78003a": 0.03,  # R6 survival
    }

    print("Sim v2 with per-round base_death_rate (50 MC runs):\n")
    for rid, rs in rounds.items():
        seed = rs[0]
        grid = seed["initial_grid"]
        gt = seed["ground_truth"]
        regime, surv = classify_round_regime(rs)

        params = dict(PARAMS)
        params["base_death_rate"] = round_death_rates.get(rid[:8], 0.03)

        pred = monte_carlo(grid, params, n_runs=50)
        pred = np.maximum(pred, 0.01)
        pred /= pred.sum(axis=-1, keepdims=True)

        score = weighted_kl_score(gt, pred)

        g = np.array(grid)
        sm = (g == 1) | (g == 2)
        pred_surv = (pred[sm, 1] + pred[sm, 2]).mean() if sm.sum() > 0 else 0
        gt_surv = (gt[sm, 1] + gt[sm, 2]).mean() if sm.sum() > 0 else 0

        print(f"  {rid[:8]} ({regime}, death_rate={params['base_death_rate']}): "
              f"score={score:.2f}  pred_surv={pred_surv:.3f}  gt_surv={gt_surv:.3f}")

    # Also test: what if we use the WRONG death rate? (simulates not knowing the regime)
    print(f"\n\nWith fixed base_death_rate=0.03 (no regime detection):\n")
    for rid, rs in rounds.items():
        seed = rs[0]
        params = dict(PARAMS)
        params["base_death_rate"] = 0.03

        pred = monte_carlo(seed["initial_grid"], params, n_runs=50)
        pred = np.maximum(pred, 0.01)
        pred /= pred.sum(axis=-1, keepdims=True)

        score = weighted_kl_score(seed["ground_truth"], pred)
        regime, _ = classify_round_regime(rs)
        print(f"  {rid[:8]} ({regime}): score={score:.2f}")


if __name__ == "__main__":
    main()

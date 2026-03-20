#!/usr/bin/env python3
"""Score simulator family bank against ground truth.

For each round:
1. Use correct family (oracle) → what's the ceiling?
2. Use detected family (from simulated queries) → what's realistic?
3. Compare to feature lookup baseline
"""

import json
import numpy as np
from collections import defaultdict

from local_sim import monte_carlo
from feature_predictor import (
    load_cache, extract_seeds, normalize_pred, weighted_kl_score,
    build_feature_lookup, build_terrain_baseline, predict_feature_lookup,
    NUM_CLASSES, W, H, MIN_PROB,
)
from regime_predictor import (
    classify_round_regime, detect_regime_from_observations,
    select_regime_detection_viewports, simulate_query_from_gt,
)


def score_family_on_round(family_params, round_seeds, mc_runs=100):
    """Run simulator with family params, score against ground truth."""
    scores = []
    for seed in round_seeds:
        grid = seed["initial_grid"]
        gt = seed["ground_truth"]

        pred = monte_carlo(grid, family_params, n_runs=mc_runs)
        pred = np.maximum(pred, MIN_PROB)
        pred /= pred.sum(axis=-1, keepdims=True)

        score = weighted_kl_score(gt, pred)
        scores.append(score)
    return scores


def main():
    with open('data/ground_truth_cache.json') as f:
        cache = json.load(f)
    with open('family_bank.json') as f:
        bank = json.load(f)

    seeds = extract_seeds(cache)
    rounds = defaultdict(list)
    for s in seeds:
        rounds[s["round_id"]].append(s)

    # Map round to expected family
    round_family_map = {}
    for rid, round_seeds in rounds.items():
        regime, surv = classify_round_regime(round_seeds)
        round_family_map[rid] = regime
        print(f"Round {rid[:8]}: regime={regime} (survival={surv:.3f})")

    family_name_map = {
        "collapse": "collapse",
        "survival": "survival_moderate",  # default survival
    }

    print(f"\n{'='*70}")
    print("ORACLE EVALUATION (correct family known)")
    print(f"{'='*70}\n")

    mc_runs = 100
    all_oracle_scores = {}

    for rid, round_seeds in rounds.items():
        regime = round_family_map[rid]
        # Try both survival families and pick best
        best_family = None
        best_score = -1

        for fname, fdata in bank.items():
            if regime == "collapse" and "collapse" not in fname:
                continue
            if regime == "survival" and "collapse" in fname:
                continue

            print(f"  {rid[:8]} with '{fname}'... ", end="", flush=True)
            scores = score_family_on_round(fdata["params"], round_seeds, mc_runs=mc_runs)
            avg = np.mean(scores)
            print(f"{avg:.2f}  per-seed: {[f'{s:.1f}' for s in scores]}")

            if avg > best_score:
                best_score = avg
                best_family = fname

        all_oracle_scores[rid] = best_score
        print(f"  → Best family: '{best_family}' = {best_score:.2f}\n")

    print(f"Oracle average: {np.mean(list(all_oracle_scores.values())):.2f}\n")

    # Feature lookup baseline for comparison
    print(f"{'='*70}")
    print("FEATURE LOOKUP BASELINE (regime-specific, for comparison)")
    print(f"{'='*70}\n")

    for rid, round_seeds in rounds.items():
        regime = round_family_map[rid]
        # Train on same-regime seeds from other rounds
        train = [s for s in seeds if s["round_id"] != rid
                 and classify_round_regime([s])[0] == regime]
        if not train:
            # No same-regime training data — use all other rounds
            train = [s for s in seeds if s["round_id"] != rid]

        lookup = build_feature_lookup(train)
        baseline = build_terrain_baseline(train)

        scores = []
        for seed in round_seeds:
            pred = predict_feature_lookup(seed["initial_grid"], lookup, baseline)
            scores.append(weighted_kl_score(seed["ground_truth"], pred))
        print(f"  {rid[:8]} ({regime}): {np.mean(scores):.2f}  "
              f"per-seed: {[f'{s:.1f}' for s in scores]}")

    # Blend test: simulator + feature lookup
    print(f"\n{'='*70}")
    print("BLEND: 50% simulator + 50% feature lookup")
    print(f"{'='*70}\n")

    for rid, round_seeds in rounds.items():
        regime = round_family_map[rid]

        # Get best family params
        if regime == "collapse":
            fparams = bank["collapse"]["params"]
        else:
            # Pick best survival family
            best_fname = None
            best_dist = float('inf')
            for fname, fdata in bank.items():
                if "collapse" not in fname:
                    if fdata["distance"] < best_dist:
                        best_dist = fdata["distance"]
                        best_fname = fname
            fparams = bank[best_fname]["params"]

        # Train feature lookup on same-regime data from other rounds
        train = [s for s in seeds if s["round_id"] != rid
                 and classify_round_regime([s])[0] == regime]
        if not train:
            train = [s for s in seeds if s["round_id"] != rid]
        lookup = build_feature_lookup(train)
        baseline = build_terrain_baseline(train)

        scores = []
        for seed in round_seeds:
            grid = seed["initial_grid"]
            gt = seed["ground_truth"]

            sim_pred = monte_carlo(grid, fparams, n_runs=mc_runs)
            sim_pred = np.maximum(sim_pred, MIN_PROB)
            sim_pred /= sim_pred.sum(axis=-1, keepdims=True)

            feat_pred = predict_feature_lookup(grid, lookup, baseline)

            # Blend
            blended = 0.5 * sim_pred + 0.5 * feat_pred
            blended = np.maximum(blended, MIN_PROB)
            blended /= blended.sum(axis=-1, keepdims=True)

            scores.append(weighted_kl_score(gt, blended))
        print(f"  {rid[:8]} ({regime}): {np.mean(scores):.2f}  "
              f"per-seed: {[f'{s:.1f}' for s in scores]}")


if __name__ == "__main__":
    main()

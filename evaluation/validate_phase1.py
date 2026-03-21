"""Phase 1 validation for V9 pipeline.

Validates two key assumptions:
1. Continuous regime-weighted feature lookup beats binary regime classification.
2. Birth-death simulator produces reasonable predictions.

Usage:
    python evaluation/validate_phase1.py
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
from collections import defaultdict

from components.feature_lookup import (
    load_cache, extract_seeds, build_feature_lookup,
    build_terrain_baseline, predict_feature_lookup,
)
from components.regime_detection import classify_round_regime
from components.post_processing import enforce_floor, normalize
from core.scoring import weighted_kl_score
from simulation.birth_death_sim import BirthDeathSimulator


# ── Helpers ──────────────────────────────────────────────────────────────────

def group_seeds_by_round(seeds):
    """Group seeds into {round_id: [seed, ...]}."""
    rounds = defaultdict(list)
    for s in seeds:
        rounds[s["round_id"]].append(s)
    return dict(rounds)


def compute_survival_rate(seeds_for_round):
    """Compute average settlement survival rate for a round."""
    _, avg_surv = classify_round_regime(seeds_for_round)
    return avg_surv


# ── Validation 1: Weighted Feature Lookup vs Binary ─────────────────────────

def validate_weighted_vs_binary(cache):
    """Leave-one-out comparison of binary vs Gaussian-weighted feature lookup."""
    print("=" * 70)
    print("VALIDATION 1: Weighted Feature Lookup vs Binary Regime Split")
    print("=" * 70)

    all_seeds = extract_seeds(cache)
    rounds = group_seeds_by_round(all_seeds)
    round_ids = sorted(rounds.keys())

    # Precompute survival rates for all rounds
    survival_rates = {}
    for rid in round_ids:
        survival_rates[rid] = compute_survival_rate(rounds[rid])

    binary_scores = []
    weighted_scores = []

    for fold_idx, held_out_id in enumerate(round_ids):
        test_seeds = rounds[held_out_id]
        test_surv = survival_rates[held_out_id]

        # Training seeds = all seeds except held-out round
        train_seeds = [s for s in all_seeds if s["round_id"] != held_out_id]
        train_round_ids = [rid for rid in round_ids if rid != held_out_id]

        # ── Binary approach ──
        # Split training seeds by regime
        collapse_seeds = []
        survival_seeds = []
        for rid in train_round_ids:
            surv = survival_rates[rid]
            if surv < 0.10:
                collapse_seeds.extend(rounds[rid])
            else:
                survival_seeds.extend(rounds[rid])

        # Select matching regime seeds
        if test_surv < 0.10:
            regime_seeds = collapse_seeds if collapse_seeds else train_seeds
        else:
            regime_seeds = survival_seeds if survival_seeds else train_seeds

        # Build unweighted lookup and predict
        binary_baseline = build_terrain_baseline(regime_seeds)
        binary_lookup = build_feature_lookup(regime_seeds)

        binary_seed_scores = []
        for seed in test_seeds:
            pred = predict_feature_lookup(seed["initial_grid"], binary_lookup, binary_baseline)
            pred = enforce_floor(pred)
            pred = normalize(pred)
            score = weighted_kl_score(seed["ground_truth"], pred)
            binary_seed_scores.append(score)
        binary_mean_for_round = np.mean(binary_seed_scores)

        # ── Weighted approach ──
        # Weight ALL training seeds by Gaussian kernel on survival rate distance
        sigma = 0.10
        weights = []
        for s in train_seeds:
            s_surv = survival_rates[s["round_id"]]
            diff = (test_surv - s_surv) / sigma
            w = np.exp(-(diff ** 2))
            weights.append(w)

        weighted_baseline = build_terrain_baseline(train_seeds, weights=weights)
        weighted_lookup = build_feature_lookup(train_seeds, weights=weights)

        weighted_seed_scores = []
        for seed in test_seeds:
            pred = predict_feature_lookup(seed["initial_grid"], weighted_lookup, weighted_baseline)
            pred = enforce_floor(pred)
            pred = normalize(pred)
            score = weighted_kl_score(seed["ground_truth"], pred)
            weighted_seed_scores.append(score)
        weighted_mean_for_round = np.mean(weighted_seed_scores)

        regime_label = "COLLAPSE" if test_surv < 0.10 else "SURVIVAL"
        print(f"  Round {fold_idx + 1:2d}/{len(round_ids)} "
              f"[{regime_label:8s} surv={test_surv:.3f}]  "
              f"Binary={binary_mean_for_round:.2f}  "
              f"Weighted={weighted_mean_for_round:.2f}  "
              f"delta={weighted_mean_for_round - binary_mean_for_round:+.2f}")

        binary_scores.append(binary_mean_for_round)
        weighted_scores.append(weighted_mean_for_round)

    binary_overall = np.mean(binary_scores)
    weighted_overall = np.mean(weighted_scores)
    delta = weighted_overall - binary_overall

    print()
    print(f"  Binary mean:   {binary_overall:.2f}")
    print(f"  Weighted mean: {weighted_overall:.2f}")
    print(f"  Delta:         {delta:+.2f}")
    passed = delta > 1.0
    print(f"  PASS criteria: delta > 1.0 => {'PASS' if passed else 'FAIL'}")
    print()

    return passed, delta


# ── Validation 2: Birth-Death Simulator ─────────────────────────────────────

def interpolate_bd_params(survival_rate):
    """Map survival rate to (death_rate, expansion_rate) via linear interpolation.

    Anchor points:
      collapse (surv=0.05): death=0.145, expansion=0.002
      survival (surv=0.50): death=0.050, expansion=0.028
    """
    surv_low, surv_high = 0.05, 0.50
    death_low, death_high = 0.145, 0.050
    exp_low, exp_high = 0.002, 0.028

    # Clamp survival rate to anchor range
    t = np.clip((survival_rate - surv_low) / (surv_high - surv_low), 0.0, 1.0)

    death_rate = death_low + t * (death_high - death_low)
    expansion_rate = exp_low + t * (exp_high - exp_low)

    return death_rate, expansion_rate


def validate_birth_death(cache):
    """Leave-one-out evaluation of birth-death simulator predictions."""
    print("=" * 70)
    print("VALIDATION 2: Birth-Death Simulator")
    print("=" * 70)
    print("  (14 rounds x 5 seeds x 200 sims — this will take a few minutes)")
    print()

    all_seeds = extract_seeds(cache)
    rounds = group_seeds_by_round(all_seeds)
    round_ids = sorted(rounds.keys())

    # Precompute survival rates for all rounds
    survival_rates = {}
    for rid in round_ids:
        survival_rates[rid] = compute_survival_rate(rounds[rid])

    round_scores = []
    t_start = time.time()

    for fold_idx, held_out_id in enumerate(round_ids):
        test_seeds = rounds[held_out_id]
        test_surv = survival_rates[held_out_id]

        # Map survival rate to simulator parameters
        death_rate, expansion_rate = interpolate_bd_params(test_surv)

        sim = BirthDeathSimulator(death_rate=death_rate, expansion_rate=expansion_rate)

        seed_scores = []
        for seed_idx, seed in enumerate(test_seeds):
            initial_grid = np.array(seed["initial_grid"])

            # Run simulator
            pred = sim.run(
                initial_grid,
                n_years=50,
                n_simulations=200,
                seed=fold_idx * 100 + seed_idx,
            )

            # Post-process
            pred = enforce_floor(pred)
            pred = normalize(pred)

            score = weighted_kl_score(seed["ground_truth"], pred)
            seed_scores.append(score)

        round_mean = np.mean(seed_scores)
        round_scores.append(round_mean)

        regime_label = "COLLAPSE" if test_surv < 0.10 else "SURVIVAL"
        elapsed = time.time() - t_start
        print(f"  Round {fold_idx + 1:2d}/{len(round_ids)} "
              f"[{regime_label:8s} surv={test_surv:.3f}]  "
              f"d={death_rate:.3f} e={expansion_rate:.3f}  "
              f"score={round_mean:.2f}  "
              f"({elapsed:.0f}s elapsed)")

    overall_mean = np.mean(round_scores)
    print()
    print(f"  Overall mean:  {overall_mean:.2f}")
    passed = overall_mean > 75
    print(f"  PASS criteria: mean > 75 => {'PASS' if passed else 'FAIL'}")
    print()

    return passed, overall_mean


# ── Decision Matrix ─────────────────────────────────────────────────────────

def print_decision_matrix(weighted_pass, bd_pass, weighted_delta, bd_mean):
    """Print go/no-go decision based on both validations."""
    print("=" * 70)
    print("DECISION MATRIX")
    print("=" * 70)
    print(f"  Validation 1 (Weighted Lookup): {'PASS' if weighted_pass else 'FAIL'} (delta={weighted_delta:+.2f})")
    print(f"  Validation 2 (Birth-Death Sim): {'PASS' if bd_pass else 'FAIL'} (mean={bd_mean:.2f})")
    print()

    if weighted_pass and bd_pass:
        decision = "Build full V9 (all 3 paths)"
    elif weighted_pass and not bd_pass:
        decision = "V9 without Path 3"
    elif not weighted_pass and bd_pass:
        decision = "Path 3 as primary"
    else:
        decision = "Investigate"

    print(f"  => {decision}")
    print()


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    print()
    print("Phase 1 Validation for V9 Pipeline")
    print("=" * 70)
    print()

    cache = load_cache("data/ground_truth/cache.json")

    weighted_pass, weighted_delta = validate_weighted_vs_binary(cache)
    bd_pass, bd_mean = validate_birth_death(cache)
    print_decision_matrix(weighted_pass, bd_pass, weighted_delta, bd_mean)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Legacy lookup/Markov backtest, without the final XGBoost blend.
Use evaluate_v6.py for the final predictor.

Instead of rebuilding the model from scratch each fold (reading 8000+ replay files),
pre-compute the v2 feature accumulators and Markov transition matrices PER ROUND,
then LOO = sum(all) - held_out_round.

Usage:
  python backtest_v6_fast.py              # all cached rounds
  python backtest_v6_fast.py --quick 5    # first 5 rounds
"""

import json
import os
import sys
import time
import numpy as np
from collections import defaultdict
from glob import glob

from solve_v6 import (
    NUM_CLASSES, MIN_PROB, W, H,
    OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN,
    TERRAIN_TO_CLASS, map_to_class, normalize_pred,
    compute_settlement_distance, compute_settlement_clusters,
    extract_features_v2, cell_context_markov,
    predict_v2_features, predict_markov, ensemble_predict,
    bayesian_blend_observations, estimate_global_rates, detect_regime,
    _neighbors,
)
from solve_v5 import rescale_prediction, blend_observations


def entropy(p):
    p_safe = np.maximum(p, 1e-10)
    return -np.sum(p_safe * np.log(p_safe), axis=-1)


def kl_divergence(p, q):
    p_safe = np.maximum(p, 1e-10)
    q_safe = np.maximum(q, 1e-10)
    return np.sum(p_safe * np.log(p_safe / q_safe), axis=-1)


def weighted_kl_score(gt, pred):
    kl = kl_divergence(gt, pred)
    ent = entropy(gt)
    mask = ent > 0.01
    if mask.sum() == 0:
        return 100.0
    return max(0, min(100, 100 * np.exp(-3 * np.average(kl[mask], weights=ent[mask]))))


def simulate_observations(gt, initial_grid, n_viewports=10):
    grid = np.array(initial_grid)
    from solve_v6 import plan_viewports
    viewports = plan_viewports(grid, n_viewports)
    observations = []
    for vx, vy, vw, vh in viewports:
        obs_grid = []
        for dy in range(vh):
            row = []
            for dx in range(vw):
                y, x = vy + dy, vx + dx
                if y >= H or x >= W:
                    row.append(OCEAN)
                    continue
                cls = np.random.choice(NUM_CLASSES, p=gt[y, x])
                row.append({0: EMPTY, 1: SETTLEMENT, 2: PORT,
                            3: RUIN, 4: FOREST, 5: MOUNTAIN}[cls])
            obs_grid.append(row)
        observations.append({"vx": vx, "vy": vy, "vw": vw, "vh": vh,
                             "grid": obs_grid, "settlements": []})
    return observations


# ── Pre-computation: per-round accumulators ──────────────────────────────────

class RoundAccumulator:
    """Stores v2 feature counts and Markov transitions for one round's data."""
    def __init__(self):
        # v2 feature lookup: {key: [weighted counts per class]}
        self.feature_accum = defaultdict(lambda: np.zeros(NUM_CLASSES))
        self.feature_counts = defaultdict(float)
        self.terrain_accum = defaultdict(lambda: np.zeros(NUM_CLASSES))
        self.terrain_counts = defaultdict(float)
        # Markov transitions: {context: 6x6 count matrix}
        self.markov_transitions = defaultdict(lambda: np.zeros((NUM_CLASSES, NUM_CLASSES)))
        self.markov_direct = defaultdict(lambda: np.zeros(NUM_CLASSES))
        self.markov_direct_n = defaultdict(int)
        # Regime stats
        self.regime_feature_accum = defaultdict(lambda: defaultdict(lambda: np.zeros(NUM_CLASSES)))
        self.regime_feature_counts = defaultdict(lambda: defaultdict(float))
        self.regime_terrain_accum = defaultdict(lambda: defaultdict(lambda: np.zeros(NUM_CLASSES)))
        self.regime_terrain_counts = defaultdict(lambda: defaultdict(float))


def accumulate_gt_seed(acc, grid, gt, weight=1.0):
    """Add one GT seed's data to accumulator."""
    dist_map = compute_settlement_distance(grid)
    cluster_map = compute_settlement_clusters(grid)
    for y in range(H):
        for x in range(W):
            key = extract_features_v2(x, y, grid, dist_map, cluster_map)
            acc.feature_accum[key] += gt[y, x] * weight
            acc.feature_counts[key] += weight
            acc.terrain_accum[grid[y][x]] += gt[y, x] * weight
            acc.terrain_counts[grid[y][x]] += weight


def accumulate_replay(acc, initial_grid, replay, replay_weight=0.1):
    """Add one replay run's data to accumulator."""
    frames = replay["frames"]
    final_grid = frames[-1]["grid"]

    dist_map = compute_settlement_distance(initial_grid)
    cluster_map = compute_settlement_clusters(initial_grid)

    # Detect regime for this replay
    init_pos = set()
    for y in range(H):
        for x in range(W):
            if initial_grid[y][x] in (SETTLEMENT, PORT):
                init_pos.add((x, y))
    n_surv = sum(1 for x, y in init_pos
                 if map_to_class(final_grid[y][x]) in (1, 2))
    surv_rate = n_surv / max(len(init_pos), 1)
    regime = "collapse" if surv_rate < 0.10 else "survival"

    # V2 features from final state
    for y in range(H):
        for x in range(W):
            cls = map_to_class(final_grid[y][x])
            one_hot = np.zeros(NUM_CLASSES)
            one_hot[cls] = 1.0

            key = extract_features_v2(x, y, initial_grid, dist_map, cluster_map)
            acc.feature_accum[key] += one_hot * replay_weight
            acc.feature_counts[key] += replay_weight
            acc.terrain_accum[initial_grid[y][x]] += one_hot * replay_weight
            acc.terrain_counts[initial_grid[y][x]] += replay_weight

            acc.regime_feature_accum[regime][key] += one_hot * replay_weight
            acc.regime_feature_counts[regime][key] += replay_weight
            acc.regime_terrain_accum[regime][initial_grid[y][x]] += one_hot * replay_weight
            acc.regime_terrain_counts[regime][initial_grid[y][x]] += replay_weight

    # Markov transitions
    for t in range(len(frames) - 1):
        grid_t = frames[t]["grid"]
        grid_t1 = frames[t + 1]["grid"]
        for y in range(H):
            for x in range(W):
                ctx = cell_context_markov(initial_grid, x, y)
                if ctx is None:
                    continue
                cls_t = TERRAIN_TO_CLASS.get(grid_t[y][x], 0)
                cls_t1 = TERRAIN_TO_CLASS.get(grid_t1[y][x], 0)
                acc.markov_transitions[ctx][cls_t, cls_t1] += 1

    # Direct year0→50
    for y in range(H):
        for x in range(W):
            ctx = cell_context_markov(initial_grid, x, y)
            if ctx is None:
                continue
            cls_50 = TERRAIN_TO_CLASS.get(final_grid[y][x], 0)
            acc.markov_direct[ctx][cls_50] += 1
            acc.markov_direct_n[ctx] += 1


def subtract_accumulator(total, held_out):
    """Create a new accumulator = total - held_out."""
    result = RoundAccumulator()

    for key in total.feature_accum:
        result.feature_accum[key] = total.feature_accum[key] - held_out.feature_accum.get(key, np.zeros(NUM_CLASSES))
        result.feature_counts[key] = total.feature_counts[key] - held_out.feature_counts.get(key, 0)

    for t in total.terrain_accum:
        result.terrain_accum[t] = total.terrain_accum[t] - held_out.terrain_accum.get(t, np.zeros(NUM_CLASSES))
        result.terrain_counts[t] = total.terrain_counts[t] - held_out.terrain_counts.get(t, 0)

    for ctx in total.markov_transitions:
        result.markov_transitions[ctx] = total.markov_transitions[ctx] - held_out.markov_transitions.get(ctx, np.zeros((NUM_CLASSES, NUM_CLASSES)))

    for ctx in total.markov_direct:
        result.markov_direct[ctx] = total.markov_direct[ctx] - held_out.markov_direct.get(ctx, np.zeros(NUM_CLASSES))
        result.markov_direct_n[ctx] = total.markov_direct_n[ctx] - held_out.markov_direct_n.get(ctx, 0)

    for regime in total.regime_feature_accum:
        for key in total.regime_feature_accum[regime]:
            ho = held_out.regime_feature_accum.get(regime, {}).get(key, np.zeros(NUM_CLASSES))
            result.regime_feature_accum[regime][key] = total.regime_feature_accum[regime][key] - ho
            ho_c = held_out.regime_feature_counts.get(regime, {}).get(key, 0)
            result.regime_feature_counts[regime][key] = total.regime_feature_counts[regime][key] - ho_c
        for t in total.regime_terrain_accum[regime]:
            ho = held_out.regime_terrain_accum.get(regime, {}).get(t, np.zeros(NUM_CLASSES))
            result.regime_terrain_accum[regime][t] = total.regime_terrain_accum[regime][t] - ho
            ho_c = held_out.regime_terrain_counts.get(regime, {}).get(t, 0)
            result.regime_terrain_counts[regime][t] = total.regime_terrain_counts[regime][t] - ho_c

    return result


def accumulator_to_model(acc):
    """Convert accumulator to a model dict usable by solve_v6."""
    lookup = {}
    for key in acc.feature_accum:
        if acc.feature_counts[key] > 0:
            lookup[key] = acc.feature_accum[key] / acc.feature_counts[key]

    baseline = {}
    for t in acc.terrain_accum:
        if acc.terrain_counts[t] > 0:
            baseline[t] = acc.terrain_accum[t] / acc.terrain_counts[t]

    markov_matrices = {}
    for ctx, counts in acc.markov_transitions.items():
        row_sums = counts.sum(axis=1, keepdims=True)
        row_sums = np.maximum(row_sums, 1)
        markov_matrices[ctx] = counts / row_sums

    markov_direct = {}
    for ctx in acc.markov_direct:
        if acc.markov_direct_n[ctx] > 0:
            markov_direct[ctx] = acc.markov_direct[ctx] / acc.markov_direct_n[ctx]

    regime_lookups = {}
    regime_baselines = {}
    for regime in acc.regime_feature_accum:
        rl = {}
        for key in acc.regime_feature_accum[regime]:
            c = acc.regime_feature_counts[regime][key]
            if c > 0:
                rl[key] = acc.regime_feature_accum[regime][key] / c
        regime_lookups[regime] = rl
        rb = {}
        for t in acc.regime_terrain_accum[regime]:
            c = acc.regime_terrain_counts[regime][t]
            if c > 0:
                rb[t] = acc.regime_terrain_accum[regime][t] / c
        regime_baselines[regime] = rb

    return {
        "lookup": lookup,
        "baseline": baseline,
        "regime_lookups": regime_lookups,
        "regime_baselines": regime_baselines,
        "markov_matrices": markov_matrices,
        "markov_direct": markov_direct,
        "stats": {"n_feature_keys": len(lookup), "n_markov_contexts": len(markov_matrices)},
    }


# ── Main ─────────────────────────────────────────────────────────────────────

def run_backtest(max_rounds=None):
    t0 = time.time()
    print("=" * 60)
    print("LEGACY LOOKUP/MARKOV BACKTEST")
    print("  pre-compute once, LOO by subtraction")
    print("=" * 60)

    # Load all GT
    with open("data/ground_truth_cache.json") as f:
        cache = json.load(f)

    all_gt = {}  # round_id -> [{seed_index, initial_grid, ground_truth}]
    for rnd in cache["rounds"]:
        rid = rnd["round_id"]
        seeds = []
        for s in rnd["seeds"]:
            gt = s.get("ground_truth")
            ig = s.get("initial_grid")
            if gt is None or ig is None:
                continue
            if isinstance(ig, dict) and "grid" in ig:
                ig = ig["grid"]
            seeds.append({"seed_index": s.get("seed_index", len(seeds)),
                          "initial_grid": ig, "ground_truth": np.array(gt)})
        if seeds:
            all_gt[rid] = seeds

    round_ids = sorted(all_gt.keys())
    print(f"GT rounds: {len(round_ids)}, seeds: {sum(len(s) for s in all_gt.values())}")

    # Map round IDs to replay dirs
    replay_dir = "data/replays"
    rid_to_replay_dir = {}
    if os.path.exists(replay_dir):
        for d in os.listdir(replay_dir):
            for rid in round_ids:
                if d.startswith(rid[:8]):
                    rid_to_replay_dir[rid] = os.path.join(replay_dir, d)

    print(f"Replay dirs matched: {len(rid_to_replay_dir)}")

    # ── Phase 1: Pre-compute per-round accumulators ──────────────────
    print(f"\n[Phase 1] Pre-computing accumulators per round...")

    per_round_acc = {}
    total_acc = RoundAccumulator()
    max_replays = 100

    for i, rid in enumerate(round_ids):
        acc = RoundAccumulator()

        # GT data
        for seed in all_gt[rid]:
            accumulate_gt_seed(acc, seed["initial_grid"], seed["ground_truth"], weight=1.0)

        # Replay data
        rdir = rid_to_replay_dir.get(rid)
        if rdir:
            for seed_dir_name in sorted(os.listdir(rdir)):
                seed_path = os.path.join(rdir, seed_dir_name)
                if not os.path.isdir(seed_path):
                    continue
                files = sorted(glob(os.path.join(seed_path, "replay_*.json")))[:max_replays]
                if not files:
                    continue
                with open(files[0]) as f:
                    first = json.load(f)
                initial_grid = first["frames"][0]["grid"]

                for fname in files:
                    with open(fname) as f:
                        replay = json.load(f)
                    accumulate_replay(acc, initial_grid, replay, replay_weight=0.1)

        per_round_acc[rid] = acc

        # Add to total
        for key in acc.feature_accum:
            total_acc.feature_accum[key] += acc.feature_accum[key]
            total_acc.feature_counts[key] += acc.feature_counts[key]
        for t in acc.terrain_accum:
            total_acc.terrain_accum[t] += acc.terrain_accum[t]
            total_acc.terrain_counts[t] += acc.terrain_counts[t]
        for ctx in acc.markov_transitions:
            total_acc.markov_transitions[ctx] += acc.markov_transitions[ctx]
        for ctx in acc.markov_direct:
            total_acc.markov_direct[ctx] += acc.markov_direct[ctx]
            total_acc.markov_direct_n[ctx] += acc.markov_direct_n[ctx]
        for regime in acc.regime_feature_accum:
            for key in acc.regime_feature_accum[regime]:
                total_acc.regime_feature_accum[regime][key] += acc.regime_feature_accum[regime][key]
                total_acc.regime_feature_counts[regime][key] += acc.regime_feature_counts[regime][key]
            for t in acc.regime_terrain_accum[regime]:
                total_acc.regime_terrain_accum[regime][t] += acc.regime_terrain_accum[regime][t]
                total_acc.regime_terrain_counts[regime][t] += acc.regime_terrain_counts[regime][t]

        elapsed = time.time() - t0
        print(f"  [{i+1}/{len(round_ids)}] {rid[:8]}: "
              f"{len(acc.feature_accum)} feat keys, "
              f"{sum(int(m.sum()) for m in acc.markov_transitions.values()):,} markov trans "
              f"({elapsed:.0f}s)", flush=True)

    print(f"\n  Total: {len(total_acc.feature_accum)} feature keys, "
          f"{len(total_acc.markov_transitions)} Markov contexts")

    # ── Phase 2: LOO evaluation ──────────────────────────────────────
    test_rounds = round_ids[:max_rounds] if max_rounds else round_ids
    print(f"\n[Phase 2] LOO evaluation on {len(test_rounds)} rounds...")

    n_stochastic = 5
    results_v5 = []
    results_v6 = []

    for held_out in test_rounds:
        loo_acc = subtract_accumulator(total_acc, per_round_acc[held_out])
        model = accumulator_to_model(loo_acc)
        has_markov = bool(model["markov_matrices"])

        v5_scores = []
        v6_scores = []

        for seed in all_gt[held_out]:
            gt = seed["ground_truth"]
            grid = seed["initial_grid"]
            run_v5 = []
            run_v6 = []

            for run_idx in range(n_stochastic):
                np.random.seed(42 + run_idx)
                obs = simulate_observations(gt, grid, n_viewports=10)
                glob_rates = estimate_global_rates(obs, grid)

                # v5: feature-only + v5 rescale + v5 blend
                base = predict_v2_features(grid, model["lookup"], model["baseline"])
                v5r = rescale_prediction(base, grid, glob_rates)
                v5f = blend_observations(v5r, obs, grid)
                run_v5.append(weighted_kl_score(gt, v5f))

                # v6: ensemble + regime + v5 rescale + bayesian
                regime, _ = detect_regime(obs, grid)
                if regime == "uncertain":
                    regime = "survival"
                ens = ensemble_predict(grid, model, regime=regime, ensemble_alpha=0.7)
                ens_r = rescale_prediction(ens, grid, glob_rates)
                ens_b = bayesian_blend_observations(ens_r, obs, grid, prior_strength=30.0)
                run_v6.append(weighted_kl_score(gt, ens_b))

            v5_scores.append(np.mean(run_v5))
            v6_scores.append(np.mean(run_v6))

        v5_avg = np.mean(v5_scores)
        v6_avg = np.mean(v6_scores)
        results_v5.append(v5_avg)
        results_v6.append(v6_avg)
        print(f"  {held_out[:8]}: v5={v5_avg:.1f}  v6={v6_avg:.1f}  delta={v6_avg-v5_avg:+.1f}")

    # Summary
    total_time = time.time() - t0
    print(f"\n{'=' * 60}")
    print("LEGACY SUMMARY (without XGBoost)")
    print(f"{'=' * 60}")
    print(f"  {'':20s} {'mean':>7s}  {'worst':>7s}  {'best':>7s}  {'std':>6s}")
    print(f"  {'v5_baseline':20s} {np.mean(results_v5):7.2f}  "
          f"{np.min(results_v5):7.2f}  {np.max(results_v5):7.2f}  {np.std(results_v5):6.2f}")
    print(f"  {'v6_lookup_markov':20s} {np.mean(results_v6):7.2f}  "
          f"{np.min(results_v6):7.2f}  {np.max(results_v6):7.2f}  {np.std(results_v6):6.2f}")
    delta = np.mean(results_v6) - np.mean(results_v5)
    print(f"\n  v5 → v6: {np.mean(results_v5):.2f} → {np.mean(results_v6):.2f} ({delta:+.2f})")
    print(f"  Total time: {total_time:.0f}s")


if __name__ == "__main__":
    max_r = None
    for i, arg in enumerate(sys.argv[1:], 1):
        if arg == "--quick":
            max_r = int(sys.argv[i + 1]) if i + 1 < len(sys.argv) else 5
    run_backtest(max_rounds=max_r)

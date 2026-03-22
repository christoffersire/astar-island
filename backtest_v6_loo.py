#!/usr/bin/env python3
"""
Proper LOO backtest for solve_v6 — rebuilds model per fold.

Excludes the held-out round from BOTH ground truth cache AND replay data,
eliminating data leakage. Tests on all available GT rounds.

Usage:
  python backtest_v6_loo.py                  # full LOO
  python backtest_v6_loo.py --quick 3        # test 3 rounds
  python backtest_v6_loo.py --rounds 7,8,9   # test specific rounds
"""

import json
import os
import sys
import time
import numpy as np
from collections import defaultdict

from solve_v6 import (
    NUM_CLASSES, MIN_PROB, W, H,
    OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN,
    map_to_class, normalize_pred,
    predict_v2_features, predict_markov, ensemble_predict,
    bayesian_blend_observations, estimate_global_rates, detect_regime,
)
from solve_v5 import rescale_prediction, blend_observations
from build_replay_model_v2 import build_v2_model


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
    """Simulate API observations by sampling from GT distribution."""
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
                terrain_map = {0: EMPTY, 1: SETTLEMENT, 2: PORT,
                               3: RUIN, 4: FOREST, 5: MOUNTAIN}
                row.append(terrain_map[cls])
            obs_grid.append(row)
        observations.append({
            "vx": vx, "vy": vy, "vw": vw, "vh": vh,
            "grid": obs_grid, "settlements": [],
        })
    return observations


def load_all_gt(path="data/ground_truth_cache.json"):
    """Load all GT rounds keyed by round_id."""
    with open(path) as f:
        cache = json.load(f)
    rounds = {}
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
            seeds.append({
                "seed_index": s.get("seed_index", len(seeds)),
                "initial_grid": ig,
                "ground_truth": np.array(gt),
            })
        if seeds:
            rounds[rid] = seeds
    return rounds


def get_round_id_prefix(full_id):
    """Get the directory prefix used in data/replays/ for a round ID."""
    # Replay dirs use full UUID or prefix
    replay_dir = "data/replays"
    if not os.path.exists(replay_dir):
        return None
    for d in os.listdir(replay_dir):
        if d.startswith(full_id[:8]):
            return d
    return None


def build_loo_gt_cache(all_rounds, held_out_id, path="/tmp/loo_gt_cache.json"):
    """Write a temporary GT cache excluding the held-out round."""
    rounds_data = []
    for rid, seeds in all_rounds.items():
        if rid == held_out_id:
            continue
        rounds_data.append({
            "round_id": rid,
            "seeds": [
                {
                    "seed_index": s["seed_index"],
                    "initial_grid": s["initial_grid"],
                    "ground_truth": s["ground_truth"].tolist(),
                }
                for s in seeds
            ],
        })
    cache = {"rounds": rounds_data}
    with open(path, "w") as f:
        json.dump(cache, f)
    return path


def run_backtest(max_rounds=None, specific_rounds=None):
    t0 = time.time()
    print("=" * 60)
    print("BACKTEST v6 — Proper Leave-One-Round-Out")
    print("  (rebuilds model per fold, no data leakage)")
    print("=" * 60)

    all_rounds = load_all_gt()
    round_ids = sorted(all_rounds.keys())
    print(f"GT available: {len(all_rounds)} rounds, "
          f"{sum(len(s) for s in all_rounds.values())} seeds")

    # Map round IDs to replay dir names
    replay_dir = "data/replays"
    replay_round_dirs = set(os.listdir(replay_dir)) if os.path.exists(replay_dir) else set()
    print(f"Replay dirs available: {len(replay_round_dirs)}")

    if specific_rounds:
        round_ids = [rid for rid in round_ids if any(rid.startswith(p) for p in specific_rounds)]
    if max_rounds:
        round_ids = round_ids[:max_rounds]

    print(f"Testing: {len(round_ids)} held-out rounds\n")

    n_stochastic_runs = 5
    results_v5 = []
    results_v6 = []

    for fold_idx, held_out in enumerate(round_ids):
        fold_start = time.time()
        held_prefix = get_round_id_prefix(held_out)

        print(f"[{fold_idx+1}/{len(round_ids)}] Held out: {held_out[:8]} "
              f"({len(all_rounds[held_out])} seeds)")

        # Build LOO GT cache (excludes held-out round)
        loo_gt_path = build_loo_gt_cache(all_rounds, held_out)
        n_train_gt = sum(len(s) for rid, s in all_rounds.items() if rid != held_out)

        # Build LOO replay model (excludes held-out round's replays)
        # Create a temp replay dir symlink structure excluding held-out
        import tempfile
        with tempfile.TemporaryDirectory() as tmp_replay_dir:
            for d in replay_round_dirs:
                if held_prefix and d == held_prefix:
                    continue  # exclude held-out round
                src = os.path.join(replay_dir, d)
                dst = os.path.join(tmp_replay_dir, d)
                os.symlink(os.path.abspath(src), dst)

            n_train_replay_dirs = len(os.listdir(tmp_replay_dir))

            model = build_v2_model(
                replay_dir=tmp_replay_dir,
                gt_cache_path=loo_gt_path,
                gt_weight=1.0,
                replay_weight=0.1,
                max_replays_per_seed=50,  # fewer for speed
            )

        has_markov = bool(model.get("markov_matrices"))

        # Score held-out seeds
        v5_seed_scores = []
        v6_seed_scores = []

        for seed in all_rounds[held_out]:
            gt = seed["ground_truth"]
            grid = seed["initial_grid"]

            run_v5 = []
            run_v6 = []

            for run_idx in range(n_stochastic_runs):
                np.random.seed(42 + run_idx)
                obs = simulate_observations(gt, grid, n_viewports=10)
                global_rates = estimate_global_rates(obs, grid)

                # v5 baseline: feature-only + v5 rescale + v5 blend
                base_pred = predict_v2_features(grid, model["lookup"], model["baseline"])
                v5r = rescale_prediction(base_pred, grid, global_rates)
                v5f = blend_observations(v5r, obs, grid)
                run_v5.append(weighted_kl_score(gt, v5f))

                # v6: ensemble + regime + v5 rescale + bayesian blend
                regime, _ = detect_regime(obs, grid)
                if regime == "uncertain":
                    regime = "survival"
                ens = ensemble_predict(grid, model, regime=regime,
                                       ensemble_alpha=0.7)
                ens_r = rescale_prediction(ens, grid, global_rates)
                ens_b = bayesian_blend_observations(ens_r, obs, grid,
                                                     prior_strength=30.0)
                run_v6.append(weighted_kl_score(gt, ens_b))

            v5_seed_scores.append(np.mean(run_v5))
            v6_seed_scores.append(np.mean(run_v6))

        v5_round = np.mean(v5_seed_scores)
        v6_round = np.mean(v6_seed_scores)
        results_v5.append(v5_round)
        results_v6.append(v6_round)

        elapsed = time.time() - fold_start
        print(f"  v5={v5_round:.1f}  v6={v6_round:.1f}  "
              f"delta={v6_round - v5_round:+.1f}  "
              f"(GT={n_train_gt}, replays={n_train_replay_dirs} dirs, "
              f"{elapsed:.0f}s)")

    # Summary
    total = time.time() - t0
    print(f"\n{'=' * 60}")
    print("SUMMARY (proper LOO, no data leakage)")
    print(f"{'=' * 60}")
    print(f"  {'':25s} {'mean':>7s}  {'worst':>7s}  {'best':>7s}")
    print(f"  {'v5_baseline':25s} {np.mean(results_v5):7.2f}  "
          f"{np.min(results_v5):7.2f}  {np.max(results_v5):7.2f}")
    print(f"  {'v6_full':25s} {np.mean(results_v6):7.2f}  "
          f"{np.min(results_v6):7.2f}  {np.max(results_v6):7.2f}")
    delta = np.mean(results_v6) - np.mean(results_v5)
    print(f"\n  v5 → v6: {np.mean(results_v5):.2f} → {np.mean(results_v6):.2f} ({delta:+.2f})")
    print(f"  Total time: {total:.0f}s")


if __name__ == "__main__":
    max_rounds = None
    specific = None

    for i, arg in enumerate(sys.argv[1:], 1):
        if arg == "--quick":
            max_rounds = int(sys.argv[i + 1]) if i + 1 < len(sys.argv) else 3
        elif arg == "--rounds":
            specific = sys.argv[i + 1].split(",") if i + 1 < len(sys.argv) else None

    run_backtest(max_rounds=max_rounds, specific_rounds=specific)

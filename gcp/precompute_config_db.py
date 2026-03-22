#!/usr/bin/env python3
"""Pre-compute a config → performance database for instant round-time config selection.

Sweeps ALL V10 configs × ALL rounds × N realizations and stores results.
At round time, filter by similar rounds and pick the best config — no compute needed.

Run this between rounds whenever new GT data is added.

Usage:
    python gcp/precompute_config_db.py --n-jobs 58 --output results/config_db.json

With 5 VMs:
    Each VM runs a partition: --partition 0/5, --partition 1/5, etc.
    Merge with: python gcp/precompute_config_db.py --merge results/config_db_*.json
"""
import argparse
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# ── Config grid ──────────────────────────────────────────────────────────────
BANDWIDTH_0 = [0.05, 0.07, 0.10, 0.12, 0.15, 0.20]
MARKOV_BASE = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]
MARKOV_UNCERTAINTY = [0.0, 0.10, 0.20, 0.30]
CROSS_SEED_WEIGHT = [0.0, 0.10, 0.25, 0.40]
# regime_dims=1 always (2D confirmed no effect), bandwidth[1]=inf
N_REALIZATIONS = 5


def generate_configs():
    """Generate all config combinations."""
    configs = []
    for bw0, mb, mub, csw in itertools.product(
        BANDWIDTH_0, MARKOV_BASE, MARKOV_UNCERTAINTY, CROSS_SEED_WEIGHT
    ):
        configs.append({
            "bandwidth": (bw0, float('inf')),
            "markov_base": mb,
            "markov_uncertainty_bonus": mub,
            "cross_seed_weight": csw,
            "regime_dims": 1,
        })
    return configs


def run_one_task(args_tuple):
    """Run a single (config_idx, round, realization) backtest."""
    config_idx, config, held_out_id, all_round_ids, realization, cache_path, replay_dir = args_tuple

    from strategies.v10_validated import V10Strategy
    from evaluation.backtest import make_realistic_query_fn
    from components.feature_lookup import load_cache, extract_seeds
    from core.scoring import weighted_kl_score
    import numpy as np

    cache = load_cache(cache_path)
    all_seeds = extract_seeds(cache)

    train_ids = [rid for rid in all_round_ids if rid != held_out_id]
    test_seeds = [s for s in all_seeds if s["round_id"] == held_out_id]

    strategy = V10Strategy(
        cache_path=cache_path,
        replay_dir=replay_dir,
        train_round_ids=train_ids,
        **config,
    )

    initial_states = [{"grid": s["initial_grid"]} for s in test_seeds]
    ground_truths = [s["ground_truth"] for s in test_seeds]
    initial_grids = [s["initial_grid"] for s in test_seeds]

    mock_fn = make_realistic_query_fn(
        ground_truths, initial_grids, seed=realization * 1000 + 42
    )

    result = strategy.predict(held_out_id, initial_states, mock_fn, budget=50)

    seed_scores = []
    for i, seed in enumerate(test_seeds):
        score = weighted_kl_score(seed["ground_truth"], result.predictions[i])
        seed_scores.append(float(score))

    return {
        "config_idx": config_idx,
        "round_id": held_out_id,
        "realization": realization,
        "mean_score": float(np.mean(seed_scores)),
        "per_seed": seed_scores,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache-path', type=str, default='data/ground_truth_cache.json')
    parser.add_argument('--replay-dir', type=str, default='data/replays')
    parser.add_argument('--output', type=str, default='results/config_db.json')
    parser.add_argument('--n-jobs', type=int, default=58)
    parser.add_argument('--partition', type=str, default=None,
                        help='Partition spec: "K/N" to run partition K of N (0-indexed)')
    parser.add_argument('--merge', nargs='+', default=None,
                        help='Merge multiple partition result files')
    args = parser.parse_args()

    # ── Merge mode ───────────────────────────────────────────────────────
    if args.merge:
        merged = {"configs": None, "rounds": None, "results": []}
        for path in args.merge:
            with open(path) as f:
                data = json.load(f)
                if merged["configs"] is None:
                    merged["configs"] = data["configs"]
                    merged["rounds"] = data["rounds"]
                merged["results"].extend(data["results"])
        merged["n_results"] = len(merged["results"])
        with open(args.output, 'w') as f:
            json.dump(merged, f)
        print(f"Merged {len(args.merge)} files → {merged['n_results']} results → {args.output}")
        return

    # ── Generate tasks ───────────────────────────────────────────────────
    from components.feature_lookup import load_cache, extract_seeds
    from evaluation.backtest import compute_round_map_features
    from collections import defaultdict

    cache = load_cache(args.cache_path)
    all_seeds = extract_seeds(cache)
    all_round_ids = sorted(set(s["round_id"] for s in all_seeds))

    # Compute map features per round (stored in output for round-time lookup)
    rounds_by_id = defaultdict(list)
    for s in all_seeds:
        rounds_by_id[s["round_id"]].append(s)
    round_features = {}
    for rid in all_round_ids:
        round_features[rid] = compute_round_map_features(rounds_by_id[rid])

    configs = generate_configs()
    print(f"[config_db] {len(configs)} configs × {len(all_round_ids)} rounds × "
          f"{N_REALIZATIONS} realizations = {len(configs) * len(all_round_ids) * N_REALIZATIONS} tasks")

    # Build all tasks
    all_tasks = []
    for ci, config in enumerate(configs):
        for rid in all_round_ids:
            for r in range(N_REALIZATIONS):
                all_tasks.append((ci, config, rid, all_round_ids, r,
                                  args.cache_path, args.replay_dir))

    # Apply partitioning if specified
    if args.partition:
        k, n = map(int, args.partition.split('/'))
        chunk_size = len(all_tasks) // n
        start = k * chunk_size
        end = start + chunk_size if k < n - 1 else len(all_tasks)
        all_tasks = all_tasks[start:end]
        print(f"[config_db] Partition {k}/{n}: tasks {start}-{end} ({len(all_tasks)} tasks)")

    print(f"[config_db] Running {len(all_tasks)} tasks on {args.n_jobs} workers")

    start_time = time.time()
    results = []
    done = 0

    with ProcessPoolExecutor(max_workers=args.n_jobs) as executor:
        for result in executor.map(run_one_task, all_tasks):
            results.append(result)
            done += 1
            if done % 500 == 0:
                elapsed = time.time() - start_time
                rate = done / elapsed
                remaining = (len(all_tasks) - done) / rate
                print(f"[config_db] {done}/{len(all_tasks)} done "
                      f"({elapsed:.0f}s elapsed, ~{remaining:.0f}s remaining)")

    elapsed = time.time() - start_time
    print(f"\n[config_db] {len(results)} tasks complete in {elapsed:.1f}s")

    # ── Save results ─────────────────────────────────────────────────────
    # Serialize configs (convert tuples to lists for JSON)
    serializable_configs = []
    for c in configs:
        sc = dict(c)
        sc["bandwidth"] = list(sc["bandwidth"])
        serializable_configs.append(sc)

    output = {
        "configs": serializable_configs,
        "rounds": {rid: round_features[rid] for rid in all_round_ids},
        "n_configs": len(configs),
        "n_rounds": len(all_round_ids),
        "n_realizations": N_REALIZATIONS,
        "n_results": len(results),
        "elapsed_seconds": elapsed,
        "results": results,
    }

    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(output, f)
    print(f"[config_db] Saved to {args.output}")

    # ── Quick summary ────────────────────────────────────────────────────
    import numpy as np
    from collections import defaultdict

    # Aggregate: per-config mean score (averaged over rounds and realizations)
    config_scores = defaultdict(list)
    for r in results:
        config_scores[r["config_idx"]].append(r["mean_score"])

    ranked = sorted(config_scores.items(), key=lambda x: -np.mean(x[1]))
    print(f"\n=== TOP 10 CONFIGS (global mean) ===")
    for ci, scores in ranked[:10]:
        c = configs[ci]
        print(f"  [{ci:>4}] mean={np.mean(scores):.2f} std={np.std(scores):.2f} "
              f"bw={c['bandwidth'][0]:.2f} mb={c['markov_base']:.2f} "
              f"mub={c['markov_uncertainty_bonus']:.2f} csw={c['cross_seed_weight']:.2f}")

    default_idx = next(i for i, c in enumerate(configs)
                       if c["bandwidth"][0] == 0.10 and c["markov_base"] == 0.15
                       and c["markov_uncertainty_bonus"] == 0.20
                       and c["cross_seed_weight"] == 0.25)
    default_mean = np.mean(config_scores[default_idx])
    best_mean = np.mean(ranked[0][1])
    print(f"\n  Default config [{default_idx}]: {default_mean:.2f}")
    print(f"  Best config [{ranked[0][0]}]: {best_mean:.2f}")
    print(f"  Potential gain: {best_mean - default_mean:+.2f} pts")


if __name__ == '__main__':
    main()

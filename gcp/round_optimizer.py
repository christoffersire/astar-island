#!/usr/bin/env python3
"""Live round optimizer: find the best V10 config for THIS round's maps.

Two modes:
  1. Database lookup (instant): Query pre-computed config_db.json
  2. Live sweep (2-5 min on GCP): Sweep configs on similar historical rounds

Usage:
    # Mode 1: Instant lookup from pre-computed database
    python gcp/round_optimizer.py --from-db results/config_db.json \
        --n-settlements 12 --n-ports 3

    # Mode 2: Live sweep (run on GCP VM)
    python gcp/round_optimizer.py --sweep \
        --n-settlements 12 --n-ports 3 --n-coastal 5 \
        --n-jobs 58

    # Mode 3: Both — lookup first, then fine-tune around the optimum
    python gcp/round_optimizer.py --from-db results/config_db.json --refine \
        --n-settlements 12 --n-ports 3 --n-jobs 58
"""
import argparse
import itertools
import json
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def map_similarity(a, b):
    """Similarity distance between two map feature dicts."""
    return (
        abs(a.get("n_settlements", 0) - b.get("n_settlements", 0))
        + 3 * abs(a.get("n_ports", 0) - b.get("n_ports", 0))
    )


def lookup_from_db(db_path, target_features, max_distance=15.0, top_k=10):
    """Find best configs from pre-computed database for maps similar to target."""
    import numpy as np

    with open(db_path) as f:
        db = json.load(f)

    configs = db["configs"]
    rounds_info = db["rounds"]
    results = db["results"]

    # Find similar rounds and compute similarity weights
    similar_rounds = {}
    for rid, features in rounds_info.items():
        dist = map_similarity(target_features, features)
        if dist <= max_distance:
            # Gaussian weight: closer rounds count more
            weight = math.exp(-(dist / 5.0) ** 2)
            similar_rounds[rid] = {"distance": dist, "weight": weight, "features": features}

    if not similar_rounds:
        print(f"WARNING: No similar rounds found within distance {max_distance}")
        print(f"Target: {target_features}")
        for rid, features in rounds_info.items():
            d = map_similarity(target_features, features)
            print(f"  {rid[:8]}: distance={d:.1f} features={features}")
        return None

    print(f"Found {len(similar_rounds)} similar rounds (max_distance={max_distance}):")
    for rid, info in sorted(similar_rounds.items(), key=lambda x: x[1]["distance"]):
        print(f"  {rid[:8]}: dist={info['distance']:.1f} weight={info['weight']:.3f} "
              f"settl={info['features']['n_settlements']} ports={info['features']['n_ports']}")

    # Score each config: weighted average over similar rounds
    config_scores = defaultdict(lambda: {"weighted_sum": 0.0, "weight_sum": 0.0, "scores": []})

    for r in results:
        rid = r["round_id"]
        if rid not in similar_rounds:
            continue
        w = similar_rounds[rid]["weight"]
        ci = r["config_idx"]
        config_scores[ci]["weighted_sum"] += w * r["mean_score"]
        config_scores[ci]["weight_sum"] += w
        config_scores[ci]["scores"].append(r["mean_score"])

    # Rank by weighted mean
    ranked = []
    for ci, data in config_scores.items():
        if data["weight_sum"] > 0:
            wmean = data["weighted_sum"] / data["weight_sum"]
            ranked.append((ci, wmean, np.std(data["scores"]), data["scores"]))

    ranked.sort(key=lambda x: -x[1])

    print(f"\n=== TOP {top_k} CONFIGS FOR THIS MAP ===")
    print(f"{'Rank':>4} {'Idx':>5} {'WMean':>7} {'Std':>6}  Config")
    print("-" * 80)
    for rank, (ci, wmean, std, scores) in enumerate(ranked[:top_k]):
        c = configs[ci]
        bw = c["bandwidth"][0] if isinstance(c["bandwidth"], list) else c["bandwidth"]
        print(f"{rank+1:>4} [{ci:>4}] {wmean:>7.2f} {std:>6.2f}  "
              f"bw={bw:.2f} mb={c['markov_base']:.2f} "
              f"mub={c['markov_uncertainty_bonus']:.2f} csw={c['cross_seed_weight']:.2f}")

    # Find default config for comparison
    default_ci = None
    for ci, c in enumerate(configs):
        bw = c["bandwidth"][0] if isinstance(c["bandwidth"], list) else c["bandwidth"]
        if (bw == 0.10 and c["markov_base"] == 0.15
                and c["markov_uncertainty_bonus"] == 0.20 and c["cross_seed_weight"] == 0.25):
            default_ci = ci
            break

    if default_ci is not None and default_ci in config_scores:
        d = config_scores[default_ci]
        dmean = d["weighted_sum"] / d["weight_sum"] if d["weight_sum"] > 0 else 0
        best_ci, best_mean = ranked[0][0], ranked[0][1]
        print(f"\n  Default config [{default_ci}]: {dmean:.2f}")
        print(f"  Best config [{best_ci}]: {best_mean:.2f}")
        print(f"  Expected gain: {best_mean - dmean:+.2f} pts")

    return {
        "top_configs": [
            {
                "config_idx": ci,
                "config": configs[ci],
                "weighted_mean": wmean,
                "std": std,
            }
            for ci, wmean, std, _ in ranked[:top_k]
        ],
        "similar_rounds": {rid: info for rid, info in similar_rounds.items()},
    }


def run_sweep_task(args_tuple):
    """Run a single (config, round, realization) for the live sweep."""
    config, held_out_id, all_round_ids, realization, cache_path, replay_dir = args_tuple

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

    scores = [float(weighted_kl_score(test_seeds[i]["ground_truth"], result.predictions[i]))
              for i in range(len(test_seeds))]

    return {
        "config": config,
        "round_id": held_out_id,
        "realization": realization,
        "mean_score": float(np.mean(scores)),
    }


def live_sweep(target_features, configs, cache_path, replay_dir, n_jobs, n_realizations=5, max_distance=15.0):
    """Run a live sweep of configs on similar rounds."""
    import numpy as np
    from components.feature_lookup import load_cache, extract_seeds
    from evaluation.backtest import compute_round_map_features

    cache = load_cache(cache_path)
    all_seeds = extract_seeds(cache)
    all_round_ids = sorted(set(s["round_id"] for s in all_seeds))

    # Find similar rounds
    rounds_by_id = defaultdict(list)
    for s in all_seeds:
        rounds_by_id[s["round_id"]].append(s)

    similar_round_ids = []
    for rid in all_round_ids:
        features = compute_round_map_features(rounds_by_id[rid])
        dist = map_similarity(target_features, features)
        if dist <= max_distance:
            similar_round_ids.append(rid)

    if not similar_round_ids:
        similar_round_ids = all_round_ids  # Fallback to all rounds
        print(f"WARNING: No similar rounds, using all {len(similar_round_ids)} rounds")
    else:
        print(f"Sweeping on {len(similar_round_ids)} similar rounds")

    # Build tasks
    tasks = []
    for config in configs:
        for rid in similar_round_ids:
            for r in range(n_realizations):
                tasks.append((config, rid, all_round_ids, r, cache_path, replay_dir))

    total = len(tasks)
    print(f"[sweep] {len(configs)} configs × {len(similar_round_ids)} rounds × "
          f"{n_realizations} realizations = {total} tasks on {n_jobs} workers")

    start = time.time()
    results = []
    done = 0

    with ProcessPoolExecutor(max_workers=n_jobs) as executor:
        for result in executor.map(run_sweep_task, tasks):
            results.append(result)
            done += 1
            if done % 100 == 0:
                print(f"[sweep] {done}/{total} ({time.time() - start:.0f}s)")

    elapsed = time.time() - start
    print(f"[sweep] Done in {elapsed:.1f}s")

    # Aggregate by config
    config_key = lambda c: (c["bandwidth"][0], c["markov_base"],
                            c["markov_uncertainty_bonus"], c["cross_seed_weight"])

    config_results = defaultdict(list)
    for r in results:
        key = config_key(r["config"])
        config_results[key].append(r["mean_score"])

    ranked = sorted(config_results.items(), key=lambda x: -np.mean(x[1]))

    print(f"\n=== TOP 10 CONFIGS (live sweep) ===")
    for i, (key, scores) in enumerate(ranked[:10]):
        bw, mb, mub, csw = key
        print(f"  {i+1:>2}. mean={np.mean(scores):.2f} std={np.std(scores):.2f} "
              f"bw={bw:.2f} mb={mb:.2f} mub={mub:.2f} csw={csw:.2f}")

    # Return winning config
    best_key = ranked[0][0]
    return {
        "bandwidth": (best_key[0], float('inf')),
        "markov_base": best_key[1],
        "markov_uncertainty_bonus": best_key[2],
        "cross_seed_weight": best_key[3],
        "regime_dims": 1,
    }


def generate_full_grid():
    """Full config grid for live sweep."""
    configs = []
    for bw0, mb, mub, csw in itertools.product(
        [0.05, 0.07, 0.10, 0.12, 0.15, 0.20],
        [0.0, 0.05, 0.10, 0.15, 0.20, 0.25],
        [0.0, 0.10, 0.20, 0.30],
        [0.0, 0.10, 0.25, 0.40],
    ):
        configs.append({
            "bandwidth": (bw0, float('inf')),
            "markov_base": mb,
            "markov_uncertainty_bonus": mub,
            "cross_seed_weight": csw,
            "regime_dims": 1,
        })
    return configs


def generate_refinement_grid(base_config):
    """Fine-grained grid around a base config for refinement."""
    bw0 = base_config["bandwidth"][0] if isinstance(base_config["bandwidth"], list) else base_config["bandwidth"]
    mb = base_config["markov_base"]
    mub = base_config["markov_uncertainty_bonus"]
    csw = base_config["cross_seed_weight"]

    def neighborhood(center, step, n=5):
        return [round(center + (i - n // 2) * step, 4) for i in range(n)]

    configs = []
    for bw, m, mu, c in itertools.product(
        [max(0.03, v) for v in neighborhood(bw0, 0.01)],
        [max(0.0, v) for v in neighborhood(mb, 0.02)],
        [max(0.0, v) for v in neighborhood(mub, 0.03)],
        [max(0.0, v) for v in neighborhood(csw, 0.05)],
    ):
        configs.append({
            "bandwidth": (bw, float('inf')),
            "markov_base": m,
            "markov_uncertainty_bonus": mu,
            "cross_seed_weight": c,
            "regime_dims": 1,
        })
    return configs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n-settlements', type=int, required=True)
    parser.add_argument('--n-ports', type=int, required=True)
    parser.add_argument('--n-coastal', type=int, default=0)
    parser.add_argument('--from-db', type=str, default=None, help='Pre-computed config DB path')
    parser.add_argument('--sweep', action='store_true', help='Run live sweep')
    parser.add_argument('--refine', action='store_true', help='Refine around DB optimum')
    parser.add_argument('--cache-path', type=str, default='data/ground_truth_cache.json')
    parser.add_argument('--replay-dir', type=str, default='data/replays')
    parser.add_argument('--n-jobs', type=int, default=58)
    parser.add_argument('--n-realizations', type=int, default=5)
    parser.add_argument('--output', type=str, default=None)
    args = parser.parse_args()

    target = {
        "n_settlements": args.n_settlements,
        "n_ports": args.n_ports,
        "n_coastal": args.n_coastal,
    }
    print(f"Target map: settlements={target['n_settlements']}, "
          f"ports={target['n_ports']}, coastal={target['n_coastal']}")

    best_config = None

    # Mode 1: Database lookup
    if args.from_db:
        print(f"\n=== DATABASE LOOKUP ({args.from_db}) ===")
        result = lookup_from_db(args.from_db, target)
        if result and result["top_configs"]:
            best_config = result["top_configs"][0]["config"]

    # Mode 2: Live sweep
    if args.sweep:
        print(f"\n=== LIVE SWEEP (full grid) ===")
        configs = generate_full_grid()
        best_config = live_sweep(
            target, configs, args.cache_path, args.replay_dir,
            args.n_jobs, args.n_realizations,
        )

    # Mode 3: Refine around DB optimum
    if args.refine and best_config:
        print(f"\n=== REFINEMENT (fine grid around optimum) ===")
        configs = generate_refinement_grid(best_config)
        print(f"Testing {len(configs)} configs near optimum")
        best_config = live_sweep(
            target, configs, args.cache_path, args.replay_dir,
            args.n_jobs, args.n_realizations,
        )

    if best_config:
        print(f"\n{'='*60}")
        print(f"RECOMMENDED CONFIG:")
        bw = best_config["bandwidth"]
        if isinstance(bw, list):
            bw = tuple(bw)
        print(f"  bandwidth=({bw[0]}, inf)")
        print(f"  markov_base={best_config['markov_base']}")
        print(f"  markov_uncertainty_bonus={best_config['markov_uncertainty_bonus']}")
        print(f"  cross_seed_weight={best_config['cross_seed_weight']}")
        print(f"  regime_dims=1")
        print(f"{'='*60}")

        if args.output:
            with open(args.output, 'w') as f:
                json.dump({"recommended_config": best_config, "target_features": target}, f, indent=2)
            print(f"Saved to {args.output}")


if __name__ == '__main__':
    main()

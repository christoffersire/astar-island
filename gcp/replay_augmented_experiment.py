#!/usr/bin/env python3
"""Experiment: Replay-augmented feature lookup.

Each replay year-50 frame provides a single stochastic outcome per cell.
Convert to pseudo-GT (one-hot per cell) and augment training data.

Key insight: build_feature_lookup takes seeds with (initial_grid, ground_truth).
Replay year-50 frames can be converted to pseudo-GT where each cell is one-hot
for the observed class. With many replays, the average converges to the true GT.

Approaches tested:
  A) Naive: treat each replay as a full-weight seed (noisy, likely hurts)
  B) Averaged: average all replays per round/seed into smooth pseudo-GT
  C) Weighted: use replays at reduced weight (0.1-0.5) relative to GT
  D) Regime-matched: only augment with replays from similar-regime rounds
"""
import sys, os, time, json
import numpy as np
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


def load_replay_pseudo_gt(replay_dir, round_id, seed_idx, max_replays=100):
    """Load replay year-50 frames and convert to pseudo-GT.

    Returns list of (40, 40, 6) arrays — one per replay.
    Each cell is one-hot for the observed class at year 50.
    """
    from core.types import TERRAIN_TO_CLASS, NUM_CLASSES, H, W

    seed_dir = os.path.join(replay_dir, round_id, f"seed_{seed_idx}")
    if not os.path.isdir(seed_dir):
        return []

    replay_files = sorted(f for f in os.listdir(seed_dir) if f.endswith('.json'))[:max_replays]
    pseudo_gts = []

    for fname in replay_files:
        try:
            with open(os.path.join(seed_dir, fname)) as f:
                replay = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue

        frames = replay.get("frames", [])
        if not frames:
            continue

        # Year 50 = last frame
        year50_grid = frames[-1].get("grid", [])
        if len(year50_grid) < H:
            continue

        # Convert to one-hot pseudo-GT
        pgt = np.zeros((H, W, NUM_CLASSES), dtype=np.float64)
        for y in range(H):
            for x in range(W):
                terrain = year50_grid[y][x]
                cls = TERRAIN_TO_CLASS.get(terrain, 0)
                pgt[y, x, cls] = 1.0

        pseudo_gts.append(pgt)

    return pseudo_gts


def build_averaged_pseudo_gt(replay_dir, round_id, seed_idx, max_replays=100):
    """Average all replays into a smooth pseudo-GT per seed.

    This is the cleanest approach: each cell gets a probability distribution
    estimated from the frequency of each class across replays.
    """
    from core.types import NUM_CLASSES, H, W

    pseudo_gts = load_replay_pseudo_gt(replay_dir, round_id, seed_idx, max_replays)
    if not pseudo_gts:
        return None

    # Average across replays → smooth pseudo-GT
    avg = np.mean(pseudo_gts, axis=0)

    # Add small floor to avoid zeros (replays may not cover rare events)
    avg = np.maximum(avg, 0.001)
    avg /= avg.sum(axis=-1, keepdims=True)

    return avg


def make_augmented_seeds(seeds, replay_dir, approach="averaged", replay_weight=0.3, max_replays=50):
    """Create augmented training seeds by adding replay pseudo-GT.

    Args:
        seeds: Original GT seeds.
        replay_dir: Path to replay directory.
        approach: "averaged" (smooth avg of replays per seed) or
                  "individual" (each replay as a separate low-weight seed).
        replay_weight: Weight for replay seeds relative to GT seeds (0-1).
        max_replays: Max replays to load per seed.

    Returns:
        (augmented_seeds, augmented_weights) where seeds have initial_grid + ground_truth
        and weights are per-seed floats.
    """
    augmented_seeds = list(seeds)  # Start with original GT seeds
    weights = [1.0] * len(seeds)  # GT seeds get weight 1.0

    # Group seeds by round
    rounds = defaultdict(list)
    for s in seeds:
        rounds[s["round_id"]].append(s)

    for round_id, round_seeds in rounds.items():
        for s in round_seeds:
            seed_idx = round_seeds.index(s)
            initial_grid = s["initial_grid"]

            if approach == "averaged":
                # One smooth pseudo-GT per seed
                avg_pgt = build_averaged_pseudo_gt(
                    replay_dir, round_id, seed_idx, max_replays
                )
                if avg_pgt is not None:
                    augmented_seeds.append({
                        "initial_grid": initial_grid,
                        "ground_truth": avg_pgt,
                        "round_id": round_id,
                    })
                    weights.append(replay_weight)

            elif approach == "individual":
                # Each replay as a separate seed
                pseudo_gts = load_replay_pseudo_gt(
                    replay_dir, round_id, seed_idx, max_replays
                )
                for pgt in pseudo_gts:
                    augmented_seeds.append({
                        "initial_grid": initial_grid,
                        "ground_truth": pgt,
                        "round_id": round_id,
                    })
                    weights.append(replay_weight / max(len(pseudo_gts), 1))

    return augmented_seeds, weights


def run_experiment(args):
    config_name, approach, replay_weight, max_replays = args
    import sys, os, time
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    from evaluation.backtest import backtest_strategy_realistic
    from strategies.v10_validated import V10Strategy

    # Subclass V10 to use augmented feature lookup
    aug_approach = approach
    aug_replay_weight = replay_weight
    aug_max_replays = max_replays
    aug_name = f"v10_aug_{config_name}"

    class V10Augmented(V10Strategy):
        name = aug_name
        _approach = aug_approach
        _replay_weight = aug_replay_weight
        _max_replays = aug_max_replays

        def _load_training_data(self, round_id):
            seeds, round_survivals = super()._load_training_data(round_id)
            if not seeds or self._approach == "none" or not os.path.exists(self.replay_dir):
                return seeds, round_survivals

            aug_seeds, aug_weights = make_augmented_seeds(
                seeds, self.replay_dir,
                approach=self._approach,
                replay_weight=self._replay_weight,
                max_replays=self._max_replays,
            )
            self._aug_weights = aug_weights
            return aug_seeds, round_survivals

    t0 = time.time()
    result = backtest_strategy_realistic(
        V10Augmented, n_realizations=3, cross_seed_weight=0.25
    )
    return {
        "name": config_name,
        "approach": approach,
        "replay_weight": replay_weight,
        "mean": result.overall_mean,
        "worst": result.worst_fold,
        "per_regime": result.per_regime,
        "elapsed": time.time() - t0,
    }


def main():
    configs = [
        # Baselines
        ("baseline_no_aug", "none", 0.0, 0),

        # Averaged pseudo-GT approaches (smooth)
        ("avg_w0.1", "averaged", 0.1, 50),
        ("avg_w0.3", "averaged", 0.3, 50),
        ("avg_w0.5", "averaged", 0.5, 50),
        ("avg_w1.0", "averaged", 1.0, 50),

        # Individual replay approaches (noisy)
        ("ind_w0.1", "individual", 0.1, 20),
        ("ind_w0.3", "individual", 0.3, 20),

        # More replays
        ("avg_w0.3_r100", "averaged", 0.3, 100),
    ]

    n_workers = min(len(configs), os.cpu_count() or 4)
    print(f"Replay augmentation experiment: {len(configs)} configs, {n_workers} workers", flush=True)
    t0 = time.time()

    results = []
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        for r in executor.map(run_experiment, configs):
            results.append(r)
            surv = r['per_regime'].get('survival', 0)
            coll = r['per_regime'].get('collapse', 0)
            print(f"  {r['name']:>20}: mean={r['mean']:.2f}  worst={r['worst']:.2f}  "
                  f"surv={surv:.2f}  coll={coll:.2f}  ({r['elapsed']:.0f}s)", flush=True)

    results.sort(key=lambda r: r["mean"], reverse=True)

    print(f"\nTotal: {time.time()-t0:.0f}s", flush=True)
    print(f"\n{'='*60}", flush=True)
    print("RANKING:", flush=True)
    for i, r in enumerate(results):
        print(f"  {i+1}. {r['name']:>20}: mean={r['mean']:.2f}  worst={r['worst']:.2f}", flush=True)

    with open("replay_augment_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved to replay_augment_results.json", flush=True)


if __name__ == "__main__":
    main()

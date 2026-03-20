#!/usr/bin/env python3
"""
Phase 0: Validate /replay endpoint against /analysis ground truth.

For completed round/seed pairs:
- Call /replay N times to build empirical terrain distributions
- Compare against /analysis ground truth
- Measure convergence at 10, 25, 50, 100 runs
- Compare scores against solve_v2 baseline
"""

import json
import os
import time
import numpy as np
import requests

from feature_predictor import (
    weighted_kl_score, entropy, kl_divergence,
    load_cache, extract_seeds, normalize_pred,
    build_feature_lookup, build_terrain_baseline, predict_feature_lookup,
    NUM_CLASSES, W, H, MIN_PROB,
)
from regime_predictor import classify_round_regime

TOKEN = os.environ.get("AINM_TOKEN", "")
BASE = "https://api.ainm.no"

session = requests.Session()
session.headers["Authorization"] = f"Bearer {TOKEN}"

# Terrain code to class mapping
def map_to_class(cell_value):
    if cell_value in (0, 10, 11):
        return 0
    return {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}.get(cell_value, 0)


def call_replay(round_id, seed_index):
    """Call /replay endpoint with retry on rate limit."""
    for attempt in range(10):
        resp = session.post(f"{BASE}/astar-island/replay", json={
            "round_id": round_id,
            "seed_index": seed_index,
        })
        if resp.status_code == 429:
            wait = 2 ** attempt
            print(f"    Rate limited, waiting {wait}s...", flush=True)
            time.sleep(wait)
            continue
        resp.raise_for_status()
        return resp.json()
    resp.raise_for_status()


def get_analysis(round_id, seed_index):
    """Get ground truth from /analysis endpoint."""
    resp = session.get(f"{BASE}/astar-island/analysis/{round_id}/{seed_index}")
    resp.raise_for_status()
    return resp.json()


def build_empirical_tensor(replays):
    """Build probability tensor from replay final frames."""
    counts = np.zeros((H, W, NUM_CLASSES), dtype=np.float64)
    for replay in replays:
        final_frame = replay["frames"][-1]
        grid = final_frame["grid"]
        for y in range(H):
            for x in range(W):
                cls = map_to_class(grid[y][x])
                counts[y, x, cls] += 1

    total = counts.sum(axis=-1, keepdims=True)
    prob = np.where(total > 0, counts / total, 1.0 / NUM_CLASSES)
    prob = np.maximum(prob, MIN_PROB)
    prob /= prob.sum(axis=-1, keepdims=True)
    return prob


def main():
    # Select 3 completed round/seed pairs for validation
    cache = load_cache()
    seeds = extract_seeds(cache)

    # Use diverse rounds: one collapse, two survival
    test_pairs = [
        ("71451d74-be9f-471f-aacd-a41f3b68a9cd", 0, "R1 survival"),
        ("f1dac9a9-5cf1-49a9-8f17-d6cb5d5ba5cb", 0, "R3 collapse"),
        ("fd3c92ff-3178-4dc9-8d9b-acf389b3982b", 0, "R5 intermediate"),
    ]

    # Also build solve_v2 baseline for comparison
    survival_train = [s for s in seeds if classify_round_regime([s])[0] == "survival"]
    collapse_train = [s for s in seeds if classify_round_regime([s])[0] == "collapse"]

    print("=" * 70)
    print("PHASE 0: VALIDATE /replay vs /analysis GROUND TRUTH")
    print("=" * 70)

    checkpoints = [10, 25, 50, 100]

    for round_id, seed_idx, label in test_pairs:
        print(f"\n{'─'*70}")
        print(f"{label}: {round_id[:8]} seed {seed_idx}")
        print(f"{'─'*70}")

        # Get ground truth
        analysis = get_analysis(round_id, seed_idx)
        gt = np.array(analysis["ground_truth"])
        gt_entropy = entropy(gt)
        n_dynamic = (gt_entropy > 0.01).sum()

        print(f"  Ground truth: {W}x{H}x{NUM_CLASSES}, {n_dynamic} dynamic cells")

        # Get solve_v2 baseline
        regime, _ = classify_round_regime([{
            "round_id": round_id,
            "initial_grid": analysis["initial_grid"],
            "ground_truth": gt,
        }])
        if regime == "collapse" and collapse_train:
            baseline_train = [s for s in collapse_train if s["round_id"] != round_id]
        else:
            baseline_train = [s for s in survival_train if s["round_id"] != round_id]
        if not baseline_train:
            baseline_train = [s for s in seeds if s["round_id"] != round_id]

        lookup = build_feature_lookup(baseline_train)
        baseline = build_terrain_baseline(baseline_train)
        baseline_pred = predict_feature_lookup(analysis["initial_grid"], lookup, baseline)
        baseline_score = weighted_kl_score(gt, baseline_pred)
        print(f"  solve_v2 baseline score: {baseline_score:.2f}")

        # Collect replays
        max_runs = max(checkpoints)
        replays = []
        sim_seeds_seen = set()
        start_time = time.time()

        # Save replays to disk as we collect them
        replay_dir = os.path.join("data", "replays", round_id[:8], f"seed_{seed_idx}")
        os.makedirs(replay_dir, exist_ok=True)

        print(f"\n  Collecting {max_runs} replays (saving to {replay_dir})...")
        for i in range(max_runs):
            replay = call_replay(round_id, seed_idx)
            replays.append(replay)
            sim_seeds_seen.add(replay["sim_seed"])

            # Save immediately so we don't lose data
            save_path = os.path.join(replay_dir, f"run_{i:03d}.json")
            with open(save_path, "w") as f:
                json.dump(replay, f)

            if (i + 1) in checkpoints:
                elapsed = time.time() - start_time
                empirical = build_empirical_tensor(replays[:i+1])
                score = weighted_kl_score(gt, empirical)

                # Per-class KL
                kl = kl_divergence(gt, empirical)
                per_class_kl = []
                for cls in range(NUM_CLASSES):
                    cls_mask = np.argmax(gt, axis=-1) == cls
                    if cls_mask.sum() > 0:
                        per_class_kl.append(kl[cls_mask].mean())
                    else:
                        per_class_kl.append(0)

                # Dynamic cell score
                dynamic_mask = gt_entropy > 0.1
                if dynamic_mask.sum() > 0:
                    dyn_kl = np.average(kl[dynamic_mask], weights=gt_entropy[dynamic_mask])
                    dyn_score = max(0, min(100, 100 * np.exp(-3 * dyn_kl)))
                else:
                    dyn_score = 100

                # Error concentration
                high_ent = gt_entropy > np.percentile(gt_entropy[gt_entropy > 0.01], 75)
                low_ent = (gt_entropy > 0.01) & (gt_entropy <= np.percentile(gt_entropy[gt_entropy > 0.01], 25))
                high_ent_kl = kl[high_ent].mean() if high_ent.sum() > 0 else 0
                low_ent_kl = kl[low_ent].mean() if low_ent.sum() > 0 else 0

                classes = ['Empty', 'Settl', 'Port', 'Ruin', 'Forest', 'Mount']
                print(f"\n  At {i+1} runs ({elapsed:.1f}s):")
                print(f"    Score:    {score:.2f}  (baseline={baseline_score:.2f}, "
                      f"{'BEATS' if score > baseline_score else 'BELOW'} baseline)")
                print(f"    Dynamic:  {dyn_score:.2f}")
                print(f"    Per-class KL: {' '.join(f'{classes[c]}={per_class_kl[c]:.4f}' for c in range(NUM_CLASSES))}")
                print(f"    High-entropy cells KL: {high_ent_kl:.4f}")
                print(f"    Low-entropy cells KL:  {low_ent_kl:.4f}")
                print(f"    Unique sim_seeds: {len(sim_seeds_seen)}")

            # Respectful delay
            time.sleep(0.5)

        # Final convergence summary
        print(f"\n  Convergence summary:")
        prev_score = 0
        monotonic = True
        for n in checkpoints:
            emp = build_empirical_tensor(replays[:n])
            sc = weighted_kl_score(gt, emp)
            if sc < prev_score and n > checkpoints[0]:
                monotonic = False
            prev_score = sc
            print(f"    {n:4d} runs: {sc:.2f}")
        print(f"    Monotonic convergence: {monotonic}")
        print(f"    Beats baseline: {prev_score > baseline_score}")


if __name__ == "__main__":
    main()

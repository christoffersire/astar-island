#!/usr/bin/env python3
"""Backtest: run local simulation on completed rounds and compare to ground truth."""

import json
import os
import sys
import numpy as np
import requests

from local_sim import monte_carlo, map_to_class, DEFAULT_PARAMS

TOKEN = os.environ.get("AINM_TOKEN", "")
BASE = "https://api.ainm.no"
NUM_CLASSES = 6
MIN_PROB = 0.01

session = requests.Session()
session.headers["Authorization"] = f"Bearer {TOKEN}"


def normalize_pred(pred):
    pred = np.maximum(pred, MIN_PROB)
    pred /= pred.sum(axis=-1, keepdims=True)
    pred = np.maximum(pred, MIN_PROB)
    pred /= pred.sum(axis=-1, keepdims=True)
    return pred


def fetch_rounds():
    resp = session.get(f"{BASE}/astar-island/rounds")
    resp.raise_for_status()
    return resp.json()


def fetch_round_detail(round_id):
    resp = session.get(f"{BASE}/astar-island/rounds/{round_id}")
    resp.raise_for_status()
    return resp.json()


def fetch_analysis(round_id, seed_index):
    resp = session.get(f"{BASE}/astar-island/analysis/{round_id}/{seed_index}")
    resp.raise_for_status()
    return resp.json()


def fetch_my_rounds():
    resp = session.get(f"{BASE}/astar-island/my-rounds")
    resp.raise_for_status()
    return resp.json()


def kl_divergence(p, q):
    """KL(p || q) per cell, where p = ground truth, q = prediction."""
    p_safe = np.maximum(p, 1e-10)
    q_safe = np.maximum(q, 1e-10)
    return np.sum(p_safe * np.log(p_safe / q_safe), axis=-1)


def entropy(p):
    """Shannon entropy per cell."""
    p_safe = np.maximum(p, 1e-10)
    return -np.sum(p_safe * np.log(p_safe), axis=-1)


def score_prediction(ground_truth, prediction):
    """Compute entropy-weighted KL score (0-100 scale)."""
    kl = kl_divergence(ground_truth, prediction)
    ent = entropy(ground_truth)

    # Weight by entropy (only dynamic cells matter)
    mask = ent > 0.01  # exclude near-static cells
    if mask.sum() == 0:
        return 100.0

    weighted_kl = np.average(kl[mask], weights=ent[mask])
    score = max(0, min(100, 100 * np.exp(-3 * weighted_kl)))
    return score


def backtest_round(round_id, round_name, mc_runs=250):
    print(f"\n{'='*60}")
    print(f"Backtesting: {round_name} ({round_id})")
    print(f"{'='*60}")

    detail = fetch_round_detail(round_id)
    initial_states = detail.get("initial_states", [])
    num_seeds = len(initial_states)
    print(f"  Seeds: {num_seeds}")

    seed_scores = []

    for seed_idx in range(num_seeds):
        print(f"\n  [Seed {seed_idx}]")

        # Get ground truth from analysis endpoint
        try:
            analysis = fetch_analysis(round_id, seed_idx)
        except requests.HTTPError as e:
            print(f"    Analysis not available: {e}")
            continue

        # Extract ground truth probabilities
        gt_probs = analysis.get("ground_truth")
        if gt_probs is None:
            print("    No ground_truth in analysis response")
            print(f"    Available keys: {list(analysis.keys())}")
            # Save raw response for inspection
            with open(f"analysis_{round_name}_seed{seed_idx}.json", "w") as f:
                json.dump(analysis, f, indent=2)
            print(f"    Saved raw response to analysis_{round_name}_seed{seed_idx}.json")
            continue

        ground_truth = np.array(gt_probs)
        H, W = ground_truth.shape[:2]
        print(f"    Ground truth shape: {ground_truth.shape}")

        # Run local Monte Carlo simulation
        initial_grid = initial_states[seed_idx]["grid"]
        print(f"    Running {mc_runs} MC simulations...")
        pred = monte_carlo(initial_grid, DEFAULT_PARAMS, n_runs=mc_runs)
        pred = normalize_pred(pred)

        # Score
        score = score_prediction(ground_truth, pred)
        seed_scores.append(score)
        print(f"    Local sim score: {score:.2f}/100")

        # Per-class accuracy breakdown
        gt_argmax = np.argmax(ground_truth, axis=-1)
        pred_argmax = np.argmax(pred, axis=-1)
        accuracy = (gt_argmax == pred_argmax).mean() * 100
        print(f"    Argmax accuracy: {accuracy:.1f}%")

        # Per-class breakdown
        class_names = ["Empty/Ocean", "Settlement", "Port", "Ruin", "Forest", "Mountain"]
        for cls in range(NUM_CLASSES):
            gt_mask = gt_argmax == cls
            if gt_mask.sum() == 0:
                continue
            cls_acc = (pred_argmax[gt_mask] == cls).mean() * 100
            print(f"      Class {cls} ({class_names[cls]}): {cls_acc:.1f}% correct ({gt_mask.sum()} cells)")

        # Show cells with biggest KL divergence (worst predictions)
        kl = kl_divergence(ground_truth, pred)
        ent = entropy(ground_truth)
        # Only look at dynamic cells
        dynamic = ent > 0.01
        if dynamic.sum() > 0:
            worst_indices = np.argsort(kl[dynamic])[::-1][:5]
            dynamic_coords = np.argwhere(dynamic)
            print(f"    Worst predicted dynamic cells (top 5):")
            for idx in worst_indices:
                y, x = dynamic_coords[idx]
                print(f"      ({x},{y}): KL={kl[y,x]:.3f} "
                      f"gt={ground_truth[y,x].round(2)} "
                      f"pred={pred[y,x].round(2)}")

    if seed_scores:
        avg = np.mean(seed_scores)
        print(f"\n  Round average score: {avg:.2f}/100")
        return avg
    return None


def main():
    if not TOKEN:
        print("ERROR: Set AINM_TOKEN environment variable")
        sys.exit(1)

    # List all rounds
    print("Fetching rounds...")
    rounds = fetch_rounds()
    print(f"Found {len(rounds)} rounds:")
    for r in rounds:
        print(f"  {r.get('name', 'unnamed')} | status: {r['status']} | id: {r['id']}")

    # Also fetch our scores for comparison
    print("\nFetching our submitted scores...")
    try:
        my_rounds = fetch_my_rounds()
        for mr in my_rounds:
            round_id = mr.get("round_id", mr.get("id", "?"))
            score = mr.get("score", mr.get("round_score", "?"))
            print(f"  Round {round_id}: score={score}")
    except Exception as e:
        print(f"  Could not fetch: {e}")

    # Backtest completed rounds
    mc_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 250
    print(f"\nUsing {mc_runs} MC runs per seed")

    completed = [r for r in rounds if r["status"] == "completed"]
    if not completed:
        print("\nNo completed rounds to backtest.")
        # Try all rounds anyway
        completed = rounds[:2]

    for r in completed:
        name = r.get("name", f"Round {r['id'][:8]}")
        backtest_round(r["id"], name, mc_runs=mc_runs)


if __name__ == "__main__":
    main()

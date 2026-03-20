#!/usr/bin/env python3
"""
Single experiment runner for the autoresearch loop.

Usage:
    python autoresearch/experiment.py

Reads:   autoresearch/experiment_config.json
Writes:  autoresearch/results.json  (appends one entry)

Exit codes:
    0  success
    1  configuration error
    2  data loading error
"""

import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone

# Ensure project root is on the path regardless of working directory
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np

from feature_predictor import (
    load_cache,
    extract_seeds,
    build_feature_lookup,
    predict_feature_lookup,
    build_terrain_baseline,
)
from viewport_masked_eval import ViewportMaskedEvaluator
from anti_overfit import regime_stratified_report

CONFIG_PATH = os.path.join(_HERE, "experiment_config.json")
RESULTS_PATH = os.path.join(_HERE, "results.json")
CACHE_PATH = os.path.join(_ROOT, "data", "ground_truth_cache.json")

# ── Parameter bounds (enforced on load) ──────────────────────────────────────

PARAM_BOUNDS = {
    "prior_strength":   (1.0,   100.0),
    "pool_weight":      (0.0,   1.0),
    "coverage_fraction":(0.3,   1.0),
    "n_sim_runs":       (50,    5000),
    "min_floor":        (0.001, 0.05),
}

DEFAULTS = {
    "prior_strength":   10.0,
    "pool_weight":      0.0,
    "coverage_fraction":0.7,
    "n_sim_runs":       200,
    "min_floor":        0.01,
    "sim_params":       {},
}


# ── Config loading ────────────────────────────────────────────────────────────

def load_config(path: str = CONFIG_PATH) -> dict:
    """Load and validate experiment config."""
    if not os.path.exists(path):
        print(f"[experiment] Config not found at {path}, using defaults.")
        return dict(DEFAULTS)

    with open(path) as f:
        raw = json.load(f)

    config = dict(DEFAULTS)
    config.update(raw)

    # Clamp numeric params to valid ranges
    for key, (lo, hi) in PARAM_BOUNDS.items():
        if key in config:
            val = config[key]
            if isinstance(val, (int, float)):
                clamped = max(lo, min(hi, val))
                if clamped != val:
                    print(f"[experiment] Clamped {key}={val} to {clamped}")
                config[key] = type(lo)(clamped)  # preserve int vs float

    return config


# ── Prior builder factory ─────────────────────────────────────────────────────

def make_prior_builder(config: dict):
    """
    Returns a factory function compatible with ViewportMaskedEvaluator.leave_one_round_out().

    build_prior_func(train_seeds) -> callable(initial_grid) -> (40,40,6) array
    """
    def build_prior_func(train_seeds):
        lookup = build_feature_lookup(train_seeds)
        terrain_baseline = build_terrain_baseline(train_seeds)

        def predict(initial_grid):
            return predict_feature_lookup(initial_grid, lookup, terrain_baseline)

        return predict

    return build_prior_func


# ── Results persistence ───────────────────────────────────────────────────────

def load_results(path: str = RESULTS_PATH) -> list:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return json.load(f)


def append_result(result: dict, path: str = RESULTS_PATH) -> None:
    results = load_results(path)
    results.append(result)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    t_start = time.time()

    # 1. Load config
    print("[experiment] Loading config...")
    try:
        config = load_config()
    except Exception as e:
        print(f"[experiment] Config error: {e}")
        sys.exit(1)

    print(f"[experiment] Config: {json.dumps(config, indent=2)}")

    # 2. Load data
    print(f"[experiment] Loading ground truth from {CACHE_PATH}...")
    try:
        cache = load_cache(CACHE_PATH)
        seeds = extract_seeds(cache)
    except Exception as e:
        print(f"[experiment] Data loading error: {e}")
        traceback.print_exc()
        sys.exit(2)

    n_rounds = len(set(s["round_id"] for s in seeds))
    print(f"[experiment] Loaded {len(seeds)} seeds from {n_rounds} rounds.")

    # 3. Build regime map for stratified reporting
    regime_map = {}
    for s in seeds:
        rid = s["round_id"]
        if rid not in regime_map:
            gt = s["ground_truth"]
            settl_prob = float(np.array(gt)[:, :, 1].mean() + np.array(gt)[:, :, 2].mean())
            regime_map[rid] = "collapse" if settl_prob < 0.02 else "survival"
    print(f"[experiment] Regime map: {regime_map}")

    # 4. Run viewport-masked leave-one-round-out
    print("[experiment] Running ViewportMaskedEvaluator.leave_one_round_out()...")

    evaluator = ViewportMaskedEvaluator(
        n_queries=50,
        viewport_size=15,
        n_stochastic=5,
        prior_strength=config["prior_strength"],
        pool_weight=config["pool_weight"],
    )

    build_prior_func = make_prior_builder(config)

    try:
        cv_result = evaluator.leave_one_round_out(seeds, build_prior_func=build_prior_func)
    except Exception as e:
        print(f"[experiment] Evaluation error: {e}")
        traceback.print_exc()
        sys.exit(1)

    # 5. Extract fold mean scores for stratified report
    fold_scores = {rid: fold["mean_score"] for rid, fold in cv_result["per_fold"].items()}
    regime_report = regime_stratified_report(fold_scores, regime_map)

    # 6. Assemble result record
    elapsed = time.time() - t_start

    # Find worst fold score
    worst_fold_rid = cv_result["worst_fold"]  # this is the round_id string
    worst_fold_score = fold_scores.get(worst_fold_rid, 0.0)

    result = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "mean_score": cv_result["mean_score"],
        "worst_fold": worst_fold_score,
        "worst_fold_round": worst_fold_rid,
        "fold_scores": fold_scores,
        "regime_report": regime_report,
        "elapsed_sec": round(elapsed, 1),
    }

    # 7. Print summary
    print("\n" + "=" * 60)
    print("EXPERIMENT RESULTS")
    print("=" * 60)
    print(f"  mean_score  : {cv_result['mean_score']:.2f}")
    print(f"  worst_fold  : {worst_fold_score:.2f} ({worst_fold_rid[:8]})")
    print(f"  per_fold    :")
    for rid, score in fold_scores.items():
        regime = regime_map.get(rid, "?")
        print(f"    {rid[:8]} ({regime:8s}): {score:.2f}")
    print(f"\n  Regime stratification:")
    if regime_report.get("survival_mean") is not None:
        print(f"    survival_mean : {regime_report['survival_mean']:.2f}")
    if regime_report.get("collapse_mean") is not None:
        print(f"    collapse_mean : {regime_report['collapse_mean']:.2f}")
    print(f"\n  Elapsed: {elapsed:.1f}s")
    print("=" * 60)

    # 8. Check against previous best
    previous = load_results()
    if previous:
        prev_worst = max(r.get("worst_fold", 0.0) for r in previous)
        prev_mean = max(r.get("mean_score", 0.0)
                        for r in previous
                        if r.get("worst_fold", 0.0) == prev_worst)
        delta_worst = worst_fold_score - prev_worst
        delta_mean = cv_result["mean_score"] - prev_mean
        flag = " *** NEW BEST ***" if delta_worst > 0.5 else ""
        print(f"\n  vs best so far: worst_fold {prev_worst:.2f} → {worst_fold_score:.2f}"
              f" ({delta_worst:+.2f}), mean {prev_mean:.2f} → {cv_result['mean_score']:.2f}"
              f" ({delta_mean:+.2f}){flag}")
    else:
        print("\n  (first experiment — no previous baseline)")

    # 9. Append to results log
    append_result(result)
    print(f"\n[experiment] Result appended to {RESULTS_PATH}")


if __name__ == "__main__":
    main()

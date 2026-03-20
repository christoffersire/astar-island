#!/usr/bin/env python3
"""
Track A: CatBoost + SHAP feature analysis + Isotonic calibration.

Replaces LightGBM with CatBoost for terrain prediction on the Astar Island
challenge. Includes SHAP-based feature pruning and isotonic calibration.

Usage: python track_a_shap_catboost.py
"""

import json
import time
import warnings
import numpy as np

from catboost import CatBoostRegressor, Pool
from sklearn.isotonic import IsotonicRegression

from ml_predictor import (
    extract_all_features, FEATURE_NAMES, NUM_CLASSES, H, W,
)
from feature_predictor import (
    load_cache, extract_seeds, normalize_pred,
    weighted_kl_score, entropy, kl_divergence,
)

warnings.filterwarnings("ignore", category=UserWarning)

MIN_PROB = 0.01
CLASS_NAMES = ["settlement", "port", "ruin", "forest", "mountain", "plains"]


# ── Data preparation ─────────────────────────────────────────────────────────

def prepare_data(seeds):
    """Extract features and targets from seeds."""
    all_X = []
    all_y = []
    for seed in seeds:
        grid = seed["initial_grid"]
        gt = seed["ground_truth"]
        X = extract_all_features(grid)
        y = gt.reshape(-1, NUM_CLASSES)
        all_X.append(X)
        all_y.append(y)
    return np.vstack(all_X), np.vstack(all_y)


# ── CatBoost training ────────────────────────────────────────────────────────

def get_catboost_params():
    """CatBoost hyperparameters tuned for small-dataset terrain prediction."""
    return {
        "iterations": 500,
        "depth": 6,
        "learning_rate": 0.05,
        "l2_leaf_reg": 10,
        "loss_function": "MAE",
        "random_seed": 42,
        "verbose": 0,
        "thread_count": -1,
    }


def train_catboost(X_train, y_train, feature_names=None, feature_indices=None):
    """Train one CatBoost regressor per class (6 classes).

    Args:
        X_train: Feature matrix (n_samples, n_features)
        y_train: Target matrix (n_samples, n_classes)
        feature_names: List of feature names to use
        feature_indices: Indices of features to use (for pruned model)

    Returns:
        List of trained CatBoostRegressor models
    """
    if feature_indices is not None:
        X_train = X_train[:, feature_indices]

    if feature_names is None:
        feature_names = FEATURE_NAMES

    params = get_catboost_params()

    # Note: Binary terrain features (is_plains, coastal, etc.) are already
    # 0/1 encoded as floats. CatBoost handles these well as numerical features.
    # Using cat_features with float numpy arrays raises errors, and these
    # binary features work equally well as numerical splits in gradient boosting.

    models = []
    for cls in range(NUM_CLASSES):
        model = CatBoostRegressor(**params)
        pool = Pool(
            data=X_train,
            label=y_train[:, cls],
            feature_names=list(feature_names),
        )
        model.fit(pool)
        models.append(model)
    return models


def predict_catboost(X, models, feature_indices=None):
    """Predict probabilities using CatBoost models.

    Args:
        X: Feature matrix (n_samples, n_features)
        models: List of CatBoostRegressor models
        feature_indices: Indices of features to use (for pruned model)

    Returns:
        Probability matrix (n_samples, n_classes)
    """
    if feature_indices is not None:
        X = X[:, feature_indices]

    preds = np.column_stack([m.predict(X) for m in models])
    preds = np.maximum(preds, MIN_PROB)
    preds /= preds.sum(axis=1, keepdims=True)
    return preds


def predict_grid(grid, models, feature_indices=None):
    """Predict probabilities for entire 40x40 grid."""
    X = extract_all_features(grid)
    probs = predict_catboost(X, models, feature_indices)
    return probs.reshape(H, W, NUM_CLASSES)


# ── SHAP analysis ────────────────────────────────────────────────────────────

def compute_shap_importance(models, X_sample, feature_names=None):
    """Compute SHAP feature importance for each class.

    Args:
        models: List of CatBoost models (one per class)
        X_sample: Sample of data for SHAP computation
        feature_names: Feature names

    Returns:
        Dictionary with per-class and overall importance
    """
    import shap

    if feature_names is None:
        feature_names = FEATURE_NAMES

    n_features = len(feature_names)
    all_shap_values = []
    per_class_importance = {}

    for cls in range(NUM_CLASSES):
        explainer = shap.TreeExplainer(models[cls])
        shap_values = explainer.shap_values(X_sample)
        all_shap_values.append(shap_values)

        # Mean absolute SHAP value per feature
        mean_abs = np.mean(np.abs(shap_values), axis=0)
        per_class_importance[cls] = mean_abs

    # Overall importance: average across classes
    overall_importance = np.mean(
        [per_class_importance[cls] for cls in range(NUM_CLASSES)], axis=0
    )

    return {
        "per_class": per_class_importance,
        "overall": overall_importance,
        "feature_names": feature_names,
    }


def print_shap_report(shap_result):
    """Print top 15 features by SHAP importance for each class."""
    feature_names = shap_result["feature_names"]

    print("\n  ---- SHAP Feature Importance (Top 15 per class) ----")
    for cls in range(NUM_CLASSES):
        imp = shap_result["per_class"][cls]
        pairs = sorted(zip(feature_names, imp), key=lambda x: -x[1])
        print(f"\n  Class {cls} ({CLASS_NAMES[cls]}):")
        for rank, (name, val) in enumerate(pairs[:15], 1):
            bar = "#" * int(val / max(imp) * 30)
            print(f"    {rank:2d}. {name:30s} {val:.6f}  {bar}")

    # Overall
    overall = shap_result["overall"]
    pairs = sorted(zip(feature_names, overall), key=lambda x: -x[1])
    print(f"\n  Overall (averaged across classes):")
    for rank, (name, val) in enumerate(pairs[:15], 1):
        bar = "#" * int(val / max(overall) * 30)
        print(f"    {rank:2d}. {name:30s} {val:.6f}  {bar}")


def select_important_features(shap_result, threshold_ratio=0.01):
    """Select features with SHAP importance above threshold.

    The threshold is relative to the max importance value.

    Args:
        shap_result: Output from compute_shap_importance
        threshold_ratio: Features below this fraction of max are pruned

    Returns:
        Tuple of (selected_indices, selected_names, pruned_names)
    """
    feature_names = shap_result["feature_names"]
    overall = shap_result["overall"]
    threshold = threshold_ratio * np.max(overall)

    selected_idx = []
    selected_names = []
    pruned_names = []

    for i, (name, imp) in enumerate(zip(feature_names, overall)):
        if imp >= threshold:
            selected_idx.append(i)
            selected_names.append(name)
        else:
            pruned_names.append((name, imp))

    return np.array(selected_idx), selected_names, pruned_names


# ── Isotonic calibration ─────────────────────────────────────────────────────

def train_isotonic_calibrators(pred_train, y_train):
    """Train per-class isotonic regression calibrators.

    Args:
        pred_train: Predicted probabilities on training data (n, n_classes)
        y_train: True probabilities (n, n_classes)

    Returns:
        List of IsotonicRegression models
    """
    calibrators = []
    for cls in range(NUM_CLASSES):
        ir = IsotonicRegression(
            y_min=MIN_PROB,
            y_max=1.0,
            out_of_bounds="clip",
            increasing=True,
        )
        ir.fit(pred_train[:, cls], y_train[:, cls])
        calibrators.append(ir)
    return calibrators


def apply_isotonic_calibration(pred, calibrators):
    """Apply isotonic calibration to predictions.

    Args:
        pred: Predicted probabilities (n, n_classes)
        calibrators: List of IsotonicRegression models

    Returns:
        Calibrated predictions (n, n_classes)
    """
    calibrated = np.zeros_like(pred)
    for cls in range(NUM_CLASSES):
        calibrated[:, cls] = calibrators[cls].predict(pred[:, cls])

    # Renormalize
    calibrated = np.maximum(calibrated, MIN_PROB)
    calibrated /= calibrated.sum(axis=1, keepdims=True)
    return calibrated


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate_predictions(test_seeds, predictions_list):
    """Evaluate predictions against ground truth.

    Args:
        test_seeds: List of test seed dictionaries
        predictions_list: List of (H, W, NUM_CLASSES) prediction arrays

    Returns:
        Dictionary with scores
    """
    scores = []
    dynamic_scores = []

    for seed, pred in zip(test_seeds, predictions_list):
        gt = seed["ground_truth"]
        score = weighted_kl_score(gt, pred)
        scores.append(score)

        # Dynamic cell score
        ent = entropy(gt)
        dynamic_mask = ent > 0.1
        if dynamic_mask.sum() > 0:
            kl = kl_divergence(gt, pred)
            wkl = np.average(kl[dynamic_mask], weights=ent[dynamic_mask])
            dscore = max(0, min(100, 100 * np.exp(-3 * wkl)))
            dynamic_scores.append(dscore)

    return {
        "mean_score": np.mean(scores),
        "per_seed": scores,
        "dynamic_score": np.mean(dynamic_scores) if dynamic_scores else None,
    }


def run_leave_one_round_out(all_seeds, mode="full", shap_threshold=0.01):
    """Run leave-one-round-out cross-validation.

    Args:
        all_seeds: All seed data
        mode: "full" | "pruned" | "calibrated" | "pruned_calibrated"
        shap_threshold: Threshold ratio for SHAP pruning

    Returns:
        Dictionary with per-round results and overall score
    """
    round_ids = sorted(set(s["round_id"] for s in all_seeds))
    all_results = {}
    total_time = 0

    for held_out_round in round_ids:
        train_seeds = [s for s in all_seeds if s["round_id"] != held_out_round]
        test_seeds = [s for s in all_seeds if s["round_id"] == held_out_round]

        short_id = held_out_round[:8]
        print(f"\n  Fold: held out {short_id} "
              f"(train={len(train_seeds)}, test={len(test_seeds)})")

        # Extract features
        t0 = time.time()
        X_train, y_train = prepare_data(train_seeds)
        feat_time = time.time() - t0
        print(f"    Features: {X_train.shape[0]} samples x "
              f"{X_train.shape[1]} features ({feat_time:.1f}s)")

        feature_indices = None
        feature_names = list(FEATURE_NAMES)

        # Step 1: Train full model
        t0 = time.time()
        models = train_catboost(X_train, y_train, feature_names=feature_names)
        train_time = time.time() - t0
        print(f"    CatBoost training: {train_time:.1f}s")
        total_time += train_time

        # Step 2: SHAP pruning if needed
        if mode in ("pruned", "pruned_calibrated"):
            t0 = time.time()
            # Use a sample for SHAP (limit to 2000 samples for speed)
            n_sample = min(2000, X_train.shape[0])
            rng = np.random.RandomState(42)
            sample_idx = rng.choice(X_train.shape[0], n_sample, replace=False)
            X_sample = X_train[sample_idx]

            shap_result = compute_shap_importance(
                models, X_sample, feature_names=feature_names
            )
            feature_indices, feature_names_pruned, pruned = select_important_features(
                shap_result, threshold_ratio=shap_threshold
            )
            shap_time = time.time() - t0
            print(f"    SHAP analysis: {shap_time:.1f}s, "
                  f"kept {len(feature_indices)}/{len(FEATURE_NAMES)} features")
            if pruned:
                print(f"    Pruned: {[p[0] for p in pruned]}")

            # Retrain with pruned features
            t0 = time.time()
            models = train_catboost(
                X_train, y_train,
                feature_names=feature_names_pruned,
                feature_indices=feature_indices,
            )
            retrain_time = time.time() - t0
            print(f"    CatBoost retrained (pruned): {retrain_time:.1f}s")
            total_time += retrain_time
            feature_names = feature_names_pruned

        # Step 3: Isotonic calibration if needed
        calibrators = None
        if mode in ("calibrated", "pruned_calibrated"):
            # Get training predictions for calibration fitting
            train_pred = predict_catboost(X_train, models, feature_indices)
            t0 = time.time()
            calibrators = train_isotonic_calibrators(train_pred, y_train)
            cal_time = time.time() - t0
            print(f"    Isotonic calibration: {cal_time:.1f}s")

        # Step 4: Predict on test set
        predictions = []
        for seed in test_seeds:
            X_test = extract_all_features(seed["initial_grid"])
            pred_flat = predict_catboost(X_test, models, feature_indices)

            if calibrators is not None:
                pred_flat = apply_isotonic_calibration(pred_flat, calibrators)

            pred = pred_flat.reshape(H, W, NUM_CLASSES)
            pred = normalize_pred(pred)
            predictions.append(pred)

        # Evaluate
        results = evaluate_predictions(test_seeds, predictions)
        all_results[held_out_round] = results

        ds = results["dynamic_score"]
        ds_str = f"{ds:.2f}" if ds is not None else "N/A"
        print(f"    Score: {results['mean_score']:.2f}  Dynamic: {ds_str}")
        print(f"    Per-seed: {[f'{s:.2f}' for s in results['per_seed']]}")

    overall = np.mean([r["mean_score"] for r in all_results.values()])
    overall_dynamic = np.mean([
        r["dynamic_score"] for r in all_results.values()
        if r["dynamic_score"] is not None
    ])

    return {
        "per_round": all_results,
        "overall": overall,
        "overall_dynamic": overall_dynamic,
        "total_train_time": total_time,
    }


def run_shap_analysis_full(all_seeds):
    """Run SHAP analysis on a model trained on all data (for reporting only)."""
    print("\n  Training model on all data for SHAP analysis...")
    t0 = time.time()
    X_all, y_all = prepare_data(all_seeds)
    models = train_catboost(X_all, y_all)
    print(f"    Training: {time.time() - t0:.1f}s")

    # SHAP on a sample
    n_sample = min(3000, X_all.shape[0])
    rng = np.random.RandomState(42)
    sample_idx = rng.choice(X_all.shape[0], n_sample, replace=False)
    X_sample = X_all[sample_idx]

    t0 = time.time()
    shap_result = compute_shap_importance(models, X_sample)
    print(f"    SHAP computation: {time.time() - t0:.1f}s")

    print_shap_report(shap_result)

    # Feature selection report
    selected_idx, selected_names, pruned = select_important_features(
        shap_result, threshold_ratio=0.01
    )
    print(f"\n  Feature selection (threshold=1% of max):")
    print(f"    Kept: {len(selected_idx)}/{len(FEATURE_NAMES)} features")
    if pruned:
        print(f"    Pruned features:")
        for name, imp in pruned:
            print(f"      {name:30s}  SHAP={imp:.6f}")
    else:
        print(f"    No features pruned (all above threshold)")

    return shap_result, models


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    total_start = time.time()

    print("=" * 70)
    print("Track A: CatBoost + SHAP + Isotonic Calibration")
    print("=" * 70)

    # Load data
    cache = load_cache()
    all_seeds = extract_seeds(cache)
    round_ids = sorted(set(s["round_id"] for s in all_seeds))
    print(f"\nLoaded {len(all_seeds)} seeds from {len(round_ids)} rounds")

    # ── 1. SHAP Analysis (on full data) ──────────────────────────────────────
    print("\n" + "=" * 70)
    print("PHASE 1: SHAP FEATURE ANALYSIS")
    print("=" * 70)
    shap_result, _ = run_shap_analysis_full(all_seeds)

    # ── 2. Full CatBoost (leave-one-round-out) ──────────────────────────────
    print("\n" + "=" * 70)
    print("PHASE 2: FULL CatBoost (all features)")
    print("=" * 70)
    results_full = run_leave_one_round_out(all_seeds, mode="full")
    print(f"\n  >>> FULL CatBoost overall: {results_full['overall']:.2f}/100  "
          f"Dynamic: {results_full['overall_dynamic']:.2f}")

    # ── 3. Pruned CatBoost (SHAP-selected features) ─────────────────────────
    print("\n" + "=" * 70)
    print("PHASE 3: PRUNED CatBoost (SHAP-selected features)")
    print("=" * 70)
    results_pruned = run_leave_one_round_out(
        all_seeds, mode="pruned", shap_threshold=0.01
    )
    print(f"\n  >>> PRUNED CatBoost overall: {results_pruned['overall']:.2f}/100  "
          f"Dynamic: {results_pruned['overall_dynamic']:.2f}")

    # ── 4. Calibrated CatBoost (isotonic) ────────────────────────────────────
    print("\n" + "=" * 70)
    print("PHASE 4: CALIBRATED CatBoost (isotonic calibration)")
    print("=" * 70)
    results_calibrated = run_leave_one_round_out(all_seeds, mode="calibrated")
    print(f"\n  >>> CALIBRATED CatBoost overall: {results_calibrated['overall']:.2f}/100  "
          f"Dynamic: {results_calibrated['overall_dynamic']:.2f}")

    # ── 5. Pruned + Calibrated ───────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("PHASE 5: PRUNED + CALIBRATED CatBoost")
    print("=" * 70)
    results_both = run_leave_one_round_out(
        all_seeds, mode="pruned_calibrated", shap_threshold=0.01
    )
    print(f"\n  >>> PRUNED+CALIBRATED overall: {results_both['overall']:.2f}/100  "
          f"Dynamic: {results_both['overall_dynamic']:.2f}")

    # ── Summary ──────────────────────────────────────────────────────────────
    total_elapsed = time.time() - total_start
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"\n  {'Model':<35s} {'Score':>8s}  {'Dynamic':>8s}  {'Time':>8s}")
    print(f"  {'-'*35} {'-'*8}  {'-'*8}  {'-'*8}")
    print(f"  {'Feature lookup baseline':<35s} {'67.70':>8s}  {'---':>8s}  {'---':>8s}")
    print(f"  {'CatBoost (full features)':<35s} "
          f"{results_full['overall']:>8.2f}  "
          f"{results_full['overall_dynamic']:>8.2f}  "
          f"{results_full['total_train_time']:>7.1f}s")
    print(f"  {'CatBoost (SHAP-pruned)':<35s} "
          f"{results_pruned['overall']:>8.2f}  "
          f"{results_pruned['overall_dynamic']:>8.2f}  "
          f"{results_pruned['total_train_time']:>7.1f}s")
    print(f"  {'CatBoost (isotonic calibrated)':<35s} "
          f"{results_calibrated['overall']:>8.2f}  "
          f"{results_calibrated['overall_dynamic']:>8.2f}  "
          f"{results_calibrated['total_train_time']:>7.1f}s")
    print(f"  {'CatBoost (pruned + calibrated)':<35s} "
          f"{results_both['overall']:>8.2f}  "
          f"{results_both['overall_dynamic']:>8.2f}  "
          f"{results_both['total_train_time']:>7.1f}s")

    # Determine best
    results_map = {
        "CatBoost (full)": results_full['overall'],
        "CatBoost (pruned)": results_pruned['overall'],
        "CatBoost (calibrated)": results_calibrated['overall'],
        "CatBoost (pruned+cal)": results_both['overall'],
    }
    best_name = max(results_map, key=results_map.get)
    best_score = results_map[best_name]
    delta = best_score - 67.70

    print(f"\n  Best model: {best_name} = {best_score:.2f}/100")
    print(f"  vs baseline (67.70): {'+'if delta>=0 else ''}{delta:.2f}")
    print(f"\n  Total wall time: {total_elapsed:.1f}s")
    print("=" * 70)

    # Per-round detail for best
    print(f"\n  Per-round detail for best ({best_name}):")
    best_results = {
        "CatBoost (full)": results_full,
        "CatBoost (pruned)": results_pruned,
        "CatBoost (calibrated)": results_calibrated,
        "CatBoost (pruned+cal)": results_both,
    }[best_name]
    for round_id, res in best_results["per_round"].items():
        ds = res["dynamic_score"]
        ds_str = f"{ds:.2f}" if ds is not None else "N/A"
        print(f"    Round {round_id[:8]}: score={res['mean_score']:.2f}  "
              f"dynamic={ds_str}  "
              f"seeds={[f'{s:.1f}' for s in res['per_seed']]}")


if __name__ == "__main__":
    main()

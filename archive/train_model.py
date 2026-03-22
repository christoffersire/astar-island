#!/usr/bin/env python3
"""
Train LightGBM model for terrain prediction.
Track A3: Round-held-out evaluation with per-category metrics.
"""

import json
import sys
import time
import numpy as np
import pickle

from ml_predictor import (
    extract_all_features, FEATURE_NAMES, NUM_CLASSES, H, W,
    predict_from_model,
)
from feature_predictor import (
    load_cache, extract_seeds, normalize_pred,
    weighted_kl_score, entropy, kl_divergence,
)

MIN_PROB = 0.01


class MultiClassModel:
    """Wrapper around LightGBM per-class regressors or sklearn fallback."""

    def __init__(self, models, use_lgb=True):
        self.models = models  # list of per-class models
        self.use_lgb = use_lgb

    def predict(self, X):
        preds = np.column_stack([m.predict(X) for m in self.models])
        preds = np.maximum(preds, MIN_PROB)
        preds /= preds.sum(axis=1, keepdims=True)
        return preds

    def save(self, path):
        if self.use_lgb:
            for i, m in enumerate(self.models):
                m.save_model(f"{path}.class{i}.lgb")
            with open(path, "w") as f:
                json.dump({"use_lgb": True, "n_classes": len(self.models)}, f)
        else:
            with open(path, "wb") as f:
                pickle.dump({"models": self.models, "use_lgb": False}, f)

    @classmethod
    def load(cls, path):
        if path.endswith(".pkl"):
            with open(path, "rb") as f:
                data = pickle.load(f)
            return cls(data["models"], data["use_lgb"])
        else:
            with open(path) as f:
                meta = json.load(f)
            import lightgbm as lgb
            models = []
            for i in range(meta["n_classes"]):
                m = lgb.Booster(model_file=f"{path}.class{i}.lgb")
                models.append(m)
            return cls(models, use_lgb=True)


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

    X = np.vstack(all_X)
    y = np.vstack(all_y)
    return X, y


def train_lgb(X_train, y_train):
    """Train LightGBM multi-output model (one per class)."""
    try:
        import lightgbm as lgb

        # Train one regressor per class
        models = []
        for cls in range(NUM_CLASSES):
            print(f"    Training class {cls}...", end=" ", flush=True)
            ds = lgb.Dataset(X_train, label=y_train[:, cls])
            params = {
                "objective": "regression",
                "metric": "mse",
                "num_leaves": 63,
                "learning_rate": 0.05,
                "feature_fraction": 0.8,
                "bagging_fraction": 0.8,
                "bagging_freq": 5,
                "verbose": -1,
                "n_jobs": -1,
            }
            model = lgb.train(params, ds, num_boost_round=300)
            models.append(model)
            print("done", flush=True)

        # Save individual model files and return list
        return MultiClassModel(models, use_lgb=True)

    except ImportError:
        print("    LightGBM not available, falling back to sklearn...")
        return train_sklearn(X_train, y_train)


def train_sklearn(X_train, y_train):
    """Fallback: sklearn GradientBoosting."""
    from sklearn.ensemble import GradientBoostingRegressor

    models = []
    for cls in range(NUM_CLASSES):
        print(f"    Training class {cls} (sklearn)...", end=" ", flush=True)
        model = GradientBoostingRegressor(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
        )
        model.fit(X_train, y_train[:, cls])
        models.append(model)
        print("done", flush=True)

    class SKMulti:
        def __init__(self, models):
            self.models = models
        def predict(self, X):
            preds = np.column_stack([m.predict(X) for m in self.models])
            preds = np.maximum(preds, MIN_PROB)
            preds /= preds.sum(axis=1, keepdims=True)
            return preds

    return MultiClassModel(SKMulti(models), use_lgb=False)


def evaluate_model(model, test_seeds):
    """Evaluate model on test seeds with detailed metrics."""
    scores = []
    dynamic_scores = []

    for seed in test_seeds:
        grid = seed["initial_grid"]
        gt = seed["ground_truth"]

        pred = predict_from_model(grid, model)

        # Overall score
        score = weighted_kl_score(gt, pred)
        scores.append(score)

        # Dynamic cell score
        grid_arr = np.array(grid)
        ent = entropy(gt)
        dynamic_mask = ent > 0.1  # cells with real uncertainty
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


def calibration_check(model, test_seeds, n_bins=10):
    """Check calibration: predicted probability vs actual frequency."""
    all_pred = []
    all_gt = []

    for seed in test_seeds:
        pred = predict_from_model(seed["initial_grid"], model)
        all_pred.append(pred.reshape(-1, NUM_CLASSES))
        all_gt.append(seed["ground_truth"].reshape(-1, NUM_CLASSES))

    pred_flat = np.vstack(all_pred)
    gt_flat = np.vstack(all_gt)

    print("\n  Calibration (predicted prob bin → actual frequency):")
    bins = np.linspace(0, 1, n_bins + 1)
    for cls in range(NUM_CLASSES):
        cls_pred = pred_flat[:, cls]
        cls_gt = gt_flat[:, cls]
        cal_errors = []
        for i in range(n_bins):
            mask = (cls_pred >= bins[i]) & (cls_pred < bins[i+1])
            if mask.sum() > 10:
                actual = cls_gt[mask].mean()
                predicted = cls_pred[mask].mean()
                cal_errors.append(abs(actual - predicted))
        if cal_errors:
            mean_cal_error = np.mean(cal_errors)
            print(f"    Class {cls}: mean calibration error = {mean_cal_error:.4f}")


def main():
    cache = load_cache()
    all_seeds = extract_seeds(cache)
    round_ids = list(set(s["round_id"] for s in all_seeds))
    print(f"Loaded {len(all_seeds)} seeds from {len(round_ids)} rounds")

    # ── Round-held-out evaluation ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("ROUND-HELD-OUT EVALUATION")
    print("=" * 60)

    all_results = {}

    for held_out_round in round_ids:
        train_seeds = [s for s in all_seeds if s["round_id"] != held_out_round]
        test_seeds = [s for s in all_seeds if s["round_id"] == held_out_round]

        print(f"\n  Held out: {held_out_round[:8]} "
              f"(train={len(train_seeds)}, test={len(test_seeds)})")

        print("  Extracting features...")
        start = time.time()
        X_train, y_train = prepare_data(train_seeds)
        print(f"    {X_train.shape[0]} samples, {X_train.shape[1]} features ({time.time()-start:.1f}s)")

        print("  Training model...")
        start = time.time()
        model = train_lgb(X_train, y_train)
        print(f"    Training took {time.time()-start:.1f}s")

        print("  Evaluating...")
        results = evaluate_model(model, test_seeds)
        all_results[held_out_round] = results

        ds = results["dynamic_score"]
        ds_str = f"{ds:.2f}" if ds is not None else "N/A"
        print(f"  Score: {results['mean_score']:.2f}  Dynamic: {ds_str}")
        print(f"  Per-seed: {[f'{s:.2f}' for s in results['per_seed']]}")

        calibration_check(model, test_seeds)

    overall = np.mean([r["mean_score"] for r in all_results.values()])
    overall_dynamic = np.mean([r["dynamic_score"] for r in all_results.values()
                               if r["dynamic_score"] is not None])
    print(f"\n{'='*60}")
    print(f"OVERALL: {overall:.2f}/100  Dynamic: {overall_dynamic:.2f}/100")
    print(f"{'='*60}")

    # ── Train final model on all data ─────────────────────────────────────────
    print("\n  Training final model on all data...")
    X_all, y_all = prepare_data(all_seeds)
    final_model = train_lgb(X_all, y_all)
    final_model.save("model.pkl")
    print("  Saved to model.pkl")

    # ── Feature importance ────────────────────────────────────────────────────
    try:
        print("\n  Top features by importance (class 1 = settlement):")
        inner = final_model.models
        if hasattr(inner, 'models'):
            imp = inner.models[1].feature_importance(importance_type='gain')
            pairs = sorted(zip(FEATURE_NAMES, imp), key=lambda x: -x[1])
            for name, score in pairs[:15]:
                print(f"    {name:30s} {score:.0f}")
    except Exception:
        pass


if __name__ == "__main__":
    main()

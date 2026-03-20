#!/usr/bin/env python3
"""
Track C: Spatial smoothing and correlation for Astar Island predictions.

Three spatial enhancement strategies on top of the feature-lookup baseline:
  C1: Neighbor-Weighted Spatial Smoothing (Gaussian kernel, terrain-aware)
  C2: Spatial Observation Propagation (enhanced Bayesian observe)
  C3: Gaussian Process Spatial Model (GP on prediction residuals)

Evaluation: Leave-one-round-out cross-validation with parameter sweeps.
"""

import sys
import time
import warnings
from collections import defaultdict

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel

from feature_predictor import (
    load_cache,
    extract_seeds,
    build_feature_lookup,
    build_terrain_baseline,
    predict_feature_lookup,
    normalize_pred,
    weighted_kl_score,
    entropy,
    kl_divergence,
    NUM_CLASSES,
    W, H,
    OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN,
    MIN_PROB,
)

# Suppress sklearn convergence warnings during GP fitting
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# Static terrain types that never change
STATIC_TERRAINS = frozenset({OCEAN, MOUNTAIN})


# ==============================================================================
# Utility: identify dynamic cells
# ==============================================================================

def get_dynamic_mask(grid, influence_radius=5):
    """Boolean mask of dynamic cells: non-static cells within influence_radius
    (Chebyshev distance) of a settlement/port."""
    grid = np.asarray(grid)
    h, w = grid.shape
    settlement_mask = (grid == SETTLEMENT) | (grid == PORT)
    settlement_positions = np.argwhere(settlement_mask)

    cheb_dist = np.full((h, w), h + w, dtype=np.int32)
    for pos in settlement_positions:
        sy, sx = pos
        rows = np.arange(h)[:, None]
        cols = np.arange(w)[None, :]
        d = np.maximum(np.abs(rows - sy), np.abs(cols - sx))
        cheb_dist = np.minimum(cheb_dist, d)

    within_radius = cheb_dist <= influence_radius
    not_static = (grid != OCEAN) & (grid != MOUNTAIN)
    return within_radius & not_static


def _get_static_mask(grid):
    """Boolean mask of static cells (ocean or mountain)."""
    grid = np.asarray(grid)
    return (grid == OCEAN) | (grid == MOUNTAIN)


# ==============================================================================
# C1: Neighbor-Weighted Spatial Smoothing (vectorized)
# ==============================================================================

def spatial_smooth(pred, grid, sigma=1.0, terrain_weight=2.0):
    """Apply terrain-aware Gaussian spatial smoothing to predictions.

    For each dynamic cell, blend its prediction with neighbors' predictions
    using Gaussian-like weights. Same-terrain neighbors get higher weight.
    Static cells (ocean, mountain) are NEVER smoothed and never contribute
    to smoothing of dynamic cells.

    Uses scipy.ndimage.gaussian_filter for speed, with per-terrain-type
    weighted smoothing to approximate terrain-aware kernels.

    Args:
        pred: (H, W, NUM_CLASSES) prediction array.
        grid: (H, W) initial terrain grid.
        sigma: smoothing strength (Gaussian std dev). Higher = more smoothing.
        terrain_weight: multiplier for neighbors with same initial terrain type.

    Returns:
        (H, W, NUM_CLASSES) smoothed predictions.
    """
    grid = np.asarray(grid)
    pred = np.array(pred, dtype=np.float64)
    h, w, c = pred.shape

    if sigma <= 0:
        return normalize_pred(pred.copy())

    static_mask = _get_static_mask(grid)
    smoothed = pred.copy()

    # Get unique non-static terrain types
    unique_terrains = set(np.unique(grid).tolist()) - STATIC_TERRAINS

    # Zero out static cells in the prediction to avoid them influencing smoothing
    pred_no_static = pred.copy()
    pred_no_static[static_mask] = 0.0

    # Weight mask: 1.0 for non-static, 0.0 for static
    base_weight = (~static_mask).astype(np.float64)

    for terrain_type in unique_terrains:
        terrain_mask = (grid == terrain_type)
        if not terrain_mask.any():
            continue

        # Build weight map: terrain_weight for same-terrain, 1.0 for other
        # non-static, 0.0 for static
        weight_map = base_weight.copy()
        weight_map[terrain_mask] = terrain_weight

        # For each class channel: weighted Gaussian smoothing
        for cl in range(c):
            numerator = gaussian_filter(pred_no_static[:, :, cl] * weight_map,
                                        sigma=sigma, mode='nearest')
            denominator = gaussian_filter(weight_map, sigma=sigma, mode='nearest')
            denominator = np.maximum(denominator, 1e-10)
            ratio = numerator / denominator
            # Only assign to cells of this terrain type
            smoothed[terrain_mask, cl] = ratio[terrain_mask]

    # Restore static cells
    smoothed[static_mask] = pred[static_mask]

    return normalize_pred(smoothed)


# ==============================================================================
# C2: Spatial Observation Propagation
# ==============================================================================

class SpatialBayesianPredictor:
    """Enhanced Bayesian predictor with spatial observation propagation.

    When a cell is observed, nearby same-terrain cells are also partially updated.
    Discount factor by distance: discount_base^dist.
    Only propagates to cells with same initial terrain type.
    """

    TERRAIN_TO_CLASS = {0: 0, 10: 0, 11: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}

    def __init__(self, initial_grid, base_pred, propagation_radius=2,
                 discount_base=0.5, prior_strength=5.0):
        self.grid = np.asarray(initial_grid)
        self.base_pred = np.array(base_pred, dtype=np.float64)
        self.propagation_radius = propagation_radius
        self.discount_base = discount_base
        self.h, self.w = self.grid.shape

        # Per-cell Dirichlet alphas from base predictions
        self.alphas = np.zeros((self.h, self.w, NUM_CLASSES), dtype=np.float64)
        for y in range(self.h):
            for x in range(self.w):
                terrain = self.grid[y, x]
                if terrain == OCEAN:
                    self.alphas[y, x] = np.array([50.0, 0.01, 0.01, 0.01, 0.01, 0.01])
                elif terrain == MOUNTAIN:
                    self.alphas[y, x] = np.array([0.01, 0.01, 0.01, 0.01, 0.01, 50.0])
                else:
                    self.alphas[y, x] = self.base_pred[y, x] * prior_strength + 0.01

    def observe(self, vp_x, vp_y, vp_w, vp_h, grid_observation):
        """Observe a viewport and propagate to same-terrain neighbors."""
        for oy in range(vp_h):
            for ox in range(vp_w):
                gy = vp_y + oy
                gx = vp_x + ox
                if 0 <= gy < self.h and 0 <= gx < self.w:
                    raw_terrain = grid_observation[oy][ox]
                    cls = self.TERRAIN_TO_CLASS.get(raw_terrain, 0)
                    self.alphas[gy, gx, cls] += 1.0
                    self._propagate(gx, gy, cls)

    def _propagate(self, x, y, cls):
        """Propagate observation to nearby same-terrain cells."""
        source_terrain = self.grid[y, x]
        if source_terrain in STATIC_TERRAINS:
            return
        radius = self.propagation_radius
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = y + dy, x + dx
                if 0 <= ny < self.h and 0 <= nx < self.w:
                    if self.grid[ny, nx] == source_terrain:
                        dist = max(abs(dy), abs(dx))
                        discount = self.discount_base ** dist
                        self.alphas[ny, nx, cls] += discount

    def predict_all(self, floor=0.01):
        """Return predictions from Dirichlet posteriors."""
        alpha_sum = self.alphas.sum(axis=-1, keepdims=True)
        alpha_sum = np.maximum(alpha_sum, 1e-10)
        pred = self.alphas / alpha_sum
        return normalize_pred(pred)


# ==============================================================================
# C3: Gaussian Process Spatial Model
# ==============================================================================

def fit_gp_residual_model(train_seeds, lookup, terrain_baseline,
                          length_scale=5.0, alpha_noise=0.1,
                          max_train_points=400):
    """Fit a GP per class on residuals (predicted - actual) from feature lookup.

    Only fits on dynamic cells to keep tractable.

    Returns:
        dict with 'gp_models', 'has_model' lists.
    """
    all_X = []
    all_residuals = []

    for seed in train_seeds:
        grid = seed["initial_grid"]
        gt = seed["ground_truth"]
        pred = predict_feature_lookup(grid, lookup, terrain_baseline)
        grid_arr = np.asarray(grid)
        dynamic_mask = get_dynamic_mask(grid_arr)

        ys, xs = np.where(dynamic_mask)
        for y, x in zip(ys, xs):
            all_X.append([x, y])
            all_residuals.append(gt[y, x] - pred[y, x])

    if not all_X:
        return {'gp_models': [None] * NUM_CLASSES, 'has_model': [False] * NUM_CLASSES}

    all_X = np.array(all_X, dtype=np.float64)
    all_residuals = np.array(all_residuals, dtype=np.float64)

    # Subsample if too many points (GP is O(n^3))
    if len(all_X) > max_train_points:
        rng = np.random.RandomState(42)
        indices = rng.choice(len(all_X), max_train_points, replace=False)
        all_X = all_X[indices]
        all_residuals = all_residuals[indices]

    gp_models = []
    has_model = []

    for cl in range(NUM_CLASSES):
        y_data = all_residuals[:, cl]
        if np.std(y_data) < 1e-6:
            gp_models.append(None)
            has_model.append(False)
            continue

        kernel = (
            ConstantKernel(1.0, constant_value_bounds=(1e-4, 10.0))
            * Matern(length_scale=length_scale, length_scale_bounds=(1.0, 30.0), nu=1.5)
            + WhiteKernel(noise_level=alpha_noise, noise_level_bounds=(1e-5, 1.0))
        )

        gp = GaussianProcessRegressor(
            kernel=kernel,
            n_restarts_optimizer=1,
            alpha=1e-6,
            normalize_y=True,
        )

        try:
            gp.fit(all_X, y_data)
            gp_models.append(gp)
            has_model.append(True)
        except Exception:
            gp_models.append(None)
            has_model.append(False)

    return {'gp_models': gp_models, 'has_model': has_model}


def predict_with_gp_correction(grid, lookup, terrain_baseline, gp_result,
                                correction_strength=1.0):
    """Predict using feature lookup + GP residual correction."""
    base_pred = predict_feature_lookup(grid, lookup, terrain_baseline)
    grid_arr = np.asarray(grid)
    dynamic_mask = get_dynamic_mask(grid_arr)

    if not any(gp_result['has_model']):
        return base_pred

    ys, xs = np.where(dynamic_mask)
    if len(ys) == 0:
        return base_pred

    X_pred = np.column_stack([xs, ys]).astype(np.float64)

    corrections = np.zeros((len(ys), NUM_CLASSES), dtype=np.float64)
    for cl in range(NUM_CLASSES):
        if gp_result['has_model'][cl]:
            try:
                corrections[:, cl] = gp_result['gp_models'][cl].predict(X_pred)
            except Exception:
                pass

    result = base_pred.copy()
    for i, (y, x) in enumerate(zip(ys, xs)):
        corrected = base_pred[y, x] + correction_strength * corrections[i]
        corrected = np.maximum(corrected, 0.0)
        result[y, x] = corrected

    return normalize_pred(result)


# ==============================================================================
# Combined spatial enhancement
# ==============================================================================

def predict_spatial_combined(grid, lookup, terrain_baseline,
                              sigma=0.5, terrain_weight=2.0,
                              gp_result=None, gp_strength=0.5):
    """Combine feature lookup + GP correction + spatial smoothing."""
    if gp_result is not None and any(gp_result['has_model']):
        pred = predict_with_gp_correction(
            grid, lookup, terrain_baseline, gp_result,
            correction_strength=gp_strength
        )
    else:
        pred = predict_feature_lookup(grid, lookup, terrain_baseline)

    if sigma > 0:
        pred = spatial_smooth(pred, grid, sigma=sigma, terrain_weight=terrain_weight)

    return pred


# ==============================================================================
# Evaluation harness
# ==============================================================================

def evaluate_method(seeds, predictor_factory):
    """Leave-one-round-out evaluation. Returns per-round scores and overall."""
    round_ids = sorted(set(s["round_id"] for s in seeds))
    per_round = {}

    for held_out_round in round_ids:
        train_seeds = [s for s in seeds if s["round_id"] != held_out_round]
        test_seeds = [s for s in seeds if s["round_id"] == held_out_round]

        model = predictor_factory(train_seeds)

        scores = []
        dynamic_scores = []
        for seed in test_seeds:
            pred = model(seed["initial_grid"])
            gt = seed["ground_truth"]
            score = weighted_kl_score(gt, pred)
            scores.append(score)

            grid_arr = np.asarray(seed["initial_grid"])
            dynamic_mask = get_dynamic_mask(grid_arr)
            ent = entropy(gt)
            dynamic_cells = dynamic_mask & (ent > 0.01)
            if dynamic_cells.sum() > 0:
                kl = kl_divergence(gt, pred)
                wkl = np.average(kl[dynamic_cells], weights=ent[dynamic_cells])
                dscore = max(0, min(100, 100 * np.exp(-3 * wkl)))
                dynamic_scores.append(dscore)

        per_round[held_out_round] = {
            "mean_score": np.mean(scores),
            "per_seed": scores,
            "dynamic_cell_score": np.mean(dynamic_scores) if dynamic_scores else None,
        }

    overall = np.mean([r["mean_score"] for r in per_round.values()])
    dyn_vals = [r["dynamic_cell_score"] for r in per_round.values()
                if r["dynamic_cell_score"] is not None]
    dynamic_overall = np.mean(dyn_vals) if dyn_vals else None

    return {"per_round": per_round, "overall": overall, "dynamic_overall": dynamic_overall}


def print_results(results, label):
    """Pretty-print evaluation results."""
    print(f"\n{'=' * 70}")
    print(f"  {label}")
    print(f"{'=' * 70}")
    for round_id, res in sorted(results["per_round"].items()):
        ds = res['dynamic_cell_score']
        ds_str = f"{ds:.2f}" if ds is not None else "N/A"
        print(f"  Round {round_id[:8]}: mean={res['mean_score']:.2f}  dynamic={ds_str}")
        print(f"    Per-seed: {[f'{s:.2f}' for s in res['per_seed']]}")
    ds_ov = results['dynamic_overall']
    ds_ov_str = f"{ds_ov:.2f}" if ds_ov is not None else "N/A"
    print(f"  OVERALL:  {results['overall']:.2f}/100   dynamic={ds_ov_str}")
    print(f"{'=' * 70}")


def fmt_dynamic(d):
    """Format dynamic score for printing."""
    return f"{d:.2f}" if d is not None else "N/A"


# ==============================================================================
# Main: parameter sweeps and comparisons
# ==============================================================================

def main():
    print("Track C: Spatial Smoothing & Correlation for Astar Island")
    print("=" * 70)

    t0 = time.time()

    cache = load_cache()
    all_seeds = extract_seeds(cache)
    print(f"Loaded {len(all_seeds)} seeds from {len(cache['rounds'])} rounds")

    # Count dynamic cells for reference
    sample_grid = np.asarray(all_seeds[0]["initial_grid"])
    dyn_mask = get_dynamic_mask(sample_grid)
    print(f"Dynamic cells in sample grid: {dyn_mask.sum()} / {H*W}")

    # ──────────────────────────────────────────────────────────────────────────
    # Baseline: Feature Lookup (no spatial)
    # ──────────────────────────────────────────────────────────────────────────
    print("\n\n*** BASELINE: Feature Lookup (no spatial) ***")

    def baseline_factory(train_seeds):
        lookup = build_feature_lookup(train_seeds)
        baseline = build_terrain_baseline(train_seeds)
        return lambda grid: predict_feature_lookup(grid, lookup, baseline)

    baseline_results = evaluate_method(all_seeds, baseline_factory)
    print_results(baseline_results, "BASELINE: Feature Lookup")
    baseline_score = baseline_results["overall"]
    baseline_dynamic = baseline_results["dynamic_overall"]

    # ──────────────────────────────────────────────────────────────────────────
    # C1: Neighbor-Weighted Spatial Smoothing -- parameter sweep
    # ──────────────────────────────────────────────────────────────────────────
    print("\n\n*** C1: Neighbor-Weighted Spatial Smoothing ***")
    print("Parameter sweep: sigma x terrain_weight")

    sigmas = [0.1, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0]
    terrain_weights = [1.0, 1.5, 2.0, 3.0]

    best_smooth_score = -1
    best_smooth_dynamic = -1
    best_smooth_params = None
    best_smooth_dynamic_params = None

    for tw in terrain_weights:
        for sigma in sigmas:
            def smooth_factory(train_seeds, _sigma=sigma, _tw=tw):
                lookup = build_feature_lookup(train_seeds)
                baseline = build_terrain_baseline(train_seeds)
                def predict_fn(grid):
                    pred = predict_feature_lookup(grid, lookup, baseline)
                    return spatial_smooth(pred, grid, sigma=_sigma, terrain_weight=_tw)
                return predict_fn

            results = evaluate_method(all_seeds, smooth_factory)
            overall = results["overall"]
            dynamic = results["dynamic_overall"]
            delta = overall - baseline_score

            if overall > best_smooth_score:
                best_smooth_score = overall
                best_smooth_params = (sigma, tw)

            if dynamic is not None and dynamic > best_smooth_dynamic:
                best_smooth_dynamic = dynamic
                best_smooth_dynamic_params = (sigma, tw)

            sign = "+" if delta >= 0 else ""
            print(f"  sigma={sigma:.1f}  tw={tw:.1f}  =>  overall={overall:.2f} ({sign}{delta:.2f})"
                  f"  dynamic={fmt_dynamic(dynamic)}")

    print(f"\n  BEST overall: sigma={best_smooth_params[0]}, tw={best_smooth_params[1]} "
          f"=> {best_smooth_score:.2f}")
    if best_smooth_dynamic_params:
        print(f"  BEST dynamic: sigma={best_smooth_dynamic_params[0]}, "
              f"tw={best_smooth_dynamic_params[1]} => {best_smooth_dynamic:.2f}")

    # Detailed results for best config
    best_sigma, best_tw = best_smooth_params

    def best_smooth_factory(train_seeds):
        lookup = build_feature_lookup(train_seeds)
        baseline = build_terrain_baseline(train_seeds)
        def predict_fn(grid):
            pred = predict_feature_lookup(grid, lookup, baseline)
            return spatial_smooth(pred, grid, sigma=best_sigma, terrain_weight=best_tw)
        return predict_fn

    best_smooth_results = evaluate_method(all_seeds, best_smooth_factory)
    print_results(best_smooth_results,
                  f"C1 BEST: Spatial Smoothing (sigma={best_sigma}, tw={best_tw})")

    # ──────────────────────────────────────────────────────────────────────────
    # C3: Gaussian Process Residual Correction
    # ──────────────────────────────────────────────────────────────────────────
    print("\n\n*** C3: Gaussian Process Residual Correction ***")
    print("Parameter sweep: length_scale x correction_strength")

    gp_length_scales = [3.0, 5.0, 8.0, 12.0]
    gp_strengths = [0.3, 0.5, 0.7, 1.0, 1.5, 2.0]

    best_gp_score = -1
    best_gp_dynamic = -1
    best_gp_params = None

    for ls in gp_length_scales:
        for gs in gp_strengths:
            def gp_factory(train_seeds, _ls=ls, _gs=gs):
                lookup = build_feature_lookup(train_seeds)
                baseline = build_terrain_baseline(train_seeds)
                gp_result = fit_gp_residual_model(
                    train_seeds, lookup, baseline,
                    length_scale=_ls, alpha_noise=0.1
                )
                def predict_fn(grid):
                    return predict_with_gp_correction(
                        grid, lookup, baseline, gp_result,
                        correction_strength=_gs
                    )
                return predict_fn

            results = evaluate_method(all_seeds, gp_factory)
            overall = results["overall"]
            dynamic = results["dynamic_overall"]
            delta = overall - baseline_score

            if overall > best_gp_score:
                best_gp_score = overall
                best_gp_params = (ls, gs)

            if dynamic is not None and dynamic > best_gp_dynamic:
                best_gp_dynamic = dynamic

            sign = "+" if delta >= 0 else ""
            print(f"  ls={ls:.1f}  strength={gs:.1f}  =>  overall={overall:.2f} ({sign}{delta:.2f})"
                  f"  dynamic={fmt_dynamic(dynamic)}")

    print(f"\n  BEST GP: ls={best_gp_params[0]}, strength={best_gp_params[1]} => {best_gp_score:.2f}")

    # Detailed results for best GP config
    best_ls, best_gs = best_gp_params

    def best_gp_factory(train_seeds):
        lookup = build_feature_lookup(train_seeds)
        baseline = build_terrain_baseline(train_seeds)
        gp_result = fit_gp_residual_model(
            train_seeds, lookup, baseline,
            length_scale=best_ls, alpha_noise=0.1
        )
        def predict_fn(grid):
            return predict_with_gp_correction(
                grid, lookup, baseline, gp_result,
                correction_strength=best_gs
            )
        return predict_fn

    best_gp_results = evaluate_method(all_seeds, best_gp_factory)
    print_results(best_gp_results,
                  f"C3 BEST: GP Correction (ls={best_ls}, strength={best_gs})")

    # ──────────────────────────────────────────────────────────────────────────
    # Combined: GP + Smoothing
    # ──────────────────────────────────────────────────────────────────────────
    print("\n\n*** Combined: GP Correction + Spatial Smoothing ***")

    combo_configs = [
        (best_sigma, best_tw, best_ls, best_gs),
        (0.3, 2.0, 5.0, 0.5),
        (0.5, 2.0, 5.0, 0.3),
        (0.3, 1.5, 8.0, 0.5),
        (0.5, 1.5, 5.0, 0.7),
        (0.1, 2.0, best_ls, best_gs),
        # Fine grid near best combo: vary sigma, gs
        (0.2, 1.0, best_ls, best_gs),
        (0.4, 1.0, best_ls, best_gs),
        (0.3, 1.0, best_ls, 1.5),
        (0.3, 1.0, best_ls, 2.0),
        (0.2, 1.0, best_ls, 1.5),
        (0.2, 1.0, best_ls, 2.0),
        (0.3, 1.0, 5.0, 1.0),
        (0.3, 1.0, 5.0, 1.5),
        (0.3, 1.0, 12.0, 1.0),
        (0.3, 1.0, 12.0, 1.5),
    ]
    # Deduplicate
    seen = set()
    unique_combos = []
    for c in combo_configs:
        if c not in seen:
            seen.add(c)
            unique_combos.append(c)
    combo_configs = unique_combos

    best_combo_score = -1
    best_combo_params = None

    for sigma, tw, ls, gs in combo_configs:
        def combo_factory(train_seeds, _s=sigma, _tw=tw, _ls=ls, _gs=gs):
            lookup = build_feature_lookup(train_seeds)
            baseline = build_terrain_baseline(train_seeds)
            gp_result = fit_gp_residual_model(
                train_seeds, lookup, baseline,
                length_scale=_ls, alpha_noise=0.1
            )
            def predict_fn(grid):
                return predict_spatial_combined(
                    grid, lookup, baseline,
                    sigma=_s, terrain_weight=_tw,
                    gp_result=gp_result, gp_strength=_gs
                )
            return predict_fn

        results = evaluate_method(all_seeds, combo_factory)
        overall = results["overall"]
        dynamic = results["dynamic_overall"]
        delta = overall - baseline_score

        if overall > best_combo_score:
            best_combo_score = overall
            best_combo_params = (sigma, tw, ls, gs)

        sign = "+" if delta >= 0 else ""
        print(f"  sigma={sigma:.1f} tw={tw:.1f} ls={ls:.1f} gs={gs:.1f}  =>  "
              f"overall={overall:.2f} ({sign}{delta:.2f})  dynamic={fmt_dynamic(dynamic)}")

    if best_combo_params:
        s, tw, ls, gs = best_combo_params
        print(f"\n  BEST combo: sigma={s}, tw={tw}, ls={ls}, gs={gs} => {best_combo_score:.2f}")

    # ──────────────────────────────────────────────────────────────────────────
    # Summary
    # ──────────────────────────────────────────────────────────────────────────
    elapsed = time.time() - t0

    print("\n\n")
    print("=" * 70)
    print("  FINAL SUMMARY")
    print("=" * 70)
    print(f"  Baseline (feature lookup):           {baseline_score:.2f}")
    print(f"  C1 Spatial Smoothing (best):         {best_smooth_score:.2f}  "
          f"(sigma={best_smooth_params[0]}, tw={best_smooth_params[1]})")
    print(f"  C3 GP Correction (best):             {best_gp_score:.2f}  "
          f"(ls={best_gp_params[0]}, strength={best_gp_params[1]})")
    if best_combo_params:
        s, tw, ls, gs = best_combo_params
        print(f"  Combined GP+Smooth (best):           {best_combo_score:.2f}  "
              f"(sigma={s}, tw={tw}, ls={ls}, gs={gs})")
    else:
        print(f"  Combined GP+Smooth (best):           N/A")
    print(f"\n  Elapsed time: {elapsed:.1f}s")
    print("=" * 70)

    # Report which approach is best
    all_scores = {
        'Baseline': baseline_score,
        'C1 Smoothing': best_smooth_score,
        'C3 GP': best_gp_score,
        'Combined': best_combo_score if best_combo_params else -1,
    }
    best_method = max(all_scores, key=all_scores.get)
    print(f"\n  WINNER: {best_method} ({all_scores[best_method]:.2f})")

    if all_scores[best_method] > baseline_score:
        improvement = all_scores[best_method] - baseline_score
        print(f"  Improvement over baseline: +{improvement:.2f}")
    else:
        print("  No spatial method improved over baseline.")
        print("  This may indicate that the feature lookup already captures")
        print("  spatial structure well, or that more training data is needed.")


if __name__ == "__main__":
    main()

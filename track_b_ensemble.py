#!/usr/bin/env python3
"""
Track B: Minimum Variance Portfolio (Markowitz) Ensemble.

Combines four base models using Markowitz mean-variance optimisation to find
the blend that minimises prediction variance (KL divergence) on held-out data.

Base models:
  1. Feature Lookup          (terrain + adjacency + coastal)
  2. Terrain Baseline        (terrain-type means only)
  3. Markov Chain            (replay-based transition matrices, matrix power)
  4. Bayesian + Lookup Prior (Dirichlet posteriors, feature lookup as prior)

Ensemble features:
  - Cell-type-conditional weights  (different weights per terrain type group)
  - Regime-conditional weights     (survival vs collapse rounds)
  - Markowitz minimum-variance optimisation (unconstrained + constrained)
  - Leave-one-round-out cross-validation
"""

import json
import os
import sys
import time
import numpy as np
from collections import defaultdict
from scipy.optimize import minimize

# ── Add project root so we can import sibling modules ────────────────────────

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from feature_predictor import (
    load_cache, extract_seeds, normalize_pred, weighted_kl_score,
    build_terrain_baseline, predict_terrain_baseline,
    build_feature_lookup, predict_feature_lookup,
    extract_cell_features, entropy, kl_divergence,
    NUM_CLASSES, W, H, MIN_PROB,
    OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN,
)
from regime_predictor import classify_round_regime

# ── Try importing optional modules (may not be in worktree) ──────────────────

# Bayesian predictor
try:
    from bayesian_predictor import BayesianGridPredictor
    HAS_BAYESIAN = True
except ImportError:
    HAS_BAYESIAN = False
    print("[ensemble] bayesian_predictor.py not found — Bayesian model disabled")

# Markov predictor — we use its internal helpers but manage data loading ourselves
try:
    from markov_predictor import MarkovPredictor, _cell_context, TERRAIN_TO_CLASS
    HAS_MARKOV = True
except ImportError:
    HAS_MARKOV = False
    print("[ensemble] markov_predictor.py not found — Markov model disabled")


# ══════════════════════════════════════════════════════════════════════════════
# Constants
# ══════════════════════════════════════════════════════════════════════════════

PROB_FLOOR = 0.005
REPLAY_DIR_CANDIDATES = [
    os.path.join(SCRIPT_DIR, "data", "replays"),
    os.path.join(os.path.dirname(SCRIPT_DIR), "data", "replays"),
    # Main repo fallback (worktree case)
    os.path.join(SCRIPT_DIR, "..", "..", "..", "data", "replays"),
]

# Cell-type groups for conditional weights
CELL_GROUPS = {
    "static":     {OCEAN, MOUNTAIN},
    "settlement": {SETTLEMENT, PORT},
    "forest":     {FOREST},
    "plains":     {PLAINS, EMPTY, RUIN},
}

GROUP_NAMES = list(CELL_GROUPS.keys())


def find_replay_dir():
    """Find the replay directory, checking several possible locations."""
    for d in REPLAY_DIR_CANDIDATES:
        real = os.path.realpath(d)
        if os.path.isdir(real):
            return real
    return None


def floor_and_normalize(pred, floor=PROB_FLOOR):
    """Apply probability floor and renormalize."""
    pred = np.maximum(pred, floor)
    pred /= pred.sum(axis=-1, keepdims=True)
    return pred


def cell_group_for_terrain(terrain):
    """Return the group name for a given terrain code."""
    for gname, codes in CELL_GROUPS.items():
        if terrain in codes:
            return gname
    return "plains"  # fallback


# ══════════════════════════════════════════════════════════════════════════════
# Preloaded Markov Transition Cache
# ══════════════════════════════════════════════════════════════════════════════

class MarkovTransitionCache:
    """Preloads all replay transitions once, keyed by round_id.

    This avoids re-reading hundreds of JSON files for each cross-validation
    fold. Instead, transitions are loaded once and selectively summed.
    """

    def __init__(self):
        # per_round_transitions[round_id][ctx] = (6, 6) count matrix
        self.per_round_transitions = {}
        # per_round_direct[round_id][ctx] = (6,) direct year-0->year-50 counts
        self.per_round_direct = {}
        # per_round_direct_totals[round_id][ctx] = int count
        self.per_round_direct_totals = {}
        self.loaded = False

    def load_all(self, replay_dir, max_replays_per_seed=50):
        """Load all replay transitions, grouped by round_id."""
        if not os.path.isdir(replay_dir):
            print(f"[markov-cache] Replay dir not found: {replay_dir}")
            return

        t0 = time.time()
        round_dirs = [d for d in os.listdir(replay_dir)
                      if os.path.isdir(os.path.join(replay_dir, d))]

        total_replays = 0
        for round_id in sorted(round_dirs):
            round_path = os.path.join(replay_dir, round_id)
            seed_dirs = [d for d in os.listdir(round_path)
                         if d.startswith("seed_") and
                         os.path.isdir(os.path.join(round_path, d))]

            round_trans = defaultdict(lambda: np.zeros((NUM_CLASSES, NUM_CLASSES)))
            round_direct = defaultdict(lambda: np.zeros(NUM_CLASSES))
            round_direct_totals = defaultdict(int)

            for seed_dir in sorted(seed_dirs):
                seed_path = os.path.join(round_path, seed_dir)
                files = sorted([f for f in os.listdir(seed_path)
                                if f.endswith(".json")])[:max_replays_per_seed]

                for fname in files:
                    fpath = os.path.join(seed_path, fname)
                    with open(fpath) as f:
                        replay = json.load(f)

                    frames = replay["frames"]
                    initial_grid = frames[0]["grid"]

                    # Extract frame-to-frame transitions
                    for t in range(len(frames) - 1):
                        grid_t = frames[t]["grid"]
                        grid_t1 = frames[t + 1]["grid"]
                        for y in range(H):
                            for x in range(W):
                                ctx = _cell_context(initial_grid, x, y)
                                if ctx is None:
                                    continue
                                cls_t = TERRAIN_TO_CLASS.get(grid_t[y][x], 0)
                                cls_t1 = TERRAIN_TO_CLASS.get(grid_t1[y][x], 0)
                                round_trans[ctx][cls_t, cls_t1] += 1

                    # Direct year-0 -> year-50
                    grid_0 = frames[0]["grid"]
                    grid_50 = frames[-1]["grid"]
                    for y in range(H):
                        for x in range(W):
                            ctx = _cell_context(initial_grid, x, y)
                            if ctx is None:
                                continue
                            cls_50 = TERRAIN_TO_CLASS.get(grid_50[y][x], 0)
                            round_direct[ctx][cls_50] += 1
                            round_direct_totals[ctx] += 1

                    total_replays += 1

            # Convert defaultdicts to regular dicts for this round
            self.per_round_transitions[round_id] = dict(round_trans)
            self.per_round_direct[round_id] = dict(round_direct)
            self.per_round_direct_totals[round_id] = dict(round_direct_totals)

        self.loaded = True
        elapsed = time.time() - t0
        print(f"[markov-cache] Loaded {total_replays} replays from "
              f"{len(round_dirs)} rounds in {elapsed:.1f}s")

    def build_predictor(self, include_round_ids):
        """Build a MarkovPredictor from a subset of rounds.

        This is fast because it just sums pre-loaded numpy arrays.
        """
        predictor = MarkovPredictor()

        for rid in include_round_ids:
            if rid not in self.per_round_transitions:
                continue

            for ctx, counts in self.per_round_transitions[rid].items():
                predictor.transition_counts[ctx] += counts

            for ctx, counts in self.per_round_direct[rid].items():
                predictor.direct_counts[ctx] += counts

            for ctx, total in self.per_round_direct_totals[rid].items():
                predictor.direct_totals[ctx] += total

        if len(predictor.transition_counts) > 0:
            predictor.fitted = True
            return predictor
        return None


# Global cache instance
_markov_cache = None


def get_markov_cache(replay_dir):
    """Get or create the global Markov transition cache."""
    global _markov_cache
    if _markov_cache is None and replay_dir:
        _markov_cache = MarkovTransitionCache()
        _markov_cache.load_all(replay_dir)
    return _markov_cache


# ══════════════════════════════════════════════════════════════════════════════
# Model Wrapper Functions
# ══════════════════════════════════════════════════════════════════════════════

def make_feature_lookup_predictor(train_seeds):
    """Build and return a feature lookup prediction function."""
    lookup = build_feature_lookup(train_seeds)
    baseline = build_terrain_baseline(train_seeds)

    def predict(initial_grid):
        return predict_feature_lookup(initial_grid, lookup, baseline)
    return predict


def make_terrain_baseline_predictor(train_seeds):
    """Build and return a terrain baseline prediction function."""
    baseline = build_terrain_baseline(train_seeds)

    def predict(initial_grid):
        return predict_terrain_baseline(initial_grid, baseline)
    return predict


def make_markov_predictor_from_cache(train_round_ids, replay_dir):
    """Build a Markov predictor from cached transitions.

    Much faster than re-reading replay files for each fold.
    """
    if not HAS_MARKOV or replay_dir is None:
        return None

    cache = get_markov_cache(replay_dir)
    if cache is None or not cache.loaded:
        return None

    predictor = cache.build_predictor(train_round_ids)
    if predictor is None:
        return None

    def predict(initial_grid):
        return predictor.predict(initial_grid, n_steps=50, blend_direct=0.3)
    return predict


def make_bayesian_predictor(train_seeds):
    """Build and return a Bayesian predictor function (with feature lookup prior)."""
    if not HAS_BAYESIAN:
        return None

    # Build the feature lookup to use as prior
    lookup = build_feature_lookup(train_seeds)
    baseline = build_terrain_baseline(train_seeds)

    def predict(initial_grid):
        prior_pred = predict_feature_lookup(initial_grid, lookup, baseline)
        bp = BayesianGridPredictor(
            initial_grid,
            prior_predictions=prior_pred,
            prior_strength=5.0,
        )
        return bp.predict_all(floor=PROB_FLOOR)
    return predict


# ══════════════════════════════════════════════════════════════════════════════
# Error Covariance and Markowitz Optimisation
# ══════════════════════════════════════════════════════════════════════════════

def compute_per_cell_kl_errors(gt, predictions_list):
    """Compute per-cell KL divergence errors for each model.

    Args:
        gt: (H, W, 6) ground truth distribution
        predictions_list: list of (H, W, 6) prediction arrays

    Returns:
        (n_models, H*W) array of per-cell KL divergences
    """
    n_models = len(predictions_list)
    errors = np.zeros((n_models, H * W))

    for m, pred in enumerate(predictions_list):
        kl_cells = kl_divergence(gt, pred)  # (H, W)
        errors[m] = kl_cells.ravel()

    return errors


def compute_error_covariance(all_errors_list):
    """Compute model x model error covariance matrix from multiple seeds.

    Args:
        all_errors_list: list of (n_models, n_cells) arrays, one per seed

    Returns:
        (n_models, n_models) covariance matrix
    """
    stacked = np.concatenate(all_errors_list, axis=1)  # (n_models, total_cells)
    cov = np.cov(stacked)  # (n_models, n_models)

    # Handle scalar case (single model)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]])

    # Regularize to ensure positive-definiteness
    n = cov.shape[0]
    cov += np.eye(n) * 1e-6

    return cov


def compute_grouped_error_covariance(all_errors_list, all_group_labels_list):
    """Compute per-cell-group error covariance matrices.

    Args:
        all_errors_list: list of (n_models, n_cells) per seed
        all_group_labels_list: list of (n_cells,) group labels per seed

    Returns:
        dict {group_name: (n_models, n_models) covariance}
    """
    group_errors = defaultdict(list)

    for errors, groups in zip(all_errors_list, all_group_labels_list):
        for gname in GROUP_NAMES:
            mask = (groups == gname)
            if mask.sum() > 0:
                group_errors[gname].append(errors[:, mask])

    result = {}
    for gname, err_list in group_errors.items():
        stacked = np.concatenate(err_list, axis=1)
        n = stacked.shape[0]
        if stacked.shape[1] < n + 1:
            result[gname] = np.eye(n)
        else:
            cov = np.cov(stacked)
            if cov.ndim == 0:
                cov = np.array([[float(cov)]])
            cov += np.eye(n) * 1e-6
            result[gname] = cov

    return result


def markowitz_unconstrained(cov_matrix):
    """Analytic minimum-variance portfolio: w = Sigma^{-1} * 1 / (1^T * Sigma^{-1} * 1).

    Returns weight vector that sums to 1 (can be negative).
    """
    n = cov_matrix.shape[0]
    ones = np.ones(n)
    try:
        inv_cov = np.linalg.inv(cov_matrix)
    except np.linalg.LinAlgError:
        inv_cov = np.linalg.pinv(cov_matrix)

    w = inv_cov @ ones
    denom = ones @ inv_cov @ ones
    if abs(denom) < 1e-15:
        return np.ones(n) / n
    w /= denom
    return w


def markowitz_constrained(cov_matrix):
    """Constrained minimum-variance: weights >= 0 and sum to 1.

    Uses scipy.optimize.minimize with SLSQP.
    """
    n = cov_matrix.shape[0]

    def objective(w):
        return w @ cov_matrix @ w

    def grad(w):
        return 2.0 * cov_matrix @ w

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0,
                    "jac": lambda w: np.ones(n)}]
    bounds = [(0.0, 1.0)] * n
    w0 = np.ones(n) / n

    result = minimize(
        objective, w0,
        jac=grad,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 500},
    )

    if result.success:
        return result.x
    else:
        return np.ones(n) / n


def blend_predictions(predictions_list, weights, floor=PROB_FLOOR):
    """Blend model predictions using given weights.

    Args:
        predictions_list: list of (H, W, 6) arrays
        weights: (n_models,) weight vector

    Returns:
        (H, W, 6) blended prediction
    """
    blended = np.zeros_like(predictions_list[0])
    for w, pred in zip(weights, predictions_list):
        blended += w * pred
    return floor_and_normalize(blended, floor)


def blend_predictions_grouped(predictions_list, group_weights, initial_grid,
                               floor=PROB_FLOOR):
    """Blend model predictions using cell-group-conditional weights.

    Args:
        predictions_list: list of (H, W, 6) arrays
        group_weights: dict {group_name: (n_models,) weights}
        initial_grid: 2D grid for determining cell groups

    Returns:
        (H, W, 6) blended prediction
    """
    grid = np.array(initial_grid)
    n_models = len(predictions_list)

    # Stack predictions for vectorized blending
    pred_stack = np.stack(predictions_list, axis=0)  # (n_models, H, W, 6)

    # Build per-cell weight array
    weight_map = np.zeros((H, W, n_models))
    for y in range(H):
        for x in range(W):
            terrain = grid[y, x]
            gname = cell_group_for_terrain(terrain)
            w = group_weights.get(gname, np.ones(n_models) / n_models)
            weight_map[y, x] = w

    # Blend: sum over model axis
    blended = np.einsum("mhwc,hwm->hwc", pred_stack, weight_map)

    return floor_and_normalize(blended, floor)


# ══════════════════════════════════════════════════════════════════════════════
# Cross-Validation Engine
# ══════════════════════════════════════════════════════════════════════════════

def get_cell_group_labels(initial_grid):
    """Return (H*W,) array of group name strings for each cell."""
    grid = np.array(initial_grid)
    labels = np.empty(H * W, dtype=object)
    for y in range(H):
        for x in range(W):
            labels[y * W + x] = cell_group_for_terrain(grid[y, x])
    return labels


def build_all_predictors(train_seeds, train_round_ids, replay_dir):
    """Build all base model predictors from training seeds.

    Returns (predictors_list, model_names_list).
    """
    predictors = []
    model_names = []

    # 1. Feature Lookup
    predictors.append(make_feature_lookup_predictor(train_seeds))
    model_names.append("Feature Lookup")

    # 2. Terrain Baseline
    tb = make_terrain_baseline_predictor(train_seeds)
    predictors.append(tb)
    model_names.append("Terrain Baseline")

    # 3. Markov Chain (from cache)
    if HAS_MARKOV and replay_dir:
        mk = make_markov_predictor_from_cache(train_round_ids, replay_dir)
        if mk is not None:
            predictors.append(mk)
            model_names.append("Markov Chain")
        else:
            # Use terrain baseline as placeholder
            predictors.append(tb)
            model_names.append("Markov Chain")

    # 4. Bayesian + Lookup Prior
    if HAS_BAYESIAN:
        predictors.append(make_bayesian_predictor(train_seeds))
        model_names.append("Bayesian+Lookup")

    return predictors, model_names


def run_cross_validation(cache, replay_dir=None):
    """Full leave-one-round-out cross-validation.

    For each fold:
      1. Train all base models on training rounds
      2. Generate predictions on test seeds
      3. Compute per-cell KL errors via inner CV (for covariance)
      4. Build error covariance matrices (global, per-group, per-regime)
      5. Compute Markowitz weights
      6. Evaluate all blend strategies on held-out test data

    Returns detailed results dict.
    """
    all_seeds = extract_seeds(cache)
    round_ids = sorted(set(s["round_id"] for s in all_seeds))
    n_rounds = len(round_ids)

    print(f"Loaded {len(all_seeds)} seeds from {n_rounds} rounds")
    print(f"Replay dir: {replay_dir or 'NOT FOUND'}")
    print()

    # Preload Markov transitions (once!)
    if HAS_MARKOV and replay_dir:
        get_markov_cache(replay_dir)
        print()

    # Classify regimes for all rounds
    round_regimes = {}
    rounds_by_id = defaultdict(list)
    for s in all_seeds:
        rounds_by_id[s["round_id"]].append(s)
    for rid, seeds_for_round in rounds_by_id.items():
        regime, surv = classify_round_regime(seeds_for_round)
        round_regimes[rid] = regime
        print(f"  Round {rid[:12]}: regime={regime} (survival_rate={surv:.3f})")
    print()

    # Determine model lineup
    model_names = ["Feature Lookup", "Terrain Baseline"]
    if HAS_MARKOV and replay_dir:
        model_names.append("Markov Chain")
    if HAS_BAYESIAN:
        model_names.append("Bayesian+Lookup")
    n_models = len(model_names)

    # Per-fold results
    fold_results = []

    for fold_idx, held_out_round in enumerate(round_ids):
        t_fold_start = time.time()
        print(f"{'='*65}")
        print(f"FOLD {fold_idx+1}/{n_rounds}: hold out {held_out_round[:12]} "
              f"(regime={round_regimes[held_out_round]})")
        print(f"{'='*65}")

        train_seeds = [s for s in all_seeds if s["round_id"] != held_out_round]
        test_seeds = [s for s in all_seeds if s["round_id"] == held_out_round]
        test_regime = round_regimes[held_out_round]
        train_round_ids = sorted(set(s["round_id"] for s in train_seeds))

        # ── Build outer base models (for test evaluation) ────────────────────
        outer_predictors, _ = build_all_predictors(
            train_seeds, train_round_ids, replay_dir
        )

        # ── Inner CV: compute error covariance on training data ──────────────
        inner_errors = []
        inner_group_labels = []
        inner_regime_errors = defaultdict(list)
        inner_regime_groups = defaultdict(list)

        for inner_held_out in train_round_ids:
            inner_train_seeds = [s for s in train_seeds
                                 if s["round_id"] != inner_held_out]
            inner_test_seeds = [s for s in train_seeds
                                if s["round_id"] == inner_held_out]
            inner_round_ids = [rid for rid in train_round_ids
                               if rid != inner_held_out]
            inner_regime = round_regimes[inner_held_out]

            # Build inner models (fast: uses cache for Markov)
            inner_predictors, _ = build_all_predictors(
                inner_train_seeds, inner_round_ids, replay_dir
            )

            # Compute errors on inner test seeds
            for seed in inner_test_seeds:
                preds = [floor_and_normalize(p(seed["initial_grid"]))
                         for p in inner_predictors]
                gt = seed["ground_truth"]
                errors = compute_per_cell_kl_errors(gt, preds)
                group_labels = get_cell_group_labels(seed["initial_grid"])

                inner_errors.append(errors)
                inner_group_labels.append(group_labels)
                inner_regime_errors[inner_regime].append(errors)
                inner_regime_groups[inner_regime].append(group_labels)

        # ── Compute covariance matrices ──────────────────────────────────────
        global_cov = compute_error_covariance(inner_errors)

        group_covs = compute_grouped_error_covariance(
            inner_errors, inner_group_labels
        )

        regime_covs = {}
        for regime, err_list in inner_regime_errors.items():
            if len(err_list) >= 2:
                regime_covs[regime] = compute_error_covariance(err_list)
            else:
                regime_covs[regime] = global_cov

        regime_group_covs = {}
        for regime in inner_regime_errors:
            if len(inner_regime_errors[regime]) >= 2:
                regime_group_covs[regime] = compute_grouped_error_covariance(
                    inner_regime_errors[regime],
                    inner_regime_groups[regime],
                )
            else:
                regime_group_covs[regime] = group_covs

        # ── Compute Markowitz weights ────────────────────────────────────────
        w_global_unc = markowitz_unconstrained(global_cov)
        w_global_con = markowitz_constrained(global_cov)

        w_per_group = {}
        for gname in GROUP_NAMES:
            if gname in group_covs:
                w_per_group[gname] = markowitz_constrained(group_covs[gname])
            else:
                w_per_group[gname] = np.ones(n_models) / n_models

        w_regime = {}
        for regime in regime_covs:
            w_regime[regime] = markowitz_constrained(regime_covs[regime])

        w_regime_group = {}
        for regime in regime_group_covs:
            w_regime_group[regime] = {}
            for gname in GROUP_NAMES:
                rcg = regime_group_covs[regime]
                if gname in rcg:
                    w_regime_group[regime][gname] = markowitz_constrained(
                        rcg[gname]
                    )
                else:
                    w_regime_group[regime][gname] = w_regime.get(
                        regime, np.ones(n_models) / n_models
                    )

        # ── Print weights ────────────────────────────────────────────────────
        print(f"\n  Markowitz Weights (fold {fold_idx+1}):")
        print(f"    Models: {model_names}")
        print(f"    Global unconstrained: {np.round(w_global_unc, 4)}")
        print(f"    Global constrained:   {np.round(w_global_con, 4)}")
        print(f"    Per-group constrained:")
        for gname in GROUP_NAMES:
            w = w_per_group.get(gname, np.ones(n_models) / n_models)
            print(f"      {gname:12s}: {np.round(w, 4)}")
        print(f"    Per-regime constrained:")
        for regime, w in w_regime.items():
            print(f"      {regime:12s}: {np.round(w, 4)}")
        if w_regime_group:
            print(f"    Regime+Group constrained:")
            for regime in w_regime_group:
                for gname in GROUP_NAMES:
                    w = w_regime_group[regime].get(
                        gname, np.ones(n_models) / n_models
                    )
                    print(f"      {regime}|{gname:12s}: {np.round(w, 4)}")

        # ── Evaluate on test seeds ───────────────────────────────────────────
        strategy_scores = defaultdict(list)

        for seed in test_seeds:
            grid = seed["initial_grid"]
            gt = seed["ground_truth"]

            # Generate base model predictions
            preds = [floor_and_normalize(p(grid)) for p in outer_predictors]

            # Individual model scores
            for m_idx, mname in enumerate(model_names):
                score = weighted_kl_score(gt, preds[m_idx])
                strategy_scores[f"Individual: {mname}"].append(score)

            # Uniform blend
            w_uniform = np.ones(n_models) / n_models
            uniform_blend = blend_predictions(preds, w_uniform)
            strategy_scores["Uniform Blend"].append(
                weighted_kl_score(gt, uniform_blend)
            )

            # Markowitz global unconstrained
            mkz_unc = blend_predictions(preds, w_global_unc)
            strategy_scores["Markowitz Global (unc)"].append(
                weighted_kl_score(gt, mkz_unc)
            )

            # Markowitz global constrained
            mkz_con = blend_predictions(preds, w_global_con)
            strategy_scores["Markowitz Global (con)"].append(
                weighted_kl_score(gt, mkz_con)
            )

            # Markowitz per-group constrained
            mkz_grp = blend_predictions_grouped(preds, w_per_group, grid)
            strategy_scores["Markowitz Per-Group"].append(
                weighted_kl_score(gt, mkz_grp)
            )

            # Markowitz regime-conditional constrained
            if test_regime in w_regime:
                mkz_reg = blend_predictions(preds, w_regime[test_regime])
            else:
                mkz_reg = blend_predictions(preds, w_global_con)
            strategy_scores["Markowitz Regime"].append(
                weighted_kl_score(gt, mkz_reg)
            )

            # Markowitz regime+group conditional constrained
            if test_regime in w_regime_group:
                mkz_rg = blend_predictions_grouped(
                    preds, w_regime_group[test_regime], grid
                )
            else:
                mkz_rg = blend_predictions_grouped(preds, w_per_group, grid)
            strategy_scores["Markowitz Regime+Group"].append(
                weighted_kl_score(gt, mkz_rg)
            )

        # ── Print fold results ───────────────────────────────────────────────
        t_fold_elapsed = time.time() - t_fold_start
        print(f"\n  Test scores (round {held_out_round[:12]}, "
              f"regime={test_regime}) [{t_fold_elapsed:.1f}s]:")
        fold_summary = {}
        for strategy, scores in sorted(strategy_scores.items()):
            mean_s = np.mean(scores)
            fold_summary[strategy] = mean_s
            per_seed = " ".join(f"{s:.2f}" for s in scores)
            print(f"    {strategy:35s}  mean={mean_s:6.2f}  [{per_seed}]")

        fold_results.append({
            "held_out_round": held_out_round,
            "regime": test_regime,
            "scores": dict(strategy_scores),
            "weights": {
                "global_unc": w_global_unc.tolist(),
                "global_con": w_global_con.tolist(),
                "per_group": {g: w.tolist() for g, w in w_per_group.items()},
                "regime": {r: w.tolist() for r, w in w_regime.items()},
            },
        })
        print()

    # ══════════════════════════════════════════════════════════════════════════
    # Overall Summary
    # ══════════════════════════════════════════════════════════════════════════

    print()
    print("=" * 72)
    print("OVERALL CROSS-VALIDATION RESULTS")
    print("=" * 72)

    # Collect all strategies
    all_strategies = set()
    for fr in fold_results:
        all_strategies.update(fr["scores"].keys())
    all_strategies = sorted(all_strategies)

    # Compute overall means
    print(f"\n{'Strategy':40s}  {'Mean':>7s}  {'Std':>6s}  Per-Fold Means")
    print("-" * 72)
    strategy_overall = {}
    for strategy in all_strategies:
        fold_means = []
        for fr in fold_results:
            if strategy in fr["scores"]:
                fold_means.append(np.mean(fr["scores"][strategy]))
        if fold_means:
            overall_mean = np.mean(fold_means)
            overall_std = np.std(fold_means)
            strategy_overall[strategy] = overall_mean
            per_fold = " ".join(f"{m:.1f}" for m in fold_means)
            print(f"  {strategy:38s}  {overall_mean:7.2f}  "
                  f"{overall_std:6.2f}  [{per_fold}]")

    # ── Best strategy ────────────────────────────────────────────────────────
    if strategy_overall:
        best_strategy = max(strategy_overall, key=strategy_overall.get)
        best_score = strategy_overall[best_strategy]

        individual_scores = {k: v for k, v in strategy_overall.items()
                             if k.startswith("Individual:")}
        if individual_scores:
            best_individual = max(individual_scores, key=individual_scores.get)
            best_ind_score = individual_scores[best_individual]
        else:
            best_individual = "N/A"
            best_ind_score = 0

        print()
        print(f"  BEST INDIVIDUAL:  {best_individual} = {best_ind_score:.2f}")
        print(f"  BEST ENSEMBLE:    {best_strategy} = {best_score:.2f}")
        if best_ind_score > 0:
            improvement = best_score - best_ind_score
            print(f"  ENSEMBLE GAIN:    {improvement:+.2f} points")

    # ── Regime-specific summary ──────────────────────────────────────────────
    print()
    print("Regime-specific breakdown:")
    regimes_seen = set(fr["regime"] for fr in fold_results)
    for regime in sorted(regimes_seen):
        regime_folds = [fr for fr in fold_results if fr["regime"] == regime]
        print(f"\n  Regime: {regime} ({len(regime_folds)} folds)")
        for strategy in all_strategies:
            scores = []
            for fr in regime_folds:
                if strategy in fr["scores"]:
                    scores.extend(fr["scores"][strategy])
            if scores:
                print(f"    {strategy:38s}  mean={np.mean(scores):6.2f}")

    # ── Average weights across folds ─────────────────────────────────────────
    print()
    print("Average Markowitz Weights Across Folds:")
    print(f"  Models: {model_names}")

    avg_w_con = np.mean([fr["weights"]["global_con"]
                         for fr in fold_results], axis=0)
    print(f"  Global constrained (avg): {np.round(avg_w_con, 4)}")

    for gname in GROUP_NAMES:
        weights_list = []
        for fr in fold_results:
            if gname in fr["weights"]["per_group"]:
                weights_list.append(fr["weights"]["per_group"][gname])
        if weights_list:
            avg_w = np.mean(weights_list, axis=0)
            print(f"  {gname:12s} (avg): {np.round(avg_w, 4)}")

    for regime in sorted(regimes_seen):
        weights_list = []
        for fr in fold_results:
            if regime in fr["weights"]["regime"]:
                weights_list.append(fr["weights"]["regime"][regime])
        if weights_list:
            avg_w = np.mean(weights_list, axis=0)
            print(f"  regime={regime:12s} (avg): {np.round(avg_w, 4)}")

    return fold_results, strategy_overall


# ══════════════════════════════════════════════════════════════════════════════
# Ensemble Predictor (for production use)
# ══════════════════════════════════════════════════════════════════════════════

class MarkowitzEnsemble:
    """Production-ready ensemble predictor using pre-computed weights.

    Usage:
        ensemble = MarkowitzEnsemble()
        ensemble.fit(all_seeds, replay_dir)
        pred = ensemble.predict(initial_grid, regime="survival")
    """

    def __init__(self):
        self.predictors = []
        self.model_names = []
        self.global_weights = None
        self.group_weights = {}
        self.regime_weights = {}
        self.regime_group_weights = {}
        self.fitted = False

    def fit(self, all_seeds, replay_dir=None):
        """Fit all base models and compute optimal weights via CV."""
        print("[MarkowitzEnsemble] Fitting base models...")

        round_ids = sorted(set(s["round_id"] for s in all_seeds))

        # Build base models on ALL training data
        self.predictors, self.model_names = build_all_predictors(
            all_seeds, round_ids, replay_dir
        )
        n_models = len(self.predictors)

        # Classify regimes
        round_regimes = {}
        rounds_by_id = defaultdict(list)
        for s in all_seeds:
            rounds_by_id[s["round_id"]].append(s)
        for rid, seeds_for_round in rounds_by_id.items():
            regime, _ = classify_round_regime(seeds_for_round)
            round_regimes[rid] = regime

        # Compute weights using leave-one-round-out
        all_errors = []
        all_group_labels = []
        regime_errors = defaultdict(list)
        regime_group_labels = defaultdict(list)

        for held_out in round_ids:
            train = [s for s in all_seeds if s["round_id"] != held_out]
            test = [s for s in all_seeds if s["round_id"] == held_out]
            regime = round_regimes[held_out]
            train_rids = [r for r in round_ids if r != held_out]

            inner_preds_fns, _ = build_all_predictors(
                train, train_rids, replay_dir
            )

            for seed in test:
                preds = [floor_and_normalize(p(seed["initial_grid"]))
                         for p in inner_preds_fns]
                errors = compute_per_cell_kl_errors(seed["ground_truth"], preds)
                groups = get_cell_group_labels(seed["initial_grid"])
                all_errors.append(errors)
                all_group_labels.append(groups)
                regime_errors[regime].append(errors)
                regime_group_labels[regime].append(groups)

        # Compute weight matrices
        global_cov = compute_error_covariance(all_errors)
        self.global_weights = markowitz_constrained(global_cov)

        group_covs = compute_grouped_error_covariance(
            all_errors, all_group_labels
        )
        for gname in GROUP_NAMES:
            if gname in group_covs:
                self.group_weights[gname] = markowitz_constrained(
                    group_covs[gname]
                )
            else:
                self.group_weights[gname] = np.ones(n_models) / n_models

        for regime, err_list in regime_errors.items():
            if len(err_list) >= 2:
                rcov = compute_error_covariance(err_list)
                self.regime_weights[regime] = markowitz_constrained(rcov)

                rcg = compute_grouped_error_covariance(
                    err_list, regime_group_labels[regime]
                )
                self.regime_group_weights[regime] = {}
                for gname in GROUP_NAMES:
                    if gname in rcg:
                        self.regime_group_weights[regime][gname] = \
                            markowitz_constrained(rcg[gname])
                    else:
                        self.regime_group_weights[regime][gname] = \
                            self.regime_weights.get(
                                regime, np.ones(n_models) / n_models
                            )

        self.fitted = True
        print(f"[MarkowitzEnsemble] Fitted {n_models} models:")
        print(f"  Models: {self.model_names}")
        print(f"  Global weights: {np.round(self.global_weights, 4)}")
        for gname in GROUP_NAMES:
            w = self.group_weights.get(gname, self.global_weights)
            print(f"  {gname:12s}: {np.round(w, 4)}")
        for regime, w in self.regime_weights.items():
            print(f"  regime={regime:12s}: {np.round(w, 4)}")

    def predict(self, initial_grid, regime=None, use_group_weights=True):
        """Generate blended prediction.

        Args:
            initial_grid: 40x40 terrain grid
            regime: "survival", "collapse", or None for global weights
            use_group_weights: if True, use cell-type-conditional weights

        Returns:
            (40, 40, 6) probability distribution
        """
        if not self.fitted:
            raise RuntimeError("Call fit() first")

        preds = [floor_and_normalize(p(initial_grid))
                 for p in self.predictors]

        if use_group_weights:
            if regime and regime in self.regime_group_weights:
                weights = self.regime_group_weights[regime]
            else:
                weights = self.group_weights
            return blend_predictions_grouped(preds, weights, initial_grid)
        else:
            if regime and regime in self.regime_weights:
                w = self.regime_weights[regime]
            else:
                w = self.global_weights
            return blend_predictions(preds, w)


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 72)
    print("TRACK B: MARKOWITZ MINIMUM-VARIANCE ENSEMBLE")
    print("=" * 72)
    print()

    # Load data
    cache_path = os.path.join(SCRIPT_DIR, "data", "ground_truth_cache.json")
    if not os.path.exists(cache_path):
        cache_path = os.path.join(os.path.dirname(SCRIPT_DIR),
                                   "data", "ground_truth_cache.json")
    cache = load_cache(cache_path)

    replay_dir = find_replay_dir()

    # Run full cross-validation
    fold_results, overall = run_cross_validation(cache, replay_dir)

    print()
    print("=" * 72)
    print("DONE")
    print("=" * 72)

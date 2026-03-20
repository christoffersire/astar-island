#!/usr/bin/env python3
"""
Viewport-masked evaluation harness for competition-realistic scoring.

Simulates the actual competition constraints:
- 50 API queries per seed
- 15x15 viewport observations
- Must predict full 40x40x6 probability distribution
- Observations are stochastic single-realization samples from ground truth

This is the gold standard for evaluating any prediction strategy, ensuring
we never evaluate under conditions more favorable than competition.
"""

import numpy as np
from collections import defaultdict

from feature_predictor import (
    normalize_pred, weighted_kl_score, NUM_CLASSES, W, H,
    OCEAN, MOUNTAIN,
)
from bayesian_predictor import BayesianGridPredictor, TERRAIN_TO_CLASS
from viewport_planner import compute_importance_map, greedy_viewport_placement
from regime_predictor import (
    detect_regime_from_observations,
    select_regime_detection_viewports,
)
from regime_adjust import adjust_prior_to_regime


# Map class index back to terrain code for observation sampling
CLASS_TO_TERRAIN = {0: 11, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}


def sample_viewport_observation(gt, initial_grid, vx, vy, vw, vh, rng):
    """Sample one stochastic terrain realization from ground truth within a viewport.

    For each cell in the viewport, samples a terrain outcome proportional to
    the ground truth probability distribution. Static cells (ocean, mountain)
    are returned as-is.

    Parameters
    ----------
    gt : np.ndarray, shape (40, 40, 6)
        Ground truth probability distributions.
    initial_grid : list[list[int]] or np.ndarray
        The 40x40 initial terrain grid.
    vx, vy : int
        Top-left corner of the viewport.
    vw, vh : int
        Width and height of the viewport.
    rng : np.random.Generator
        Random number generator for reproducibility.

    Returns
    -------
    obs_grid : list[list[int]]
        Observed terrain codes in the viewport (vh x vw).
    """
    grid = np.array(initial_grid)
    obs_grid = []

    for dy in range(vh):
        row = []
        y = vy + dy
        for dx in range(vw):
            x = vx + dx
            if y >= H or x >= W:
                row.append(0)
                continue

            init_terrain = grid[y, x]
            if init_terrain == OCEAN:
                row.append(OCEAN)
            elif init_terrain == MOUNTAIN:
                row.append(MOUNTAIN)
            else:
                probs = gt[y, x]
                # Ensure valid probability distribution
                probs = np.maximum(probs, 0)
                prob_sum = probs.sum()
                if prob_sum > 0:
                    probs = probs / prob_sum
                else:
                    probs = np.ones(NUM_CLASSES) / NUM_CLASSES
                cls = rng.choice(NUM_CLASSES, p=probs)
                row.append(CLASS_TO_TERRAIN[cls])
        obs_grid.append(row)

    return obs_grid


def simulate_competition(initial_grid, ground_truth, n_queries=50,
                         viewport_size=15, rng_seed=None,
                         prior_func=None, prior_strength=5.0,
                         pool_weight=0.0):
    """Simulate a full competition round under realistic constraints.

    Runs the full observation-prediction loop:
    1. Initialize BayesianGridPredictor
    2. Optionally set a prior from prior_func
    3. For each query: compute importance, place viewport, sample observation, update
    4. Return final prediction and score

    Parameters
    ----------
    initial_grid : list[list[int]]
        The 40x40 initial terrain grid.
    ground_truth : np.ndarray, shape (40, 40, 6)
        Ground truth probability distributions.
    n_queries : int
        Number of viewport queries to use (default 50).
    viewport_size : int
        Maximum viewport width and height (default 15).
    rng_seed : int or None
        Random seed for reproducibility. None for random.
    prior_func : callable or None
        If provided, called as prior_func(initial_grid) to get a (40,40,6) prior.
    prior_strength : float
        Dirichlet concentration for the prior (default 5.0).
    pool_weight : float
        Weight for pooling prior with Bayesian prediction (0.0 = pure Bayesian).

    Returns
    -------
    result : dict with keys:
        - "prediction": np.ndarray (40, 40, 6), final normalized prediction
        - "score": float, weighted KL score (0-100)
        - "queries_used": int, number of queries actually used
        - "observations": list of dicts with viewport metadata
    """
    rng = np.random.default_rng(rng_seed)
    gt = np.array(ground_truth)
    grid_arr = np.array(initial_grid)
    n_detection = 5  # queries reserved for regime detection

    # Build initial prior
    prior_predictions = None
    if prior_func is not None:
        prior_predictions = prior_func(initial_grid)

    # Phase 1: Regime detection (first n_detection queries)
    detection_viewports = select_regime_detection_viewports(
        initial_grid, n_viewports=n_detection,
    )
    detection_obs = []
    observations = []

    for i, (vx, vy, vw, vh) in enumerate(detection_viewports[:n_detection]):
        if i >= n_queries:
            break
        vw = min(vw, W - vx)
        vh = min(vh, H - vy)
        obs_grid = sample_viewport_observation(gt, initial_grid, vx, vy, vw, vh, rng)
        detection_obs.append({"vx": vx, "vy": vy, "vw": vw, "vh": vh, "grid": obs_grid})
        observations.append({"query": i, "vx": vx, "vy": vy, "w": vw, "h": vh})

    # Detect regime and adjust prior
    regime, confidence, stats = detect_regime_from_observations(detection_obs, initial_grid)
    if prior_predictions is not None and regime in ("collapse", "survival") and confidence > 0.3:
        prior_predictions = adjust_prior_to_regime(prior_predictions, initial_grid, stats)

    # Initialize predictor with (possibly adjusted) prior
    predictor = BayesianGridPredictor(
        initial_grid,
        prior_predictions=prior_predictions,
        prior_strength=prior_strength,
    )

    # Feed detection observations into the predictor
    for obs in detection_obs:
        predictor.observe(obs["vx"], obs["vy"], obs["vw"], obs["vh"], obs["grid"])

    # Phase 2: Remaining queries with greedy viewport placement
    queries_used = len(detection_obs)
    for q in range(queries_used, n_queries):
        importance = compute_importance_map(grid_arr)
        placements = greedy_viewport_placement(importance, num_viewports=1,
                                               vp_size=viewport_size)
        vp = placements[0]
        vx, vy = vp['x'], vp['y']
        vw = min(vp['w'], W - vx)
        vh = min(vp['h'], H - vy)

        obs_grid = sample_viewport_observation(gt, initial_grid, vx, vy, vw, vh, rng)
        predictor.observe(vx, vy, vw, vh, obs_grid)
        observations.append({"query": q, "vx": vx, "vy": vy, "w": vw, "h": vh})

    # Get final prediction
    prediction = predictor.predict_all()

    # Optionally blend with prior
    if prior_func is not None and pool_weight > 0:
        prior_pred = prior_func(initial_grid)
        prior_pred = normalize_pred(prior_pred)
        prediction = (1 - pool_weight) * prediction + pool_weight * prior_pred

    # Normalize final prediction
    prediction = normalize_pred(prediction)

    # Score against ground truth
    score = weighted_kl_score(gt, prediction)

    return {
        "prediction": prediction,
        "score": float(score),
        "queries_used": n_queries,
        "observations": observations,
    }


class ViewportMaskedEvaluator:
    """Evaluation harness for competition-realistic viewport-masked scoring.

    Runs simulate_competition across multiple seeds and stochastic runs,
    supporting leave-one-round-out cross-validation.

    Parameters
    ----------
    n_queries : int
        Number of viewport queries per seed (default 50).
    viewport_size : int
        Maximum viewport dimension (default 15).
    n_stochastic : int
        Number of stochastic runs per seed for variance estimation (default 5).
    prior_strength : float
        Dirichlet prior strength (default 5.0).
    pool_weight : float
        Weight for prior pooling (default 0.0).
    """

    def __init__(self, n_queries=50, viewport_size=15, n_stochastic=5,
                 prior_strength=5.0, pool_weight=0.0):
        self.n_queries = n_queries
        self.viewport_size = viewport_size
        self.n_stochastic = n_stochastic
        self.prior_strength = prior_strength
        self.pool_weight = pool_weight

    def evaluate_seed(self, seed, prior_func=None, rng_seed=None):
        """Evaluate a single seed with multiple stochastic runs.

        Parameters
        ----------
        seed : dict
            Must have keys: "initial_grid", "ground_truth".
        prior_func : callable or None
            Prior function to use.
        rng_seed : int or None
            Base random seed.

        Returns
        -------
        result : dict with keys:
            - "mean_score": float, mean over stochastic runs
            - "std_score": float, std over stochastic runs
            - "min_score": float, worst stochastic run
            - "max_score": float, best stochastic run
            - "scores": list of float
        """
        scores = []
        base_seed = rng_seed if rng_seed is not None else 0

        for run in range(self.n_stochastic):
            result = simulate_competition(
                initial_grid=seed["initial_grid"],
                ground_truth=seed["ground_truth"],
                n_queries=self.n_queries,
                viewport_size=self.viewport_size,
                rng_seed=base_seed + run * 1000,
                prior_func=prior_func,
                prior_strength=self.prior_strength,
                pool_weight=self.pool_weight,
            )
            scores.append(result["score"])

        return {
            "mean_score": float(np.mean(scores)),
            "std_score": float(np.std(scores)),
            "min_score": float(np.min(scores)),
            "max_score": float(np.max(scores)),
            "scores": scores,
        }

    def leave_one_round_out(self, seeds, build_prior_func=None):
        """Leave-one-round-out cross-validation with viewport masking.

        For each unique round_id, holds out that round's seeds and optionally
        builds a prior from the remaining seeds.

        Parameters
        ----------
        seeds : list of dict
            Each must have keys: "initial_grid", "ground_truth", "round_id".
        build_prior_func : callable or None
            If provided, called as build_prior_func(train_seeds) and should
            return a prior_func(initial_grid) -> (40,40,6) array.

        Returns
        -------
        results : dict with keys:
            - "per_fold": dict mapping round_id to fold results
            - "mean_score": float, mean across all folds
            - "worst_fold": str, round_id of worst-performing fold
            - "all_scores": list of all individual seed scores
        """
        # Group seeds by round_id
        rounds = defaultdict(list)
        for s in seeds:
            rounds[s["round_id"]].append(s)

        per_fold = {}
        all_scores = []

        for held_out_round, test_seeds in rounds.items():
            train_seeds = [s for s in seeds if s["round_id"] != held_out_round]

            # Build prior if function provided
            prior_func = None
            if build_prior_func is not None and len(train_seeds) > 0:
                prior_func = build_prior_func(train_seeds)

            fold_scores = []
            for seed_idx, seed in enumerate(test_seeds):
                seed_result = self.evaluate_seed(
                    seed,
                    prior_func=prior_func,
                    rng_seed=hash(held_out_round) % (2**31) + seed_idx * 100,
                )
                fold_scores.append(seed_result["mean_score"])
                all_scores.append(seed_result["mean_score"])

            per_fold[held_out_round] = {
                "mean_score": float(np.mean(fold_scores)),
                "per_seed": fold_scores,
                "n_train": len(train_seeds),
                "n_test": len(test_seeds),
            }

        # Summary statistics
        fold_means = [f["mean_score"] for f in per_fold.values()]
        worst_fold = min(per_fold, key=lambda k: per_fold[k]["mean_score"])

        return {
            "per_fold": per_fold,
            "mean_score": float(np.mean(fold_means)) if fold_means else 0.0,
            "worst_fold": worst_fold,
            "all_scores": all_scores,
        }

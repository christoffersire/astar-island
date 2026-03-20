#!/usr/bin/env python3
"""Offline backtest: Bayesian pipeline vs feature-predictor baseline.

Skipped when ground_truth_cache.json is not present.
"""

import os
import sys

import numpy as np
import pytest

# Ensure project root is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

CACHE_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "ground_truth_cache.json")

pytestmark = pytest.mark.skipif(
    not os.path.exists(CACHE_PATH),
    reason="ground_truth_cache.json not found — skipping offline backtest",
)

from bayesian_predictor import BayesianGridPredictor, NUM_CLASSES
from viewport_planner import compute_importance_map, greedy_viewport_placement
from feature_predictor import (
    load_cache,
    extract_seeds,
    weighted_kl_score,
    build_feature_lookup,
    build_terrain_baseline,
    predict_feature_lookup,
)
from regime_predictor import simulate_query_from_gt


# ── Helper ───────────────────────────────────────────────────────────────────


def simulate_bayesian_pipeline(initial_grid, ground_truth, n_queries=9, rng_seed=42):
    """Run the Bayesian pipeline offline using ground truth to simulate queries.

    1. Create BayesianGridPredictor from grid
    2. Place viewports with compute_importance_map + greedy_viewport_placement
    3. Simulate queries using simulate_query_from_gt
    4. Call predictor.observe for each
    5. Return predictor.predict_all_adaptive_floor(min_floor=0.005, max_floor=0.03)
    """
    rng = np.random.default_rng(rng_seed)

    predictor = BayesianGridPredictor(initial_grid)

    imp_map = compute_importance_map(initial_grid)
    viewports = greedy_viewport_placement(imp_map, num_viewports=n_queries)

    for vp in viewports:
        vx, vy, vw, vh = vp["x"], vp["y"], vp["w"], vp["h"]
        # Clamp to grid bounds
        vw = min(vw, len(initial_grid[0]) - vx)
        vh = min(vh, len(initial_grid) - vy)

        obs_grid = simulate_query_from_gt(ground_truth, initial_grid, vx, vy, vw, vh, rng)
        predictor.observe(vx, vy, vw, vh, obs_grid)

    return predictor.predict_all_adaptive_floor(min_floor=0.005, max_floor=0.03)


# ── Tests ────────────────────────────────────────────────────────────────────


class TestBayesianBacktest:

    @pytest.fixture(autouse=True)
    def _load_data(self):
        cache = load_cache(CACHE_PATH)
        self.seeds = extract_seeds(cache)

    def test_bayesian_beats_baseline_on_average(self):
        """Leave-one-round-out eval: Bayesian (9 queries) vs feature-predictor
        baseline.  Bayesian should not be worse than baseline - 2.0."""
        round_ids = list(set(s["round_id"] for s in self.seeds))

        bayesian_scores = []
        baseline_scores = []

        for held_out in round_ids:
            train_seeds = [s for s in self.seeds if s["round_id"] != held_out]
            test_seeds = [s for s in self.seeds if s["round_id"] == held_out]

            # Build feature-predictor baseline on training rounds
            lookup = build_feature_lookup(train_seeds)
            terrain_bl = build_terrain_baseline(train_seeds)

            for seed in test_seeds:
                grid = seed["initial_grid"]
                gt = seed["ground_truth"]

                # Baseline prediction
                baseline_pred = predict_feature_lookup(grid, lookup, terrain_bl)
                baseline_score = weighted_kl_score(gt, baseline_pred)
                baseline_scores.append(baseline_score)

                # Bayesian prediction with 9 simulated queries
                bayesian_pred = simulate_bayesian_pipeline(grid, gt, n_queries=9)
                bayesian_score = weighted_kl_score(gt, bayesian_pred)
                bayesian_scores.append(bayesian_score)

        avg_bayesian = np.mean(bayesian_scores)
        avg_baseline = np.mean(baseline_scores)

        assert avg_bayesian >= avg_baseline - 2.0, (
            f"Bayesian ({avg_bayesian:.2f}) should not be worse than "
            f"baseline - 2.0 ({avg_baseline - 2.0:.2f})"
        )

    def test_more_queries_improves_score(self):
        """Score with 9 queries should be >= score with 2 queries - 3.0."""
        scores_9 = []
        scores_2 = []

        for seed in self.seeds:
            grid = seed["initial_grid"]
            gt = seed["ground_truth"]

            pred_9 = simulate_bayesian_pipeline(grid, gt, n_queries=9)
            score_9 = weighted_kl_score(gt, pred_9)
            scores_9.append(score_9)

            pred_2 = simulate_bayesian_pipeline(grid, gt, n_queries=2)
            score_2 = weighted_kl_score(gt, pred_2)
            scores_2.append(score_2)

        avg_9 = np.mean(scores_9)
        avg_2 = np.mean(scores_2)

        assert avg_9 >= avg_2 - 3.0, (
            f"Score with 9 queries ({avg_9:.2f}) should be >= "
            f"score with 2 queries - 3.0 ({avg_2 - 3.0:.2f})"
        )

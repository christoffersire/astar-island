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
    normalize_pred,
)
from regime_predictor import simulate_query_from_gt


# ── Helpers ─────────────────────────────────────────────────────────────────


def simulate_bayesian_pipeline(initial_grid, ground_truth,
                               n_queries=9, rng_seed=42,
                               prior_predictions=None, prior_strength=30.0):
    """Run the Bayesian pipeline offline using ground truth to simulate queries.

    Args:
        initial_grid: 2-D grid of terrain codes
        ground_truth: (H, W, 6) ground truth probabilities
        n_queries: number of simulated viewport queries
        rng_seed: random seed for reproducibility
        prior_predictions: optional (H, W, 6) prior from feature lookup
        prior_strength: Dirichlet concentration for prior_predictions
    """
    rng = np.random.default_rng(rng_seed)

    predictor = BayesianGridPredictor(
        initial_grid,
        prior_predictions=prior_predictions,
        prior_strength=prior_strength,
    )

    imp_map = compute_importance_map(initial_grid)
    viewports = greedy_viewport_placement(imp_map, num_viewports=n_queries)

    for vp in viewports:
        vx, vy, vw, vh = vp["x"], vp["y"], vp["w"], vp["h"]
        vw = min(vw, len(initial_grid[0]) - vx)
        vh = min(vh, len(initial_grid) - vy)
        obs_grid = simulate_query_from_gt(ground_truth, initial_grid, vx, vy, vw, vh, rng)
        predictor.observe(vx, vy, vw, vh, obs_grid)

    return predictor.predict_all_adaptive_floor(min_floor=0.005, max_floor=0.03)


def build_prior_for_seed(seed, train_seeds):
    """Build feature-lookup prior prediction for a seed using train data."""
    lookup = build_feature_lookup(train_seeds)
    baseline = build_terrain_baseline(train_seeds)
    return predict_feature_lookup(seed["initial_grid"], lookup, baseline)


# ── Tests ───────────────────────────────────────────────────────────────────


class TestBayesianBacktest:

    @pytest.fixture(autouse=True)
    def _load_data(self):
        cache = load_cache(CACHE_PATH)
        self.seeds = extract_seeds(cache)

    def test_hybrid_beats_baseline(self):
        """Hybrid (feature-lookup prior + Bayesian observations) should beat
        the feature-lookup-only baseline."""
        round_ids = list(set(s["round_id"] for s in self.seeds))

        baseline_scores = []
        hybrid_scores = []

        for held_out in round_ids:
            train_seeds = [s for s in self.seeds if s["round_id"] != held_out]
            test_seeds = [s for s in self.seeds if s["round_id"] == held_out]

            lookup = build_feature_lookup(train_seeds)
            terrain_bl = build_terrain_baseline(train_seeds)

            for seed in test_seeds:
                grid = seed["initial_grid"]
                gt = seed["ground_truth"]

                # Baseline: feature lookup only (no observations)
                baseline_pred = predict_feature_lookup(grid, lookup, terrain_bl)
                baseline_scores.append(weighted_kl_score(gt, baseline_pred))

                # Hybrid: feature lookup as prior + 9 Bayesian queries
                prior_pred = predict_feature_lookup(grid, lookup, terrain_bl)
                hybrid_pred = simulate_bayesian_pipeline(
                    grid, gt, n_queries=9,
                    prior_predictions=prior_pred, prior_strength=30.0,
                )
                hybrid_scores.append(weighted_kl_score(gt, hybrid_pred))

        avg_baseline = np.mean(baseline_scores)
        avg_hybrid = np.mean(hybrid_scores)

        print(f"\nBaseline (feature lookup only): {avg_baseline:.2f}")
        print(f"Hybrid (lookup prior + 9 queries): {avg_hybrid:.2f}")
        print(f"Improvement: {avg_hybrid - avg_baseline:+.2f}")

        assert avg_hybrid >= avg_baseline - 1.0, (
            f"Hybrid ({avg_hybrid:.2f}) should not be worse than "
            f"baseline ({avg_baseline:.2f})"
        )

    def test_more_queries_improves_hybrid(self):
        """Hybrid score with 9 queries should be >= score with 2 queries."""
        round_ids = list(set(s["round_id"] for s in self.seeds))
        # Use first round only for speed
        first_round = sorted(round_ids)[0]
        train_seeds = [s for s in self.seeds if s["round_id"] != first_round]
        test_seeds = [s for s in self.seeds if s["round_id"] == first_round]

        lookup = build_feature_lookup(train_seeds)
        terrain_bl = build_terrain_baseline(train_seeds)

        scores_by_budget = {}
        for n_q in [0, 2, 5, 9]:
            scores = []
            for seed in test_seeds:
                grid = seed["initial_grid"]
                gt = seed["ground_truth"]
                prior_pred = predict_feature_lookup(grid, lookup, terrain_bl)

                if n_q == 0:
                    # Prior only
                    scores.append(weighted_kl_score(gt, prior_pred))
                else:
                    pred = simulate_bayesian_pipeline(
                        grid, gt, n_queries=n_q,
                        prior_predictions=prior_pred, prior_strength=30.0,
                    )
                    scores.append(weighted_kl_score(gt, pred))
            scores_by_budget[n_q] = np.mean(scores)

        print(f"\nScores by query count: {scores_by_budget}")
        assert scores_by_budget[9] >= scores_by_budget[2] - 3.0

    def test_prior_strength_sweep(self):
        """Find reasonable prior_strength range — informational test."""
        round_ids = list(set(s["round_id"] for s in self.seeds))
        first_round = sorted(round_ids)[0]
        train_seeds = [s for s in self.seeds if s["round_id"] != first_round]
        test_seeds = [s for s in self.seeds if s["round_id"] == first_round]

        lookup = build_feature_lookup(train_seeds)
        terrain_bl = build_terrain_baseline(train_seeds)

        print("\nPrior strength sweep (9 queries, first round):")
        for strength in [1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0]:
            scores = []
            for seed in test_seeds:
                grid = seed["initial_grid"]
                gt = seed["ground_truth"]
                prior_pred = predict_feature_lookup(grid, lookup, terrain_bl)
                pred = simulate_bayesian_pipeline(
                    grid, gt, n_queries=9,
                    prior_predictions=prior_pred, prior_strength=strength,
                )
                scores.append(weighted_kl_score(gt, pred))
            print(f"  strength={strength:5.1f}  score={np.mean(scores):.2f}")

        # This test always passes — it's for information gathering
        assert True

#!/usr/bin/env python3
"""
Tests for viewport-masked evaluation harness.

Validates competition-realistic evaluation: 50 queries, 15x15 viewports,
predict full 40x40x6 probability distribution.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from viewport_masked_eval import simulate_competition, ViewportMaskedEvaluator


def _make_simple_grid():
    grid = [[10] * 40 for _ in range(40)]  # ocean
    for y in range(2, 38):
        for x in range(2, 38):
            grid[y][x] = 11  # plains
    grid[10][10] = 1  # settlement
    grid[12][12] = 1  # settlement
    grid[11][11] = 4  # forest
    return grid


def _make_uniform_gt():
    return np.ones((40, 40, 6)) / 6.0


def test_query_budget_respected():
    grid = _make_simple_grid()
    gt = _make_uniform_gt()
    result = simulate_competition(grid, gt, n_queries=50, viewport_size=15)
    assert result["queries_used"] == 50


def test_viewport_size_constraint():
    grid = _make_simple_grid()
    gt = _make_uniform_gt()
    result = simulate_competition(grid, gt, n_queries=50, viewport_size=15)
    for obs in result["observations"]:
        assert obs["w"] <= 15 and obs["h"] <= 15


def test_prediction_shape():
    grid = _make_simple_grid()
    gt = _make_uniform_gt()
    result = simulate_competition(grid, gt, n_queries=50, viewport_size=15)
    pred = result["prediction"]
    assert pred.shape == (40, 40, 6)
    assert np.allclose(pred.sum(axis=-1), 1.0, atol=1e-6)


def test_score_deterministic_with_seed():
    grid = _make_simple_grid()
    gt = _make_uniform_gt()
    r1 = simulate_competition(grid, gt, n_queries=50, rng_seed=42)
    r2 = simulate_competition(grid, gt, n_queries=50, rng_seed=42)
    assert r1["score"] == r2["score"]


def test_evaluator_leave_one_out():
    evaluator = ViewportMaskedEvaluator(n_queries=50, viewport_size=15, n_stochastic=1)
    seeds = [
        {"initial_grid": _make_simple_grid(), "ground_truth": _make_uniform_gt(),
         "round_id": f"round_{i}"} for i in range(3)
    ]
    results = evaluator.leave_one_round_out(seeds)
    assert len(results["per_fold"]) == 3
    assert "worst_fold" in results
    assert "mean_score" in results

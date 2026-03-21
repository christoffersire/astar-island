"""Tests for adaptive_planner.py — viewport selection."""
import numpy as np
import pytest
from shared_types import Scenario, NUM_CLASSES, OCEAN, SETTLEMENT, FOREST, MOUNTAIN, PLAINS
from adaptive_planner import AdaptiveViewportPlanner


def _uniform_scenario(name, h=10, w=10):
    pred = np.ones((h, w, NUM_CLASSES)) / NUM_CLASSES
    unc = np.ones((h, w))
    return Scenario(name=name, source="test", prediction=pred, uncertainty=unc, fingerprint={})


def _make_grid(h=10, w=10):
    grid = [[PLAINS] * w for _ in range(h)]
    for i in range(h):
        grid[i][0] = OCEAN; grid[i][-1] = OCEAN
    for j in range(w):
        grid[0][j] = OCEAN; grid[-1][j] = OCEAN
    grid[4][4] = SETTLEMENT; grid[4][5] = SETTLEMENT
    grid[5][4] = SETTLEMENT; grid[5][5] = SETTLEMENT
    return grid


def test_calibration_returns_valid_viewport():
    grid = _make_grid()
    planner = AdaptiveViewportPlanner(grid, vp_size=5)
    s1 = _uniform_scenario("s1", 10, 10)
    s1.prediction[4, 4, 1] = 0.9; s1.prediction[4, 4] /= s1.prediction[4, 4].sum()
    s2 = _uniform_scenario("s2", 10, 10)
    s2.prediction[4, 4, 3] = 0.9; s2.prediction[4, 4] /= s2.prediction[4, 4].sum()
    weights = np.array([0.5, 0.5])
    observed = np.zeros((10, 10), dtype=bool)
    vx, vy, vw, vh = planner.plan_calibration_viewport([s1, s2], weights, observed)
    assert 0 <= vx <= 10 - vw
    assert 0 <= vy <= 10 - vh
    assert vw > 0 and vh > 0


def test_calibration_targets_disagreement():
    grid = _make_grid()
    planner = AdaptiveViewportPlanner(grid, vp_size=3)
    s1 = _uniform_scenario("s1", 10, 10)
    s2 = _uniform_scenario("s2", 10, 10)
    s1.prediction[5, 5] = np.array([0.0, 0.9, 0.0, 0.0, 0.1, 0.0])
    s2.prediction[5, 5] = np.array([0.0, 0.0, 0.0, 0.9, 0.1, 0.0])
    weights = np.array([0.5, 0.5])
    observed = np.zeros((10, 10), dtype=bool)
    vx, vy, vw, vh = planner.plan_calibration_viewport([s1, s2], weights, observed)
    assert vx <= 5 < vx + vw
    assert vy <= 5 < vy + vh


def test_correction_avoids_observed():
    grid = _make_grid()
    planner = AdaptiveViewportPlanner(grid, vp_size=3)
    pred = np.ones((10, 10, NUM_CLASSES)) / NUM_CLASSES
    observed = np.zeros((10, 10), dtype=bool)
    observed[4:7, 4:7] = True
    vx, vy, vw, vh = planner.plan_correction_viewport(pred, observed)
    overlap = 0
    for dy in range(vh):
        for dx in range(vw):
            if observed[vy + dy, vx + dx]:
                overlap += 1
    assert overlap < vw * vh * 0.8


def test_correction_targets_high_entropy():
    grid = _make_grid()
    planner = AdaptiveViewportPlanner(grid, vp_size=3)
    pred = np.zeros((10, 10, NUM_CLASSES))
    pred[:, :, 0] = 0.95; pred[:, :, 1] = 0.01; pred[:, :, 2] = 0.01
    pred[:, :, 3] = 0.01; pred[:, :, 4] = 0.01; pred[:, :, 5] = 0.01
    pred[7, 7] = np.ones(NUM_CLASSES) / NUM_CLASSES
    observed = np.zeros((10, 10), dtype=bool)
    vx, vy, vw, vh = planner.plan_correction_viewport(pred, observed)
    assert vx <= 7 < vx + vw
    assert vy <= 7 < vy + vh

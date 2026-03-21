"""Tests for pipeline_v7.py — v7 orchestrator integration tests."""
import numpy as np
import pytest

from shared_types import (
    Scenario, Observation, NUM_CLASSES,
    OCEAN, SETTLEMENT, FOREST, PLAINS, RUIN,
)
from scenario_scorer import ScenarioScorer
from adaptive_planner import AdaptiveViewportPlanner
from ensemble_blender import blend_and_finalize


def _make_grid():
    """10x10 grid with ocean border, settlements and forests inside."""
    grid = [[PLAINS] * 10 for _ in range(10)]
    for i in range(10):
        grid[i][0] = OCEAN
        grid[i][-1] = OCEAN
        grid[0][i] = OCEAN
        grid[-1][i] = OCEAN
    grid[3][3] = SETTLEMENT
    grid[3][4] = SETTLEMENT
    grid[4][3] = FOREST
    grid[4][4] = FOREST
    return grid


def _make_survival_scenario(h=10, w=10):
    pred = np.ones((h, w, NUM_CLASSES)) / NUM_CLASSES
    pred[3, 3] = [0.05, 0.8, 0.05, 0.02, 0.05, 0.03]
    pred[3, 4] = [0.05, 0.8, 0.05, 0.02, 0.05, 0.03]
    unc = np.ones((h, w)) * 0.5
    return Scenario(name="survival", source="test", prediction=pred,
                    uncertainty=unc, fingerprint={"survival_rate": 0.8})


def _make_collapse_scenario(h=10, w=10):
    pred = np.ones((h, w, NUM_CLASSES)) / NUM_CLASSES
    pred[3, 3] = [0.1, 0.02, 0.01, 0.8, 0.05, 0.02]
    pred[3, 4] = [0.1, 0.02, 0.01, 0.8, 0.05, 0.02]
    unc = np.ones((h, w)) * 0.5
    return Scenario(name="collapse", source="test", prediction=pred,
                    uncertainty=unc, fingerprint={"survival_rate": 0.02})


def test_end_to_end_survival_detection():
    """Full pipeline: two scenarios, observe survival, correct prediction."""
    grid = _make_grid()
    s_surv = _make_survival_scenario()
    s_coll = _make_collapse_scenario()
    scenarios = [s_surv, s_coll]

    # Score against survival observation
    scorer = ScenarioScorer(scenarios)
    obs = Observation(vx=3, vy=3, vw=2, vh=1,
                      grid=[[SETTLEMENT, SETTLEMENT]])
    scorer.update(obs, grid)

    weights = scorer.get_weights()
    assert weights[0] > 0.8  # survival dominates

    # Blend and finalize
    pred = blend_and_finalize(scenarios, weights, [obs], grid)
    assert pred.shape == (10, 10, NUM_CLASSES)
    np.testing.assert_allclose(pred.sum(axis=-1), 1.0, atol=1e-6)
    # Observed settlement should have boosted probability (Bayesian update,
    # not hard one-hot since observations are stochastic samples)
    assert pred[3, 3, 1] > 0.5


def test_end_to_end_collapse_detection():
    grid = _make_grid()
    s_surv = _make_survival_scenario()
    s_coll = _make_collapse_scenario()
    scenarios = [s_surv, s_coll]

    scorer = ScenarioScorer(scenarios)
    obs = Observation(vx=3, vy=3, vw=2, vh=1,
                      grid=[[RUIN, RUIN]])
    scorer.update(obs, grid)

    weights = scorer.get_weights()
    assert weights[1] > 0.8  # collapse dominates


def test_planner_scorer_interaction():
    """Planner should target disagreement areas."""
    grid = _make_grid()
    s_surv = _make_survival_scenario()
    s_coll = _make_collapse_scenario()

    planner = AdaptiveViewportPlanner(grid, vp_size=3)
    weights = np.array([0.5, 0.5])
    observed = np.zeros((10, 10), dtype=bool)

    vx, vy, vw, vh = planner.plan_calibration_viewport(
        [s_surv, s_coll], weights, observed)

    # Should target the settlement area where scenarios disagree
    assert vx <= 4 and vy <= 4  # covers the (3,3)-(4,4) area

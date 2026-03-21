"""Tests for scenario_scorer.py — Bayesian scenario scoring."""
import numpy as np
import pytest
from shared_types import Scenario, Observation, NUM_CLASSES, OCEAN, SETTLEMENT, FOREST, MOUNTAIN
from scenario_scorer import ScenarioScorer


def _make_scenario(name, pred_value_at_cell, h=5, w=5, prior_weight=1.0):
    pred = np.ones((h, w, NUM_CLASSES)) / NUM_CLASSES
    pred[2, 2] = pred_value_at_cell
    unc = np.zeros((h, w))
    return Scenario(name=name, source="test", prediction=pred,
                    uncertainty=unc, fingerprint={}, prior_weight=prior_weight)


@pytest.fixture
def two_scenarios():
    pred_a = np.zeros(NUM_CLASSES); pred_a[1] = 0.9; pred_a[0] = 0.1
    pred_b = np.zeros(NUM_CLASSES); pred_b[3] = 0.9; pred_b[0] = 0.1
    return _make_scenario("A", pred_a), _make_scenario("B", pred_b)


@pytest.fixture
def settlement_grid():
    return [
        [OCEAN]*5,
        [OCEAN, FOREST, FOREST, FOREST, OCEAN],
        [OCEAN, FOREST, SETTLEMENT, FOREST, OCEAN],
        [OCEAN, FOREST, FOREST, FOREST, OCEAN],
        [OCEAN]*5,
    ]


def test_equal_prior_weights(two_scenarios, settlement_grid):
    scorer = ScenarioScorer(list(two_scenarios))
    w = scorer.get_weights()
    assert len(w) == 2
    assert abs(w[0] - w[1]) < 1e-6


def test_observation_shifts_weights(two_scenarios, settlement_grid):
    scorer = ScenarioScorer(list(two_scenarios))
    obs = Observation(vx=2, vy=2, vw=1, vh=1, grid=[[SETTLEMENT]])
    scorer.update(obs, settlement_grid)
    w = scorer.get_weights()
    assert w[0] > w[1]
    assert w[0] > 0.8


def test_effective_count_single_dominant(two_scenarios, settlement_grid):
    scorer = ScenarioScorer(list(two_scenarios))
    obs = Observation(vx=2, vy=2, vw=1, vh=1, grid=[[SETTLEMENT]])
    scorer.update(obs, settlement_grid)
    assert scorer.effective_count() < 2.0


def test_effective_count_equal():
    pred = np.ones((5, 5, NUM_CLASSES)) / NUM_CLASSES
    unc = np.zeros((5, 5))
    scenarios = [Scenario(name=f"s{i}", source="test", prediction=pred.copy(),
                          uncertainty=unc, fingerprint={}) for i in range(4)]
    scorer = ScenarioScorer(scenarios)
    assert abs(scorer.effective_count() - 4.0) < 0.1


def test_prior_weight_affects_posterior(settlement_grid):
    pred = np.ones((5, 5, NUM_CLASSES)) / NUM_CLASSES
    unc = np.zeros((5, 5))
    s1 = Scenario(name="heavy", source="test", prediction=pred.copy(),
                  uncertainty=unc, fingerprint={}, prior_weight=2.0)
    s2 = Scenario(name="light", source="test", prediction=pred.copy(),
                  uncertainty=unc, fingerprint={}, prior_weight=1.0)
    scorer = ScenarioScorer([s1, s2])
    w = scorer.get_weights()
    assert w[0] > w[1]


def test_best_scenario(two_scenarios, settlement_grid):
    scorer = ScenarioScorer(list(two_scenarios))
    obs = Observation(vx=2, vy=2, vw=1, vh=1, grid=[[SETTLEMENT]])
    scorer.update(obs, settlement_grid)
    idx, weight = scorer.best_scenario()
    assert idx == 0
    assert weight > 0.8


def test_static_cells_ignored(two_scenarios, settlement_grid):
    scorer = ScenarioScorer(list(two_scenarios))
    obs = Observation(vx=0, vy=0, vw=1, vh=1, grid=[[OCEAN]])
    scorer.update(obs, settlement_grid)
    w = scorer.get_weights()
    assert abs(w[0] - w[1]) < 1e-6


def test_temperature_scaling(two_scenarios, settlement_grid):
    scorer_soft = ScenarioScorer(list(two_scenarios), tau=5.0)
    scorer_sharp = ScenarioScorer(list(two_scenarios), tau=0.2)
    obs = Observation(vx=2, vy=2, vw=1, vh=1, grid=[[SETTLEMENT]])
    scorer_soft.update(obs, settlement_grid)
    scorer_sharp.update(obs, settlement_grid)
    assert scorer_sharp.get_weights()[0] > scorer_soft.get_weights()[0]

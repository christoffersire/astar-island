"""Tests for ensemble_blender.py — prediction blending and finalization."""
import numpy as np
import pytest
from shared_types import (
    Scenario, Observation, NUM_CLASSES,
    OCEAN, SETTLEMENT, FOREST, RUIN, MOUNTAIN, PLAINS, TERRAIN_TO_CLASS,
)
from ensemble_blender import (
    blend_scenarios, apply_observations,
    compute_observed_regime_stats, blend_and_finalize,
)


def _make_scenario(name, pred):
    unc = np.zeros(pred.shape[:2])
    return Scenario(name=name, source="test", prediction=pred, uncertainty=unc, fingerprint={})


def test_blend_single_scenario():
    pred = np.random.dirichlet(np.ones(NUM_CLASSES), size=(5, 5))
    s = _make_scenario("only", pred)
    result = blend_scenarios([s], np.array([1.0]))
    np.testing.assert_allclose(result, pred)


def test_blend_equal_weights():
    pred_a = np.zeros((5, 5, NUM_CLASSES)); pred_a[:, :, 1] = 1.0
    pred_b = np.zeros((5, 5, NUM_CLASSES)); pred_b[:, :, 3] = 1.0
    sa = _make_scenario("a", pred_a); sb = _make_scenario("b", pred_b)
    result = blend_scenarios([sa, sb], np.array([0.5, 0.5]))
    assert abs(result[0, 0, 1] - 0.5) < 1e-6
    assert abs(result[0, 0, 3] - 0.5) < 1e-6


def test_blend_sums_to_one():
    preds = [np.random.dirichlet(np.ones(NUM_CLASSES), size=(5, 5)) for _ in range(3)]
    scenarios = [_make_scenario(f"s{i}", p) for i, p in enumerate(preds)]
    result = blend_scenarios(scenarios, np.array([0.5, 0.3, 0.2]))
    np.testing.assert_allclose(result.sum(axis=-1), 1.0, atol=1e-6)


def test_apply_observations_bayesian_update():
    """Observations should shift predictions toward observed class via Bayesian
    update, NOT pin them to one-hot (observations are stochastic samples)."""
    pred = np.ones((5, 5, NUM_CLASSES)) / NUM_CLASSES
    grid = [[PLAINS] * 5 for _ in range(5)]
    obs = Observation(vx=1, vy=1, vw=2, vh=2,
                      grid=[[SETTLEMENT, FOREST], [RUIN, SETTLEMENT]])
    result = apply_observations(pred, [obs], initial_grid=grid)
    # Observed class should have highest probability but NOT be 1.0
    assert result[1, 1, TERRAIN_TO_CLASS[SETTLEMENT]] > 1.0 / NUM_CLASSES
    assert result[1, 1, TERRAIN_TO_CLASS[SETTLEMENT]] < 1.0
    assert result[1, 2, TERRAIN_TO_CLASS[FOREST]] > 1.0 / NUM_CLASSES
    assert result[2, 1, TERRAIN_TO_CLASS[RUIN]] > 1.0 / NUM_CLASSES
    # Unobserved cell should be unchanged
    assert abs(result[0, 0, 0] - 1.0 / NUM_CLASSES) < 1e-6


def test_apply_observations_static_cells_pinned():
    """Static cells (ocean, mountain) should be pinned to one-hot since
    their observations are deterministic."""
    pred = np.ones((5, 5, NUM_CLASSES)) / NUM_CLASSES
    grid = [[OCEAN, MOUNTAIN, PLAINS, PLAINS, PLAINS]] * 5
    obs = Observation(vx=0, vy=0, vw=2, vh=1,
                      grid=[[OCEAN, MOUNTAIN]])
    result = apply_observations(pred, [obs], initial_grid=grid)
    assert result[0, 0, TERRAIN_TO_CLASS[OCEAN]] == 1.0
    assert result[0, 1, TERRAIN_TO_CLASS[MOUNTAIN]] == 1.0


def test_compute_regime_stats():
    grid = [
        [OCEAN, SETTLEMENT, SETTLEMENT, OCEAN, OCEAN],
        [OCEAN, SETTLEMENT, SETTLEMENT, OCEAN, OCEAN],
        [OCEAN]*5, [OCEAN]*5, [OCEAN]*5,
    ]
    obs = Observation(vx=1, vy=0, vw=2, vh=2,
                      grid=[[SETTLEMENT, RUIN], [RUIN, SETTLEMENT]], seed_index=0)
    stats = compute_observed_regime_stats({0: [obs]}, grid)
    assert abs(stats["survival_rate"] - 0.5) < 1e-6


def test_blend_and_finalize_produces_valid():
    pred = np.random.dirichlet(np.ones(NUM_CLASSES), size=(5, 5))
    s = _make_scenario("s", pred)
    grid = [[PLAINS] * 5 for _ in range(5)]
    result = blend_and_finalize([s], np.array([1.0]), [], grid)
    np.testing.assert_allclose(result.sum(axis=-1), 1.0, atol=1e-6)
    assert result.min() >= 0.004


def test_blend_and_finalize_with_observations():
    pred = np.ones((5, 5, NUM_CLASSES)) / NUM_CLASSES
    s = _make_scenario("s", pred)
    grid = [[PLAINS] * 5 for _ in range(5)]
    obs = Observation(vx=2, vy=2, vw=1, vh=1, grid=[[SETTLEMENT]])
    result = blend_and_finalize([s], np.array([1.0]), [obs], grid)
    # Observed settlement class should be boosted above uniform but not to 1.0
    assert result[2, 2, 1] > 1.0 / NUM_CLASSES

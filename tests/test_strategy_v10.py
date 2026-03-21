# tests/test_strategy_v10.py
"""Tests for V10Strategy: class-aware floors + cross-seed pooling + 2D kernel."""
import numpy as np
import sys
import os
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.types import H, W, NUM_CLASSES, PredictionResult, OCEAN, SETTLEMENT, MOUNTAIN, PLAINS
from components.regime_estimator import RegimeEstimate


def _make_mock_query_fn():
    def query_fn(round_id, seed_index, vx, vy, vw, vh):
        grid = [[11] * vw for _ in range(vh)]
        if vh > 0 and vw > 0:
            grid[0][0] = 1
        return {"grid": grid}
    return query_fn


def _mock_regime_estimate(survival_rate=0.35, confidence=0.7):
    return RegimeEstimate(
        survival_rate=survival_rate,
        confidence=confidence,
        feature_contributions={"n_ports": -0.1},
        method="map_prior",
    )


def _patched_estimator():
    mock_estimator = MagicMock()
    mock_estimator.estimate_from_map.return_value = _mock_regime_estimate(0.35, 0.7)
    mock_estimator.refine_from_observations.return_value = _mock_regime_estimate(0.38, 0.8)
    return mock_estimator


def _run_v10_predict(strategy, initial_states, budget=50):
    """Helper to run V10 predict with mocked ContinuousRegimeEstimator."""
    mock_estimator = _patched_estimator()
    with patch(
        "strategies.v10_validated.ContinuousRegimeEstimator",
        return_value=mock_estimator,
    ):
        return strategy.predict("test", initial_states, _make_mock_query_fn(), budget)


def test_v10_returns_prediction_result():
    from strategies.v10_validated import V10Strategy
    strategy = V10Strategy(
        regime_dims=1,
        cache_path="nonexistent/cache.json",
        replay_dir="nonexistent/replays",
    )
    initial_states = [{"grid": [[OCEAN] * W for _ in range(H)]} for _ in range(5)]
    for state in initial_states:
        state["grid"][5][5] = SETTLEMENT
        state["grid"][6][6] = SETTLEMENT
    result = _run_v10_predict(strategy, initial_states, 50)
    assert isinstance(result, PredictionResult)
    assert len(result.predictions) == 5
    for pred in result.predictions:
        assert pred.shape == (H, W, NUM_CLASSES)
        np.testing.assert_allclose(pred.sum(axis=-1), 1.0, atol=0.02)


def test_v10_has_zero_mountain_floor():
    from strategies.v10_validated import V10Strategy
    strategy = V10Strategy(
        regime_dims=1,
        cache_path="nonexistent/cache.json",
        replay_dir="nonexistent/replays",
    )
    initial_states = [{"grid": [[11] * W for _ in range(H)]} for _ in range(5)]
    for state in initial_states:
        state["grid"][5][5] = SETTLEMENT
    result = _run_v10_predict(strategy, initial_states, 50)
    for pred in result.predictions:
        assert pred[:, :, 5].max() == 0.0


def test_v10_metadata_contains_markov_weight():
    from strategies.v10_validated import V10Strategy
    strategy = V10Strategy(
        regime_dims=1,
        cache_path="nonexistent/cache.json",
        replay_dir="nonexistent/replays",
    )
    initial_states = [{"grid": [[OCEAN] * W for _ in range(H)]} for _ in range(5)]
    for state in initial_states:
        state["grid"][5][5] = SETTLEMENT
    result = _run_v10_predict(strategy, initial_states, 50)
    assert "markov_weight" in result.metadata
    assert isinstance(result.metadata["markov_weight"], float)


def test_v10_2d_kernel_weights():
    from strategies.v10_validated import V10Strategy
    est = (0.30, -0.20)
    train = {"round_a": (0.30, -0.20), "round_b": (0.30, -0.35)}
    weights = V10Strategy._compute_2d_regime_weights(est, train, (0.10, 0.05))
    assert weights["round_a"] > weights["round_b"]


def test_v10_markov_weight_varies_with_confidence():
    from strategies.v10_validated import V10Strategy
    s = V10Strategy(markov_base=0.15, markov_uncertainty_bonus=0.20, regime_dims=1)
    assert s._compute_markov_weight(0.3) > s._compute_markov_weight(0.9)


def test_v10_backward_compat_with_v9_params():
    from strategies.v10_validated import V10Strategy
    strategy = V10Strategy(
        regime_dims=1, markov_base=0.25,
        markov_uncertainty_bonus=0.0, cross_seed_weight=0.0,
        cache_path="nonexistent/cache.json",
        replay_dir="nonexistent/replays",
    )
    initial_states = [{"grid": [[OCEAN] * W for _ in range(H)]} for _ in range(5)]
    for state in initial_states:
        state["grid"][5][5] = SETTLEMENT
        state["grid"][6][6] = SETTLEMENT
    result = _run_v10_predict(strategy, initial_states, 50)
    assert isinstance(result, PredictionResult)
    for pred in result.predictions:
        np.testing.assert_allclose(pred.sum(axis=-1), 1.0, atol=0.02)


def test_v10_regime_dims_1_ignores_wealth():
    """With regime_dims=1, two rounds with same survival but different wealth should get same weight."""
    from strategies.v10_validated import V10Strategy
    est = (0.30, -0.20)
    train = {"round_a": (0.30, -0.20), "round_b": (0.30, -0.35)}
    weights = V10Strategy._compute_2d_regime_weights(est, train, (0.10, float('inf')))
    assert abs(weights["round_a"] - weights["round_b"]) < 0.01

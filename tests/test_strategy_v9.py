# tests/test_strategy_v9.py
"""Tests for V9Strategy: continuous regime estimation + weighted feature lookup."""
import numpy as np
import pytest
from unittest.mock import patch, MagicMock

from core.types import (
    SETTLEMENT, EMPTY, OCEAN, MOUNTAIN, PORT, FOREST, PLAINS,
    H, W, NUM_CLASSES, PredictionResult, MapAnalysis,
)
from strategies.v9_continuous import V9Strategy
from components.regime_estimator import RegimeEstimate


def _make_grid():
    """Build a simple 40x40 grid with some settlements and terrain."""
    grid = [[PLAINS] * W for _ in range(H)]
    # Add some settlements
    grid[5][5] = SETTLEMENT
    grid[10][10] = SETTLEMENT
    grid[15][15] = PORT
    grid[20][20] = SETTLEMENT
    # Static terrains
    grid[0][0] = OCEAN
    grid[39][39] = MOUNTAIN
    # Forests
    grid[5][6] = FOREST
    grid[10][11] = FOREST
    return grid


def _mock_query_fn(round_id, seed_index, vx, vy, vw, vh):
    """Mock query_fn returning mostly plains (11) with one settlement (1) per row."""
    obs_grid = []
    for dy in range(vh):
        row = []
        for dx in range(vw):
            if dx == 0:
                row.append(SETTLEMENT)
            else:
                row.append(PLAINS)
        obs_grid.append(row)
    return {"grid": obs_grid}


def _mock_regime_estimate(survival_rate=0.35, confidence=0.7):
    """Create a mock RegimeEstimate."""
    return RegimeEstimate(
        survival_rate=survival_rate,
        confidence=confidence,
        feature_contributions={"n_ports": -0.1, "coastal_settlements": 0.05},
        method="map_prior",
    )


def _patched_strategy():
    """Create a V9Strategy with mocked ContinuousRegimeEstimator to avoid needing cache."""
    mock_estimator = MagicMock()
    mock_estimator.estimate_from_map.return_value = _mock_regime_estimate(0.35, 0.7)
    mock_estimator.refine_from_observations.return_value = _mock_regime_estimate(0.38, 0.8)
    return mock_estimator


class TestV9ReturnsPredictionResult:
    """Test that V9 returns proper PredictionResult with correct shape and normalization."""

    def test_v9_returns_prediction_result(self):
        """V9 predict returns PredictionResult with correct shapes, types, and distributions sum to 1."""
        strategy = V9Strategy(cache_path="nonexistent/cache.json", replay_dir="nonexistent/replays")
        grid = _make_grid()
        n_seeds = 3
        initial_states = [{"grid": grid}] * n_seeds

        mock_estimator = _patched_strategy()

        with patch(
            "strategies.v9_continuous.ContinuousRegimeEstimator",
            return_value=mock_estimator,
        ):
            result = strategy.predict(
                "test-round-v9", initial_states, _mock_query_fn, budget=30
            )

        # Type check
        assert isinstance(result, PredictionResult)

        # Correct number of predictions
        assert len(result.predictions) == n_seeds

        # Each prediction: shape (40, 40, 6), normalized, non-negative
        for pred in result.predictions:
            assert isinstance(pred, np.ndarray)
            assert pred.shape == (H, W, NUM_CLASSES)
            np.testing.assert_allclose(pred.sum(axis=-1), 1.0, atol=1e-4)
            assert (pred >= 0).all()

        # Queries used should be positive and within budget
        assert result.queries_used > 0
        assert result.queries_used <= 30


class TestV9UsesContinuousRegime:
    """Test that V9 uses continuous regime estimation (survival_rate is a float)."""

    def test_v9_uses_continuous_regime(self):
        """survival_rate_observed in result is a float (continuous), not a binary label."""
        strategy = V9Strategy(cache_path="nonexistent/cache.json", replay_dir="nonexistent/replays")
        grid = _make_grid()
        initial_states = [{"grid": grid}]

        mock_estimator = _patched_strategy()

        with patch(
            "strategies.v9_continuous.ContinuousRegimeEstimator",
            return_value=mock_estimator,
        ):
            result = strategy.predict(
                "test-round-v9", initial_states, _mock_query_fn, budget=20
            )

        # survival_rate_observed should be a float (continuous value)
        assert isinstance(result.survival_rate_observed, float)

        # It should be in [0, 1] range
        assert 0.0 <= result.survival_rate_observed <= 1.0

        # It should match the refined estimate's survival rate
        assert result.survival_rate_observed == pytest.approx(0.38, abs=0.01)


class TestV9MetadataContainsRegimeInfo:
    """Test that V9 metadata contains regime estimation keys."""

    def test_v9_metadata_contains_regime_info(self):
        """Metadata should contain confidence, map_prior_survival, refined_survival, etc."""
        strategy = V9Strategy(cache_path="nonexistent/cache.json", replay_dir="nonexistent/replays")
        grid = _make_grid()
        initial_states = [{"grid": grid}]

        mock_estimator = _patched_strategy()

        with patch(
            "strategies.v9_continuous.ContinuousRegimeEstimator",
            return_value=mock_estimator,
        ):
            result = strategy.predict(
                "test-round-v9", initial_states, _mock_query_fn, budget=20
            )

        # Check metadata has required regime keys
        assert "confidence" in result.metadata
        assert "map_prior_survival" in result.metadata
        assert "refined_survival" in result.metadata
        assert "n_detection_queries" in result.metadata
        assert "feature_contributions" in result.metadata

        # Check types
        assert isinstance(result.metadata["confidence"], float)
        assert isinstance(result.metadata["map_prior_survival"], float)
        assert isinstance(result.metadata["refined_survival"], float)
        assert isinstance(result.metadata["n_detection_queries"], int)
        assert isinstance(result.metadata["feature_contributions"], dict)

        # regime_detected should reflect the estimation method
        assert result.regime_detected is not None


class TestV9MarkovBlend:
    """Test that V9 integrates MarkovPredictor blend and reports weight in metadata."""

    def test_v9_metadata_has_markov_weight(self):
        """V9 should report markov blend weight in metadata."""
        strategy = V9Strategy(
            cache_path="nonexistent/cache.json",
            replay_dir="nonexistent/replays",
        )
        grid = _make_grid()
        initial_states = [{"grid": grid}, {"grid": grid}]

        mock_estimator = _patched_strategy()

        with patch(
            "strategies.v9_continuous.ContinuousRegimeEstimator",
            return_value=mock_estimator,
        ):
            result = strategy.predict(
                "test-round-v9", initial_states, _mock_query_fn, budget=20
            )

        assert "markov_weight" in result.metadata

    def test_v9_markov_weight_zero_when_no_replays(self):
        """When no replay data exists, markov_weight should be 0."""
        strategy = V9Strategy(
            cache_path="nonexistent/cache.json",
            replay_dir="nonexistent/replays",
        )
        grid = _make_grid()
        initial_states = [{"grid": grid}]

        mock_estimator = _patched_strategy()

        with patch(
            "strategies.v9_continuous.ContinuousRegimeEstimator",
            return_value=mock_estimator,
        ):
            result = strategy.predict(
                "test-round-v9", initial_states, _mock_query_fn, budget=20
            )

        assert result.metadata["markov_weight"] == 0.0

    def test_v9_markov_weight_applied_when_replays_exist(self):
        """When MarkovPredictor returns predictions, markov_weight should be > 0."""
        strategy = V9Strategy(
            cache_path="nonexistent/cache.json",
            markov_weight=0.25,
        )
        grid = _make_grid()
        initial_states = [{"grid": grid}]

        mock_estimator = _patched_strategy()
        mock_markov_pred = np.ones((H, W, NUM_CLASSES)) / NUM_CLASSES

        mock_predictor = MagicMock()
        mock_predictor.predict.return_value = mock_markov_pred

        with patch(
            "strategies.v9_continuous.ContinuousRegimeEstimator",
            return_value=mock_estimator,
        ), patch.object(
            V9Strategy, "_load_training_data",
            return_value=([], {"round-1": 0.5}),
        ), patch(
            "strategies.v9_continuous.os.path.exists",
            return_value=True,
        ), patch(
            "strategies.v9_continuous.MarkovPredictor",
            return_value=mock_predictor,
        ):
            result = strategy.predict(
                "test-round-v9", initial_states, _mock_query_fn, budget=20
            )

        assert result.metadata["markov_weight"] == 0.25
        mock_predictor.fit.assert_called_once()
        mock_predictor.predict.assert_called_once()

    def test_v9_markov_weight_configurable(self):
        """markov_weight parameter should be configurable."""
        strategy = V9Strategy(
            cache_path="nonexistent/cache.json",
            markov_weight=0.10,
        )
        assert strategy.markov_weight == 0.10

        strategy2 = V9Strategy(
            cache_path="nonexistent/cache.json",
            markov_weight=0.0,
        )
        assert strategy2.markov_weight == 0.0

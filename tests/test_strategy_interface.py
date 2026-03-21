"""Tests for Strategy abstract base class."""
import numpy as np
import pytest
from strategies.base import Strategy
from core.types import MapAnalysis, PredictionResult


class MockStrategy(Strategy):
    name = "mock"
    description = "Test strategy"

    def recommended_for(self, map_analysis):
        return 0.5

    def query_budget(self):
        return (5, 10)

    def predict(self, round_id, initial_states, query_fn, budget):
        preds = [np.ones((40, 40, 6)) / 6 for _ in initial_states]
        return PredictionResult(predictions=preds, queries_used=0)


def test_strategy_init_defaults():
    s = MockStrategy()
    assert s.cache_path == "data/ground_truth/cache.json"
    assert s.replay_dir == "data/replays"
    assert s.train_round_ids is None


def test_strategy_init_with_train_round_ids():
    s = MockStrategy(train_round_ids=["round-1", "round-2"])
    assert s.train_round_ids == ["round-1", "round-2"]


def test_strategy_predict_returns_prediction_result():
    s = MockStrategy()
    result = s.predict("r1", [{"grid": [[0]*40]*40}], lambda *a: {}, 50)
    assert isinstance(result, PredictionResult)
    assert len(result.predictions) == 1


def test_strategy_abc_requires_abstract_methods():
    with pytest.raises(TypeError):
        Strategy()

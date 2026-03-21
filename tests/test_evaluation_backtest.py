# tests/test_evaluation_backtest.py
import numpy as np
import pytest
from evaluation.backtest import backtest_strategy, BacktestResult, make_mock_query_fn
from strategies.base import Strategy
from core.types import PredictionResult, H, W, NUM_CLASSES


class UniformStrategy(Strategy):
    name = "uniform"
    description = "Always predicts uniform distribution"

    def recommended_for(self, ma): return 0.1
    def query_budget(self): return (0, 0)

    def predict(self, round_id, initial_states, query_fn, budget):
        preds = [np.ones((H, W, NUM_CLASSES)) / NUM_CLASSES for _ in initial_states]
        return PredictionResult(predictions=preds, queries_used=0)


@pytest.mark.skipif(
    not __import__("os").path.exists("data/ground_truth/cache.json"),
    reason="No ground truth cache available"
)
def test_backtest_uniform_strategy():
    result = backtest_strategy(
        UniformStrategy,
        cache_path="data/ground_truth/cache.json",
    )
    assert isinstance(result, BacktestResult)
    assert result.strategy_name == "uniform"
    assert len(result.per_round) > 0
    assert result.overall_mean > 0
    assert result.worst_fold >= 0


def test_mock_query_fn():
    gt = np.random.dirichlet([1]*6, size=(H, W))
    grid = np.zeros((H, W), dtype=int).tolist()
    fn = make_mock_query_fn([gt], [grid], seed=42)
    result = fn("r1", 0, 0, 0, 15, 15)
    assert "grid" in result
    assert len(result["grid"]) == 15
    assert len(result["grid"][0]) == 15

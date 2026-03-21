# tests/test_strategy_v7.py
import numpy as np
import pytest
from core.types import SETTLEMENT, EMPTY, H, W, NUM_CLASSES, PredictionResult


@pytest.mark.skipif(
    not __import__("os").path.exists("data/ground_truth/cache.json"),
    reason="No ground truth cache available"
)
@pytest.mark.slow
def test_v7_predict_shape():
    from strategies.v7.strategy import V7Strategy
    s = V7Strategy()
    grid = np.full((H, W), EMPTY, dtype=int).tolist()
    grid[5][5] = SETTLEMENT
    initial_states = [{"grid": grid}] * 5

    def mock_query(round_id, seed_index, vx, vy, vw, vh):
        return {"grid": [[EMPTY] * vw for _ in range(vh)]}

    result = s.predict("test-round", initial_states, mock_query, 50)
    assert isinstance(result, PredictionResult)
    assert len(result.predictions) == 5
    for pred in result.predictions:
        assert pred.shape == (H, W, NUM_CLASSES)


def test_v7_query_budget():
    from strategies.v7.strategy import V7Strategy
    s = V7Strategy()
    min_q, max_q = s.query_budget()
    assert min_q >= 10
    assert max_q <= 50


def test_v7_imports():
    from strategies.v7.scenario_scorer import ScenarioScorer
    from strategies.v7.ensemble_blender import blend_scenarios
    from strategies.v7.adaptive_planner import AdaptiveViewportPlanner
    from strategies.v7.replay_scenarios import generate_all_scenarios

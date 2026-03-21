# tests/test_strategy_v3.py
import numpy as np
import pytest
from core.types import SETTLEMENT, EMPTY, OCEAN, H, W, NUM_CLASSES, PredictionResult
from strategies.v3_regime import V3Strategy


@pytest.mark.skipif(
    not __import__("os").path.exists("data/ground_truth/cache.json"),
    reason="No ground truth cache available"
)
def test_v3_predict_shape():
    s = V3Strategy()
    grid = np.full((H, W), EMPTY, dtype=int).tolist()
    grid[5][5] = SETTLEMENT
    initial_states = [{"grid": grid}] * 5

    queries = []
    def mock_query(round_id, seed_index, vx, vy, vw, vh):
        queries.append((seed_index, vx, vy))
        return {"grid": [[EMPTY] * vw for _ in range(vh)]}

    result = s.predict("test-round", initial_states, mock_query, 50)
    assert isinstance(result, PredictionResult)
    assert len(result.predictions) == 5
    for pred in result.predictions:
        assert pred.shape == (H, W, NUM_CLASSES)
        np.testing.assert_allclose(pred.sum(axis=-1), 1.0, atol=1e-4)


def test_v3_query_budget():
    s = V3Strategy()
    min_q, max_q = s.query_budget()
    assert min_q == 5
    assert max_q == 10


def test_v3_recommended_for_isolated():
    from core.grid import analyze_map
    grid = np.full((H, W), EMPTY)
    grid[5, 5] = SETTLEMENT
    grid[35, 35] = SETTLEMENT
    ma = analyze_map(grid)
    s = V3Strategy()
    confidence = s.recommended_for(ma)
    assert confidence >= 0.7

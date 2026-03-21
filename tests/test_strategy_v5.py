# tests/test_strategy_v5.py
import numpy as np
import pytest
from core.types import SETTLEMENT, EMPTY, H, W, NUM_CLASSES, PredictionResult


@pytest.mark.skipif(
    not __import__("os").path.exists("data/ground_truth/cache.json"),
    reason="No ground truth cache available"
)
@pytest.mark.slow
def test_v5_predict_shape():
    from strategies.v5_bayesian import V5Strategy
    s = V5Strategy()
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
        np.testing.assert_allclose(pred.sum(axis=-1), 1.0, atol=1e-4)


def test_v5_query_budget():
    from strategies.v5_bayesian import V5Strategy
    s = V5Strategy()
    min_q, max_q = s.query_budget()
    assert min_q >= 30
    assert max_q <= 50


def test_v5_recommended_for():
    from strategies.v5_bayesian import V5Strategy
    from core.grid import analyze_map
    grid = np.full((H, W), EMPTY)
    grid[5, 5] = SETTLEMENT
    ma = analyze_map(grid)
    s = V5Strategy()
    c = s.recommended_for(ma)
    assert 0.0 <= c <= 1.0

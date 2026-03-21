# tests/test_strategy_spatial_smooth.py
import numpy as np
import pytest
from core.types import SETTLEMENT, EMPTY, OCEAN, MOUNTAIN, H, W, NUM_CLASSES, PredictionResult


def test_spatial_smooth_query_budget():
    from strategies.spatial_smooth import SpatialSmoothStrategy
    s = SpatialSmoothStrategy()
    min_q, max_q = s.query_budget()
    assert min_q == 5
    assert max_q == 10


def test_spatial_smooth_recommended_for():
    from strategies.spatial_smooth import SpatialSmoothStrategy
    from core.grid import analyze_map
    grid = np.full((H, W), EMPTY)
    grid[5, 5] = SETTLEMENT
    ma = analyze_map(grid)
    s = SpatialSmoothStrategy()
    assert 0.0 <= s.recommended_for(ma) <= 1.0


@pytest.mark.skipif(
    not __import__("os").path.exists("data/ground_truth/cache.json"),
    reason="No ground truth cache available"
)
@pytest.mark.slow
def test_spatial_smooth_predict_shape():
    from strategies.spatial_smooth import SpatialSmoothStrategy
    s = SpatialSmoothStrategy()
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

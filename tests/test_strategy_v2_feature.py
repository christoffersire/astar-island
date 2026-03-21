# tests/test_strategy_v2_feature.py
import numpy as np
import pytest
from core.types import SETTLEMENT, EMPTY, H, W, NUM_CLASSES, PredictionResult

def test_v2_feature_query_budget():
    from strategies.v2_feature import V2FeatureStrategy
    s = V2FeatureStrategy()
    min_q, max_q = s.query_budget()
    assert min_q == 5
    assert max_q == 10

def test_v2_feature_recommended_for():
    from strategies.v2_feature import V2FeatureStrategy
    from core.grid import analyze_map
    grid = np.full((H, W), EMPTY)
    grid[5, 5] = SETTLEMENT
    grid[6, 6] = SETTLEMENT
    grid[7, 7] = SETTLEMENT  # cluster
    ma = analyze_map(grid)
    s = V2FeatureStrategy()
    confidence = s.recommended_for(ma)
    assert 0.0 <= confidence <= 1.0
    assert confidence >= 0.4

@pytest.mark.skipif(
    not __import__("os").path.exists("data/ground_truth/cache.json"),
    reason="No ground truth cache available"
)
@pytest.mark.slow
def test_v2_feature_predict_shape():
    from strategies.v2_feature import V2FeatureStrategy
    s = V2FeatureStrategy()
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

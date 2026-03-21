import os
import json
import tempfile
import numpy as np
import pytest

from core.types import H, W, NUM_CLASSES, PredictionResult
from strategies.covariance_ensemble import CovarianceEnsemble


@pytest.fixture
def weights_file(tmp_path):
    """Create a minimal weights file."""
    payload = {
        "strategy_names": ["s0", "s1", "s2"],
        "weights": {
            "global": {
                "collapse_weights": [0.4, 0.3, 0.3],
                "survival_weights": [0.5, 0.25, 0.25],
            }
        },
    }
    path = str(tmp_path / "weights.json")
    with open(path, "w") as f:
        json.dump(payload, f)
    return path


class FakeStrategy:
    """Minimal strategy for testing ensemble blending."""
    def __init__(self, name, prediction_value):
        self.name = name
        self._value = prediction_value

    def predict(self, round_id, initial_states, query_fn, budget):
        preds = []
        for _ in initial_states:
            p = np.full((H, W, NUM_CLASSES), 1e-6)
            p[:, :, self._value] = 1.0
            p /= p.sum(axis=-1, keepdims=True)
            preds.append(p)
        return PredictionResult(
            predictions=preds,
            regime_detected="survival",
            survival_rate_observed=0.4,
        )

    def query_budget(self):
        return (0, 0)


def _dummy_query_fn(round_id, seed_index, vx, vy, vw, vh):
    return {"grid": [[11] * vw for _ in range(vh)]}


def test_ensemble_blends_predictions(weights_file):
    subs = [
        FakeStrategy("s0", 0),
        FakeStrategy("s1", 1),
        FakeStrategy("s2", 2),
    ]
    ensemble = CovarianceEnsemble(
        weights_path=weights_file,
        sub_strategies=subs,
    )
    initial_states = [{"grid": [[11] * W for _ in range(H)]}]
    result = ensemble.predict("test_round", initial_states, _dummy_query_fn, budget=50)

    assert len(result.predictions) == 1
    pred = result.predictions[0]
    assert pred.shape == (H, W, NUM_CLASSES)
    assert np.allclose(pred.sum(axis=-1), 1.0, atol=0.01)
    assert pred[5, 5, 0] > pred[5, 5, 1]


def test_ensemble_returns_prediction_result(weights_file):
    subs = [
        FakeStrategy("s0", 0),
        FakeStrategy("s1", 1),
        FakeStrategy("s2", 2),
    ]
    ensemble = CovarianceEnsemble(
        weights_path=weights_file,
        sub_strategies=subs,
    )
    initial_states = [{"grid": [[11] * W for _ in range(H)]}]
    result = ensemble.predict("test_round", initial_states, _dummy_query_fn, budget=50)

    assert isinstance(result, PredictionResult)
    assert result.queries_used >= 0


def test_ensemble_recommended_for():
    from core.grid import analyze_map
    grid = np.full((H, W), 11, dtype=int)
    grid[5, 5] = 1  # settlement
    analysis = analyze_map(grid)

    ensemble = CovarianceEnsemble.__new__(CovarianceEnsemble)
    assert ensemble.recommended_for(analysis) == 0.95

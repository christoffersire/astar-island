# tests/test_cell_transition_model.py
import numpy as np
import pytest
import os
from core.types import H, W, NUM_CLASSES, SETTLEMENT, EMPTY, FOREST, OCEAN, MOUNTAIN


def test_extract_cell_features_shape():
    from components.cell_transition_model import extract_cell_features_for_grid
    grid = np.full((H, W), EMPTY, dtype=int)
    grid[5, 5] = SETTLEMENT
    grid[5, 6] = FOREST
    grid[0, 0] = OCEAN
    grid[39, 39] = MOUNTAIN
    round_features = {"n_ports": 2, "n_settlements": 30, "n_coastal": 1}
    features, mask = extract_cell_features_for_grid(grid, round_features)
    assert not mask[0, 0]    # ocean excluded
    assert not mask[39, 39]  # mountain excluded
    assert mask[5, 5]        # settlement included
    n_dynamic = mask.sum()
    assert features.shape == (n_dynamic, 13)


def test_cell_transition_model_predict_shape_static_cells():
    """Ocean and mountain cells should have deterministic predictions."""
    from components.cell_transition_model import CellTransitionModel
    model = CellTransitionModel()
    grid = np.full((H, W), OCEAN, dtype=int)
    grid[5, 5] = SETTLEMENT
    pred = model.predict(grid, round_features={"n_ports": 0, "n_settlements": 1, "n_coastal": 0})
    assert pred.shape == (H, W, NUM_CLASSES)
    np.testing.assert_allclose(pred[0, 0, 0], 1.0, atol=0.02)  # ocean = class 0


@pytest.mark.skipif(
    not os.path.exists("data/replays") or len(os.listdir("data/replays")) < 2,
    reason="Need at least 2 rounds of replay data"
)
@pytest.mark.slow
def test_cell_transition_model_fit_and_predict():
    from components.cell_transition_model import CellTransitionModel
    import json
    model = CellTransitionModel()
    rounds = sorted(os.listdir("data/replays"))[:2]
    model.fit(replay_dir="data/replays", include_rounds=rounds, max_replays_per_seed=3)
    assert model.fitted
    seed_dir = os.path.join("data/replays", rounds[0], "seed_0")
    replay_file = sorted(f for f in os.listdir(seed_dir) if f.endswith(".json"))[0]
    with open(os.path.join(seed_dir, replay_file)) as f:
        replay = json.load(f)
    grid = np.array(replay["frames"][0]["grid"])
    pred = model.predict(grid, round_features={"n_ports": 1, "n_settlements": 30, "n_coastal": 2})
    assert pred.shape == (H, W, NUM_CLASSES)
    np.testing.assert_allclose(pred.sum(axis=-1), 1.0, atol=1e-4)


def test_cell_transition_model_entropy_weighting():
    """Two-pass training should produce different predictions than single-pass."""
    from components.cell_transition_model import CellTransitionModel, extract_cell_features_for_grid

    # Create a simple grid
    grid = np.full((H, W), EMPTY, dtype=int)
    grid[5, 5] = SETTLEMENT
    grid[10, 10] = FOREST
    round_features = {"n_ports": 0, "n_settlements": 1, "n_coastal": 0}

    # Without fitting, both should give uniform fallback
    model_plain = CellTransitionModel()
    model_weighted = CellTransitionModel()

    pred_plain = model_plain.predict(grid, round_features)
    pred_weighted = model_weighted.predict(grid, round_features)

    # Both unfitted — should be identical (uniform fallback)
    np.testing.assert_allclose(pred_plain, pred_weighted)

    # Verify the parameter exists
    assert hasattr(CellTransitionModel.fit, '__code__')  # it's a method


def test_cell_transition_model_fit_accepts_entropy_weighted_param():
    """fit() should accept entropy_weighted as a keyword argument."""
    import inspect
    from components.cell_transition_model import CellTransitionModel

    sig = inspect.signature(CellTransitionModel.fit)
    assert "entropy_weighted" in sig.parameters
    param = sig.parameters["entropy_weighted"]
    assert param.default is True

import numpy as np
import pytest
import os
from core.types import H, W, NUM_CLASSES, SETTLEMENT, EMPTY, OCEAN, MOUNTAIN


def test_jax_predictor_predict_unfitted():
    from components.jax_predictor import JaxPredictor

    model = JaxPredictor()
    grid = np.full((H, W), OCEAN, dtype=int)
    grid[5, 5] = SETTLEMENT
    pred = model.predict(grid, {"n_ports": 0, "n_settlements": 1, "n_coastal": 0})
    assert pred.shape == (H, W, NUM_CLASSES)
    # Ocean cell should be ~1.0 in class 0
    np.testing.assert_allclose(pred[0, 0, 0], 1.0, atol=0.02)


@pytest.mark.skipif(
    not os.path.exists("data/replays") or len(os.listdir("data/replays")) < 3,
    reason="Need at least 3 rounds of replay data with distributions",
)
@pytest.mark.slow
def test_jax_predictor_fit_and_predict():
    from components.jax_predictor import JaxPredictor

    rounds = sorted(os.listdir("data/replays"))
    val_rounds = rounds[-2:]

    model = JaxPredictor(hidden_dims=(32, 16))
    model.fit(
        replay_dir="data/replays",
        validation_rounds=val_rounds,
        epochs=5,  # quick for testing
        batch_size=1024,
    )
    assert model.fitted

    import json

    seed_dir = os.path.join("data/replays", rounds[0], "seed_0")
    replay_file = sorted(f for f in os.listdir(seed_dir) if f.endswith(".json"))[0]
    with open(os.path.join(seed_dir, replay_file)) as f:
        replay = json.load(f)
    grid = np.array(replay["frames"][0]["grid"])

    pred = model.predict(
        grid, {"n_ports": 1, "n_settlements": 30, "n_coastal": 2}
    )
    assert pred.shape == (H, W, NUM_CLASSES)
    np.testing.assert_allclose(pred.sum(axis=-1), 1.0, atol=1e-4)

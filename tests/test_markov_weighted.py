import numpy as np
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.types import OCEAN, SETTLEMENT, PLAINS, FOREST, H, W


def _make_replay_file(grid, final_grid):
    """Create a minimal replay with 2 frames (initial + final)."""
    frames = [
        {"grid": grid.tolist(), "settlements": []},
        {"grid": final_grid.tolist(), "settlements": []},
    ]
    return {"frames": frames}


def test_fit_per_round_stores_round_transitions():
    from components.markov_predictor import MarkovPredictor

    # Use 40x40 grids to match _cell_context's hardcoded W=40, H=40
    grid = np.full((H, W), OCEAN, dtype=int)
    grid[20, 20] = SETTLEMENT
    final = grid.copy()
    final[20, 20] = PLAINS  # settlement died

    with tempfile.TemporaryDirectory() as tmp:
        rd = os.path.join(tmp, "round_a", "seed_0")
        os.makedirs(rd)
        with open(os.path.join(rd, "replay_0.json"), "w") as f:
            json.dump(_make_replay_file(grid, final), f)

        pred = MarkovPredictor()
        pred.fit_per_round(replay_dir=tmp)

        assert "round_a" in pred.round_transitions
        assert len(pred.round_transitions["round_a"]) > 0


def test_predict_weighted_returns_valid_distribution():
    from components.markov_predictor import MarkovPredictor

    # Use 40x40 grids to match _cell_context's hardcoded W=40, H=40
    grid = np.full((H, W), OCEAN, dtype=int)
    grid[20, 20] = SETTLEMENT
    grid[20, 21] = SETTLEMENT
    final = grid.copy()

    with tempfile.TemporaryDirectory() as tmp:
        rd = os.path.join(tmp, "round_a", "seed_0")
        os.makedirs(rd)
        with open(os.path.join(rd, "replay_0.json"), "w") as f:
            json.dump(_make_replay_file(grid, final), f)

        pred = MarkovPredictor()
        pred.fit_per_round(replay_dir=tmp)

        result = pred.predict_weighted(grid, {"round_a": 1.0})
        assert result is not None
        assert result.shape == (H, W, 6)
        sums = result.sum(axis=-1)
        np.testing.assert_allclose(sums, 1.0, atol=0.01)


def test_predict_weighted_respects_weights():
    from components.markov_predictor import MarkovPredictor

    grid = np.full((H, W), OCEAN, dtype=int)
    grid[20, 20] = SETTLEMENT

    # Round A: settlement dies
    final_a = grid.copy()
    final_a[20, 20] = PLAINS

    # Round B: settlement survives
    final_b = grid.copy()

    with tempfile.TemporaryDirectory() as tmp:
        rd_a = os.path.join(tmp, "round_a", "seed_0")
        rd_b = os.path.join(tmp, "round_b", "seed_0")
        os.makedirs(rd_a)
        os.makedirs(rd_b)
        with open(os.path.join(rd_a, "replay_0.json"), "w") as f:
            json.dump(_make_replay_file(grid, final_a), f)
        with open(os.path.join(rd_b, "replay_0.json"), "w") as f:
            json.dump(_make_replay_file(grid, final_b), f)

        pred = MarkovPredictor()
        pred.fit_per_round(replay_dir=tmp)

        # Weight round_a (death) heavily
        result_death = pred.predict_weighted(grid, {"round_a": 10.0, "round_b": 0.1})
        # Weight round_b (survival) heavily
        result_surv = pred.predict_weighted(grid, {"round_a": 0.1, "round_b": 10.0})

        # Settlement cell [20,20]: death-weighted should have lower settlement prob
        assert result_death is not None and result_surv is not None
        assert result_death[20, 20, 1] < result_surv[20, 20, 1]

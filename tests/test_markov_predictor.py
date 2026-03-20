#!/usr/bin/env python3
"""Tests for Markov chain terrain predictor."""

import numpy as np
import json
import os
import tempfile

from markov_predictor import (
    MarkovPredictor, _cell_context, TERRAIN_TO_CLASS,
    OCEAN, PLAINS, SETTLEMENT, FOREST, MOUNTAIN, RUIN, PORT,
    NUM_CLASSES, W, H,
)


def _make_simple_grid():
    """40x40 grid: ocean border, plains interior, settlements + forest."""
    grid = [[OCEAN] * 40 for _ in range(40)]
    for y in range(2, 38):
        for x in range(2, 38):
            grid[y][x] = PLAINS
    grid[10][10] = SETTLEMENT
    grid[12][12] = SETTLEMENT
    grid[11][11] = FOREST
    grid[10][11] = FOREST
    return grid


def _make_fake_replay(initial_grid, regime="survival"):
    """Create a minimal fake replay with 51 frames."""
    frames = []
    grid = [row[:] for row in initial_grid]  # copy

    for step in range(51):
        frames.append({"step": step, "grid": [row[:] for row in grid], "settlements": []})

        # Simulate simple dynamics
        if regime == "collapse" and step > 10:
            # Settlements die, become ruins then forest
            for y in range(40):
                for x in range(40):
                    if grid[y][x] == SETTLEMENT:
                        grid[y][x] = RUIN
                    elif grid[y][x] == RUIN and step > 30:
                        grid[y][x] = FOREST
        elif regime == "survival" and step > 5:
            # Settlements expand slightly
            pass  # keep grid stable for simplicity

    return {
        "round_id": "fake-round",
        "seed_index": 0,
        "sim_seed": 42,
        "width": 40,
        "height": 40,
        "frames": frames,
    }


def test_cell_context_static():
    """Ocean and mountain cells should return None (no transition)."""
    grid = [[OCEAN] * 5 for _ in range(5)]
    assert _cell_context(grid, 2, 2) is None
    grid[2][2] = MOUNTAIN
    assert _cell_context(grid, 2, 2) is None


def test_cell_context_dynamic():
    """Dynamic cells should return a context tuple."""
    grid = _make_simple_grid()
    ctx = _cell_context(grid, 10, 10)  # settlement
    assert ctx is not None
    assert isinstance(ctx, tuple)
    assert len(ctx) == 4
    # terrain_cls, settl_bucket, forest_bucket, is_coastal
    assert ctx[0] == TERRAIN_TO_CLASS[SETTLEMENT]  # 1


def test_cell_context_neighbors():
    """Context should reflect neighboring terrain."""
    grid = _make_simple_grid()
    # Cell (10,10) is settlement, adjacent to forest at (11,11) and (10,11)
    ctx = _cell_context(grid, 10, 10)
    terrain_cls, settl_bucket, forest_bucket, is_coastal = ctx
    assert terrain_cls == 1  # settlement
    assert forest_bucket >= 1  # at least one adjacent forest
    assert is_coastal == 0  # not coastal


def test_predict_shape():
    """Prediction should be (40, 40, 6) normalized distribution."""
    predictor = MarkovPredictor()
    grid = _make_simple_grid()
    pred = predictor.predict(grid, n_steps=50)
    assert pred.shape == (40, 40, 6)
    assert np.allclose(pred.sum(axis=-1), 1.0, atol=1e-6)


def test_predict_static_cells():
    """Ocean cells should predict class 0, mountain cells class 5."""
    predictor = MarkovPredictor()
    grid = _make_simple_grid()
    pred = predictor.predict(grid, n_steps=50)
    # Ocean border
    assert pred[0, 0, 0] > 0.9  # class 0 = ocean/plains/empty
    # Mountain
    grid[5][5] = MOUNTAIN
    pred2 = predictor.predict(grid, n_steps=50)
    assert pred2[5, 5, 5] > 0.9  # class 5 = mountain


def test_fit_from_fake_replays():
    """Fitting from replay data should populate transition counts."""
    predictor = MarkovPredictor()
    grid = _make_simple_grid()

    with tempfile.TemporaryDirectory() as tmpdir:
        round_dir = os.path.join(tmpdir, "fake-round", "seed_0")
        os.makedirs(round_dir)
        replay = _make_fake_replay(grid, regime="survival")
        with open(os.path.join(round_dir, "replay_0.json"), "w") as f:
            json.dump(replay, f)

        predictor.fit(replay_dir=tmpdir)

    assert predictor.fitted
    assert len(predictor.transition_counts) > 0


def test_collapse_vs_survival_transitions():
    """Collapse replays should show settlement→ruin transitions."""
    grid = _make_simple_grid()

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create collapse replay
        round_dir = os.path.join(tmpdir, "collapse-round", "seed_0")
        os.makedirs(round_dir)
        replay = _make_fake_replay(grid, regime="collapse")
        with open(os.path.join(round_dir, "replay_0.json"), "w") as f:
            json.dump(replay, f)

        predictor = MarkovPredictor()
        predictor.fit(replay_dir=tmpdir)

        # Settlement context should show transitions to ruin
        ctx = _cell_context(grid, 10, 10)
        T = predictor._get_transition_matrix(ctx)

        # In collapse, settlement (class 1) should have significant
        # probability of transitioning to ruin (class 3)
        settl_to_ruin = T[1, 3]
        assert settl_to_ruin > 0.0, "Collapse should show settlement→ruin transitions"


def test_matrix_power_convergence():
    """Transition matrix to high power should converge to stationary distribution."""
    # Simple 2-state chain
    T = np.array([[0.8, 0.2], [0.3, 0.7]])
    T50 = np.linalg.matrix_power(T, 50)
    # All rows should be approximately equal (stationary distribution)
    assert np.allclose(T50[0], T50[1], atol=0.01)


def test_predict_regime_blend():
    """Regime blend should produce valid distributions."""
    predictor = MarkovPredictor()
    grid = _make_simple_grid()
    pred = predictor.predict_regime_blend(grid, regime="survival", confidence=0.5)
    assert pred.shape == (40, 40, 6)
    assert np.allclose(pred.sum(axis=-1), 1.0, atol=1e-6)

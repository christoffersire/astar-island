# tests/test_replay_scenarios.py
"""Tests for replay_scenarios.py — replay-derived scenario generation."""
import json
import os
import tempfile
import numpy as np
import pytest

from shared_types import (
    NUM_CLASSES, SETTLEMENT, PORT, FOREST, OCEAN, MOUNTAIN, PLAINS, EMPTY,
    TERRAIN_TO_CLASS, extract_context,
)
from replay_scenarios import (
    build_replay_transition_table,
    build_replay_scenario_library,
    predict_from_round_scenario,
    compute_scenario_fingerprint,
    generate_all_scenarios,
)


def _make_replay(initial_grid, final_grid, sim_seed=42):
    """Helper: create a minimal replay dict."""
    h, w = len(initial_grid), len(initial_grid[0])
    return {
        "sim_seed": sim_seed,
        "height": h,
        "width": w,
        "frames": [
            {"step": 0, "grid": initial_grid, "settlements": []},
            {"step": 50, "grid": final_grid, "settlements": []},
        ],
    }


RUIN = 3


@pytest.fixture
def replay_dir(tmp_path):
    """Create a minimal replay directory with 2 rounds."""
    # Round A: survival scenario (settlements survive)
    init = [
        [OCEAN, FOREST, FOREST, FOREST, OCEAN],
        [FOREST, SETTLEMENT, SETTLEMENT, FOREST, OCEAN],
        [FOREST, SETTLEMENT, PORT, FOREST, OCEAN],
        [FOREST, FOREST, FOREST, FOREST, OCEAN],
        [OCEAN, OCEAN, OCEAN, OCEAN, OCEAN],
    ]
    final_surv = [
        [OCEAN, FOREST, FOREST, FOREST, OCEAN],
        [FOREST, SETTLEMENT, SETTLEMENT, FOREST, OCEAN],
        [FOREST, SETTLEMENT, PORT, FOREST, OCEAN],
        [FOREST, FOREST, FOREST, FOREST, OCEAN],
        [OCEAN, OCEAN, OCEAN, OCEAN, OCEAN],
    ]

    round_a = "round-a-survival"
    seed_dir = tmp_path / round_a / "seed_0"
    seed_dir.mkdir(parents=True)
    for i in range(3):
        replay = _make_replay(init, final_surv, sim_seed=i)
        (seed_dir / f"replay_{i}.json").write_text(json.dumps(replay))

    # Round B: collapse scenario (settlements die)
    final_coll = [
        [OCEAN, FOREST, FOREST, FOREST, OCEAN],
        [FOREST, RUIN, EMPTY, FOREST, OCEAN],
        [FOREST, RUIN, RUIN, FOREST, OCEAN],
        [FOREST, FOREST, FOREST, FOREST, OCEAN],
        [OCEAN, OCEAN, OCEAN, OCEAN, OCEAN],
    ]
    round_b = "round-b-collapse"
    seed_dir = tmp_path / round_b / "seed_0"
    seed_dir.mkdir(parents=True)
    for i in range(3):
        replay = _make_replay(init, final_coll, sim_seed=i + 10)
        (seed_dir / f"replay_{i}.json").write_text(json.dumps(replay))

    return str(tmp_path)


def test_build_transition_table(replay_dir):
    table = build_replay_transition_table(replay_dir, "round-a-survival", n_seeds=1)
    assert len(table) > 0
    # All distributions should sum to 1
    for ctx, dist in table.items():
        assert dist.shape == (NUM_CLASSES,)
        assert abs(dist.sum() - 1.0) < 1e-6


def test_survival_vs_collapse_tables_differ(replay_dir):
    table_surv = build_replay_transition_table(replay_dir, "round-a-survival", n_seeds=1)
    table_coll = build_replay_transition_table(replay_dir, "round-b-collapse", n_seeds=1)
    # Settlement contexts should have different outcomes
    common_contexts = set(table_surv.keys()) & set(table_coll.keys())
    assert len(common_contexts) > 0
    diffs = [np.abs(table_surv[c] - table_coll[c]).sum() for c in common_contexts]
    assert max(diffs) > 0.1  # significantly different


def test_build_scenario_library(replay_dir):
    library = build_replay_scenario_library(replay_dir)
    assert len(library) == 2
    assert "round-a-survival" in library
    assert "round-b-collapse" in library
    assert "transition_table" in library["round-a-survival"]
    assert "fingerprint" in library["round-a-survival"]


def test_predict_from_round_scenario(replay_dir):
    table = build_replay_transition_table(replay_dir, "round-a-survival", n_seeds=1)
    grid = [
        [OCEAN, FOREST, FOREST, FOREST, OCEAN],
        [FOREST, SETTLEMENT, SETTLEMENT, FOREST, OCEAN],
        [FOREST, SETTLEMENT, PORT, FOREST, OCEAN],
        [FOREST, FOREST, FOREST, FOREST, OCEAN],
        [OCEAN, OCEAN, OCEAN, OCEAN, OCEAN],
    ]
    pred = predict_from_round_scenario(grid, table)
    assert pred.shape == (5, 5, NUM_CLASSES)
    # All cells sum to 1
    assert np.allclose(pred.sum(axis=-1), 1.0, atol=1e-6)
    # Ocean cells should be one-hot class 0
    assert pred[0, 0, 0] > 0.99


def test_fingerprint_has_survival_rate(replay_dir):
    library = build_replay_scenario_library(replay_dir)
    fp_surv = library["round-a-survival"]["fingerprint"]
    fp_coll = library["round-b-collapse"]["fingerprint"]
    assert "survival_rate" in fp_surv
    assert fp_surv["survival_rate"] > fp_coll["survival_rate"]


def test_generate_all_scenarios_replay_only(replay_dir):
    library = build_replay_scenario_library(replay_dir)
    grid = [
        [OCEAN, FOREST, FOREST, FOREST, OCEAN],
        [FOREST, SETTLEMENT, SETTLEMENT, FOREST, OCEAN],
        [FOREST, SETTLEMENT, PORT, FOREST, OCEAN],
        [FOREST, FOREST, FOREST, FOREST, OCEAN],
        [OCEAN, OCEAN, OCEAN, OCEAN, OCEAN],
    ]
    scenarios = generate_all_scenarios(grid, library,
                                        include_v3=False, include_markov=False)
    assert len(scenarios) == 2  # one per round
    for s in scenarios:
        assert s.source == "replay"
        assert s.prediction.shape == (5, 5, NUM_CLASSES)
        assert s.uncertainty.shape == (5, 5)

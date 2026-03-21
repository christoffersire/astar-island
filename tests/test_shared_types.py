# tests/test_shared_types.py
"""Tests for shared_types.py — v7 data structures and constants."""
import numpy as np
import pytest
from shared_types import (
    Scenario, Observation, ScoredEnsemble,
    NUM_CLASSES, W, H, VP_SIZE, TERRAIN_TO_CLASS,
    OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN,
    DIRS8, is_dynamic, extract_context,
)


def test_scenario_defaults():
    pred = np.ones((H, W, NUM_CLASSES)) / NUM_CLASSES
    unc = np.zeros((H, W))
    s = Scenario(name="test", source="test", prediction=pred,
                 uncertainty=unc, fingerprint={})
    assert s.prior_weight == 1.0


def test_observation_fields():
    obs = Observation(vx=0, vy=0, vw=15, vh=15, grid=[[0]*15]*15)
    assert obs.seed_index == 0


def test_scored_ensemble():
    pred = np.ones((H, W, NUM_CLASSES)) / NUM_CLASSES
    unc = np.zeros((H, W))
    s = Scenario(name="t", source="t", prediction=pred,
                 uncertainty=unc, fingerprint={})
    se = ScoredEnsemble(scenarios=[s], weights=np.array([1.0]),
                        effective_count=1.0, best_idx=0, best_weight=1.0)
    assert se.effective_count == 1.0


def test_terrain_to_class_mapping():
    assert TERRAIN_TO_CLASS[OCEAN] == 0
    assert TERRAIN_TO_CLASS[PLAINS] == 0
    assert TERRAIN_TO_CLASS[EMPTY] == 0
    assert TERRAIN_TO_CLASS[SETTLEMENT] == 1
    assert TERRAIN_TO_CLASS[PORT] == 2
    assert TERRAIN_TO_CLASS[RUIN] == 3
    assert TERRAIN_TO_CLASS[FOREST] == 4
    assert TERRAIN_TO_CLASS[MOUNTAIN] == 5


def test_is_dynamic():
    assert not is_dynamic(OCEAN)
    assert not is_dynamic(MOUNTAIN)
    assert is_dynamic(SETTLEMENT)
    assert is_dynamic(FOREST)
    assert is_dynamic(EMPTY)
    assert is_dynamic(PLAINS)


def test_extract_context():
    # 5x5 grid: settlement at center, forests around, ocean at edge
    grid = [
        [OCEAN, OCEAN, OCEAN, OCEAN, OCEAN],
        [OCEAN, FOREST, FOREST, FOREST, OCEAN],
        [OCEAN, FOREST, SETTLEMENT, FOREST, OCEAN],
        [OCEAN, FOREST, FOREST, FOREST, OCEAN],
        [OCEAN, OCEAN, OCEAN, OCEAN, OCEAN],
    ]
    ctx = extract_context(grid, 2, 2)
    assert ctx == (1, 0, 8, False)  # settlement, 0 settl neighbors, 8 forest, not coastal
    # Forest next to ocean
    ctx2 = extract_context(grid, 1, 1)
    assert ctx2[3] is True  # is_coastal (adjacent to ocean)


def test_dirs8_count():
    assert len(DIRS8) == 8

import numpy as np
from core.types import (
    NUM_CLASSES, W, H, VP_SIZE,
    OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN,
    TERRAIN_TO_CLASS, DIRS8,
    MapAnalysis, Observation, PredictionResult,
)


def test_constants():
    assert NUM_CLASSES == 6
    assert W == 40 and H == 40
    assert VP_SIZE == 15


def test_terrain_to_class_maps_ocean_plains_empty_to_zero():
    assert TERRAIN_TO_CLASS[OCEAN] == 0
    assert TERRAIN_TO_CLASS[PLAINS] == 0
    assert TERRAIN_TO_CLASS[EMPTY] == 0


def test_terrain_to_class_maps_others():
    assert TERRAIN_TO_CLASS[SETTLEMENT] == 1
    assert TERRAIN_TO_CLASS[PORT] == 2
    assert TERRAIN_TO_CLASS[RUIN] == 3
    assert TERRAIN_TO_CLASS[FOREST] == 4
    assert TERRAIN_TO_CLASS[MOUNTAIN] == 5


def test_map_analysis_creation():
    ma = MapAnalysis(
        n_settlements=10, n_ports=2, n_forests=50,
        settlement_clusters=[3, 2, 1], all_isolated=False,
        coastal_settlements=4,
        terrain_distribution={0: 0.3, 4: 0.5},
        quadrant_balance=np.array([3, 2, 4, 1]),
    )
    assert ma.n_settlements == 10
    assert ma.all_isolated is False


def test_observation_defaults():
    obs = Observation(vx=0, vy=0, vw=15, vh=15, grid=[[0]*15]*15)
    assert obs.seed_index == 0


def test_prediction_result_defaults():
    pr = PredictionResult(predictions=[np.zeros((40, 40, 6))])
    assert pr.regime_detected is None
    assert pr.queries_used == 0
    assert pr.metadata == {}

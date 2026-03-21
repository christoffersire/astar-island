"""Tests for jax_scenarios.py — JAX gap-fill scenario generation."""
import json
import numpy as np
import pytest
from shared_types import NUM_CLASSES, SETTLEMENT, FOREST, OCEAN, PLAINS
from jax_scenarios import build_gap_fill_params, generate_jax_scenarios


def _jax_available():
    try:
        import jax
        return True
    except ImportError:
        return False


@pytest.fixture
def base_params():
    try:
        with open("optimized_params_v2.json") as f:
            data = json.load(f)
            return data.get("params", data)
    except FileNotFoundError:
        return {
            "raid_prob_base": 0.05, "global_stress_prob": 0.03,
            "winter_food_loss_base": 0.8, "expansion_prob": 0.05,
            "collapse_threshold": 1.0,
        }


def test_build_gap_fill_params(base_params):
    params = build_gap_fill_params(base_params, n_interpolation=5, n_extrapolation=2)
    assert len(params) == 7
    for p in params:
        assert isinstance(p, dict)
        for key in base_params:
            assert key in p


def test_build_gap_fill_params_vary_regime_keys(base_params):
    params = build_gap_fill_params(base_params, n_interpolation=3)
    raid_values = [p["raid_prob_base"] for p in params]
    assert len(set(raid_values)) > 1


@pytest.mark.skipif(not _jax_available(), reason="JAX not installed")
def test_generate_jax_scenarios(base_params):
    grid = [[PLAINS] * 10 for _ in range(10)]
    grid[5][5] = SETTLEMENT
    grid[0][0] = OCEAN
    params_list = build_gap_fill_params(base_params, n_interpolation=2, n_extrapolation=0)
    scenarios = generate_jax_scenarios(grid, base_params, params_list, n_sims_per=10)
    assert len(scenarios) == 2
    for s in scenarios:
        assert s.source == "jax"
        assert s.prediction.shape == (10, 10, NUM_CLASSES)

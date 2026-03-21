# tests/test_components_feature_lookup.py
import json
import numpy as np
import pytest
from core.types import NUM_CLASSES, H, W, SETTLEMENT, EMPTY, OCEAN, MOUNTAIN
from components.feature_lookup import (
    load_cache, extract_seeds, normalize_pred,
    build_feature_lookup, build_terrain_baseline, predict_feature_lookup,
)


def test_normalize_pred_floors_and_sums():
    pred = np.zeros((2, 2, 6))
    pred[0, 0, 0] = 1.0
    result = normalize_pred(pred)
    # Original behavior: max(MIN_PROB) then divide by sum.
    # Floored values may be slightly below MIN_PROB after renormalization.
    assert np.all(result > 0)
    np.testing.assert_allclose(result.sum(axis=-1), 1.0, atol=1e-6)


def test_build_feature_lookup_returns_dict():
    grid = np.full((H, W), EMPTY, dtype=int).tolist()
    gt = np.ones((H, W, NUM_CLASSES)) / NUM_CLASSES
    seeds = [{"initial_grid": grid, "ground_truth": gt, "round_id": "test"}]
    lookup = build_feature_lookup(seeds)
    assert isinstance(lookup, dict)
    assert len(lookup) > 0


def test_predict_feature_lookup_shape():
    grid = np.full((H, W), EMPTY, dtype=int).tolist()
    gt = np.ones((H, W, NUM_CLASSES)) / NUM_CLASSES
    seeds = [{"initial_grid": grid, "ground_truth": gt, "round_id": "test"}]
    lookup = build_feature_lookup(seeds)
    baseline = build_terrain_baseline(seeds)
    pred = predict_feature_lookup(grid, lookup, baseline)
    assert pred.shape == (H, W, NUM_CLASSES)
    np.testing.assert_allclose(pred.sum(axis=-1), 1.0, atol=1e-6)


@pytest.mark.skipif(
    not __import__("os").path.exists("data/ground_truth/cache.json"),
    reason="No ground truth cache available"
)
def test_load_real_cache():
    cache = load_cache("data/ground_truth/cache.json")
    seeds = extract_seeds(cache)
    assert len(seeds) > 0
    assert "initial_grid" in seeds[0]
    assert "ground_truth" in seeds[0]
    assert "round_id" in seeds[0]

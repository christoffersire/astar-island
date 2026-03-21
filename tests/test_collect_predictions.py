import os
import json
import tempfile
import numpy as np
import pytest

from core.types import H, W, NUM_CLASSES
from evaluation.collect_predictions import (
    collect_strategy_predictions,
    load_collected_predictions,
)


def test_collect_saves_npy_files(tmp_path):
    """Collect predictions for one strategy, verify .npy files created."""
    from strategies.v3_regime import V3Strategy

    output_dir = str(tmp_path / "predictions")
    meta = collect_strategy_predictions(
        strategy_cls=V3Strategy,
        cache_path="data/ground_truth/cache.json",
        output_dir=output_dir,
        n_folds=1,
        n_runs=1,
        budget=10,
    )
    assert len(meta) > 0
    for round_id, seeds in meta.items():
        for seed_idx, info in seeds.items():
            assert os.path.exists(info["prediction_path"])
            pred = np.load(info["prediction_path"])
            assert pred.shape == (H, W, NUM_CLASSES)
            assert np.allclose(pred.sum(axis=-1), 1.0, atol=0.01)


def test_load_collected_predictions(tmp_path):
    """Collect then load, verify round structure."""
    from strategies.v3_regime import V3Strategy

    output_dir = str(tmp_path / "predictions")
    collect_strategy_predictions(
        strategy_cls=V3Strategy,
        cache_path="data/ground_truth/cache.json",
        output_dir=output_dir,
        n_folds=1,
        n_runs=1,
        budget=10,
    )
    data = load_collected_predictions(
        predictions_dir=output_dir,
        cache_path="data/ground_truth/cache.json",
    )
    assert len(data) > 0
    for round_id, entry in data.items():
        assert "ground_truths" in entry
        assert "initial_grids" in entry
        assert "predictions" in entry
        assert "survival_rate" in entry
        assert V3Strategy.name in entry["predictions"]

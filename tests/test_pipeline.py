#!/usr/bin/env python3
"""Tests for pipeline.py — Task 5: Pipeline orchestrator."""

import numpy as np
import pytest
import sys
import os

# Ensure project root is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from bayesian_predictor import (
    BayesianGridPredictor,
    TERRAIN_TO_CLASS,
    NUM_CLASSES,
    OCEAN,
    PLAINS,
    SETTLEMENT,
    MOUNTAIN,
)
from pipeline import apply_cross_seed_pooling


# ── Helper ───────────────────────────────────────────────────────────────────

def _make_grid(fill=PLAINS, w=10, h=10):
    """Create a small grid filled with a single terrain type."""
    return [[fill] * w for _ in range(h)]


# ══════════════════════════════════════════════════════════════════════════════
# TestCrossSeedPooling
# ══════════════════════════════════════════════════════════════════════════════

class TestCrossSeedPooling:

    def test_cross_seed_update_affects_other_seeds(self):
        """Observation from seed 0 should influence seed 1 predictions
        after pooling."""
        grid = _make_grid(fill=PLAINS, w=10, h=10)
        # Place a settlement at (3,3)
        grid[3][3] = SETTLEMENT

        predictor0 = BayesianGridPredictor(grid)
        predictor1 = BayesianGridPredictor(grid)

        h, w = predictor0.h, predictor0.w

        # Record settlement prob for seed 1 at (3,3) before pooling
        prob_before = predictor1.cells[3][3].predict(floor=0.0)[
            TERRAIN_TO_CLASS[SETTLEMENT]
        ]

        # Observe SETTLEMENT at (3,3) on predictor 0
        obs = [[SETTLEMENT]]
        predictor0.observe(3, 3, 1, 1, obs)

        # Build shared_counts from seed 0's observation
        shared_counts = np.zeros((h, w, NUM_CLASSES), dtype=np.float64)
        per_seed_counts_0 = np.zeros((h, w, NUM_CLASSES), dtype=np.float64)
        per_seed_counts_1 = np.zeros((h, w, NUM_CLASSES), dtype=np.float64)

        cls = TERRAIN_TO_CLASS[SETTLEMENT]
        shared_counts[3, 3, cls] += 1.0
        per_seed_counts_0[3, 3, cls] += 1.0

        # Apply cross-seed pooling to seed 1
        apply_cross_seed_pooling(
            predictor1, shared_counts, seed_index=1,
            own_counts=per_seed_counts_1, pool_weight=0.3,
        )

        # Settlement prob should have increased
        prob_after = predictor1.cells[3][3].predict(floor=0.0)[cls]
        assert prob_after > prob_before, (
            f"Expected settlement prob to increase after pooling: "
            f"before={prob_before:.4f}, after={prob_after:.4f}"
        )

    def test_pool_weight_zero_no_effect(self):
        """With pool_weight=0, cross-seed pooling has no effect."""
        grid = _make_grid(fill=PLAINS, w=10, h=10)
        grid[3][3] = SETTLEMENT

        predictor = BayesianGridPredictor(grid)
        h, w = predictor.h, predictor.w

        # Record alpha before
        alpha_before = predictor.cells[3][3].alpha.copy()

        # Build shared_counts with some data from another seed
        shared_counts = np.zeros((h, w, NUM_CLASSES), dtype=np.float64)
        own_counts = np.zeros((h, w, NUM_CLASSES), dtype=np.float64)
        cls = TERRAIN_TO_CLASS[SETTLEMENT]
        shared_counts[3, 3, cls] += 5.0  # pretend other seeds observed this

        apply_cross_seed_pooling(
            predictor, shared_counts, seed_index=0,
            own_counts=own_counts, pool_weight=0.0,
        )

        # Alpha should be unchanged
        np.testing.assert_array_equal(
            predictor.cells[3][3].alpha, alpha_before,
            err_msg="pool_weight=0 should leave predictor unchanged",
        )


# ══════════════════════════════════════════════════════════════════════════════
# TestAdaptiveFloor
# ══════════════════════════════════════════════════════════════════════════════

class TestAdaptiveFloor:

    def test_adaptive_floor_range(self):
        """Predictions from predict_all_adaptive_floor should have
        min >= 0.005 and each cell should sum to 1.0."""
        grid = _make_grid(fill=PLAINS, w=10, h=10)
        grid[0][0] = OCEAN
        grid[5][5] = SETTLEMENT
        grid[9][9] = MOUNTAIN

        predictor = BayesianGridPredictor(grid)
        pred = predictor.predict_all_adaptive_floor(
            min_floor=0.005, max_floor=0.03
        )

        assert pred.shape == (10, 10, NUM_CLASSES)

        # Check normalisation
        np.testing.assert_allclose(
            pred.sum(axis=-1), 1.0, atol=1e-10,
            err_msg="Each cell should sum to 1.0",
        )

        # Check floor
        assert pred.min() >= 0.005 - 1e-10, (
            f"Minimum probability {pred.min():.6f} is below floor 0.005"
        )

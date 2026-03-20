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
from pipeline import apply_cross_seed_pooling, calibrate_priors_from_ground_truth
from feature_predictor import weighted_kl_score, NUM_CLASSES as FP_NUM_CLASSES
from bayesian_predictor import FOREST, PORT, RUIN, EMPTY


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


# ══════════════════════════════════════════════════════════════════════════════
# TestCalibration (Task 7)
# ══════════════════════════════════════════════════════════════════════════════

class TestCalibration:

    def test_calibrate_produces_valid_priors(self):
        """calibrate_priors_from_ground_truth should return a dict of valid
        alpha arrays with 6 positive elements."""
        # Create 10x10 grid with ocean, settlement, forest, mountain
        grid = _make_grid(fill=PLAINS, w=10, h=10)
        # Ocean border on top row
        for x in range(10):
            grid[0][x] = OCEAN
        # Settlements in centre
        grid[3][3] = SETTLEMENT
        grid[4][4] = SETTLEMENT
        # Forest patch
        grid[6][6] = FOREST
        grid[6][7] = FOREST
        grid[7][6] = FOREST
        # Mountain corner
        grid[9][9] = MOUNTAIN

        # Create fake ground truth: peaked distributions, normalised
        rng = np.random.default_rng(123)
        gt = np.zeros((10, 10, NUM_CLASSES), dtype=np.float64)
        for y in range(10):
            for x in range(10):
                terrain = grid[y][x]
                if terrain == OCEAN:
                    gt[y, x] = [0.95, 0.01, 0.01, 0.01, 0.01, 0.01]
                elif terrain == MOUNTAIN:
                    gt[y, x] = [0.01, 0.01, 0.01, 0.01, 0.01, 0.95]
                elif terrain == SETTLEMENT:
                    gt[y, x] = [0.1, 0.6, 0.1, 0.05, 0.1, 0.05]
                elif terrain == FOREST:
                    gt[y, x] = [0.05, 0.05, 0.02, 0.08, 0.75, 0.05]
                else:
                    gt[y, x] = [0.5, 0.15, 0.05, 0.1, 0.15, 0.05]
                # Ensure normalised
                gt[y, x] /= gt[y, x].sum()

        priors = calibrate_priors_from_ground_truth(grid, gt)

        # Assert: returns dict
        assert isinstance(priors, dict)

        # Assert: non-empty
        assert len(priors) > 0, "Should produce at least one bucket"

        # Assert: all values have 6 positive elements
        for key, alpha in priors.items():
            alpha_arr = np.asarray(alpha)
            assert alpha_arr.shape == (NUM_CLASSES,), (
                f"Alpha for key {key} has wrong shape: {alpha_arr.shape}"
            )
            assert np.all(alpha_arr > 0), (
                f"Alpha for key {key} has non-positive elements: {alpha_arr}"
            )


# ══════════════════════════════════════════════════════════════════════════════
# TestEndToEnd (Task 8)
# ══════════════════════════════════════════════════════════════════════════════

class TestEndToEnd:

    def test_full_prediction_format(self):
        """Full pipeline prediction on a 40x40 grid should produce valid output."""
        # Create 40x40 grid with ocean border, settlements, forest, mountain
        grid = [[PLAINS] * 40 for _ in range(40)]

        # Ocean border
        for x in range(40):
            grid[0][x] = OCEAN
            grid[39][x] = OCEAN
        for y in range(40):
            grid[y][0] = OCEAN
            grid[y][39] = OCEAN

        # Settlements in interior
        grid[10][10] = SETTLEMENT
        grid[10][11] = SETTLEMENT
        grid[11][10] = SETTLEMENT
        grid[15][20] = SETTLEMENT
        grid[20][15] = PORT

        # Forest patch
        for y in range(25, 30):
            for x in range(25, 30):
                grid[y][x] = FOREST

        # Mountain area
        grid[35][35] = MOUNTAIN
        grid[35][36] = MOUNTAIN
        grid[36][35] = MOUNTAIN

        # Create predictor and observe 3 viewports
        predictor = BayesianGridPredictor(grid)

        # Simulate 3 viewport observations (using initial grid as "observed"
        # terrain, which is a valid simplification for format testing)
        viewports = [
            (5, 5, 15, 15),
            (10, 10, 15, 15),
            (20, 20, 15, 15),
        ]
        for vx, vy, vw, vh in viewports:
            # Build observation grid from initial grid (simple test scenario)
            obs = []
            for dy in range(vh):
                row = []
                for dx in range(vw):
                    gy, gx = vy + dy, vx + dx
                    if 0 <= gy < 40 and 0 <= gx < 40:
                        row.append(grid[gy][gx])
                    else:
                        row.append(0)
                obs.append(row)
            predictor.observe(vx, vy, vw, vh, obs)

        # Generate prediction with adaptive floor
        prediction = predictor.predict_all_adaptive_floor(
            min_floor=0.005, max_floor=0.03
        )

        # Assert: shape (40, 40, 6)
        assert prediction.shape == (40, 40, NUM_CLASSES), (
            f"Expected shape (40, 40, {NUM_CLASSES}), got {prediction.shape}"
        )

        # Assert: sums to 1.0
        np.testing.assert_allclose(
            prediction.sum(axis=-1), 1.0, atol=1e-10,
            err_msg="Each cell prediction should sum to 1.0",
        )

        # Assert: min >= 0.005
        assert prediction.min() >= 0.005 - 1e-10, (
            f"Minimum probability {prediction.min():.6f} is below floor 0.005"
        )

        # Assert: ocean cells dominated by class 0
        ocean_class_0 = prediction[0, 5, 0]  # top border cell
        assert ocean_class_0 > 0.5, (
            f"Ocean cell should be dominated by class 0, got {ocean_class_0:.4f}"
        )

        # Assert: mountain cells dominated by class 5
        mtn_class_5 = prediction[35, 35, 5]
        assert mtn_class_5 > 0.5, (
            f"Mountain cell should be dominated by class 5, got {mtn_class_5:.4f}"
        )

        # Assert: can convert to list for JSON submission
        as_list = prediction.tolist()
        assert isinstance(as_list, list)
        assert len(as_list) == 40
        assert len(as_list[0]) == 40
        assert len(as_list[0][0]) == NUM_CLASSES

    def test_scoring_function_compatible(self):
        """weighted_kl_score should return a value in [0, 100] and reward
        good predictions."""
        # Create fake gt and prediction (10x10)
        rng = np.random.default_rng(99)
        gt = np.zeros((10, 10, NUM_CLASSES), dtype=np.float64)
        for y in range(10):
            for x in range(10):
                raw = rng.dirichlet(np.ones(NUM_CLASSES))
                gt[y, x] = raw

        # Good prediction: close to GT
        good_pred = gt.copy()
        # Add small noise and renormalise
        good_pred += rng.uniform(0, 0.02, good_pred.shape)
        good_pred /= good_pred.sum(axis=-1, keepdims=True)

        # Bad prediction: uniform
        bad_pred = np.full((10, 10, NUM_CLASSES), 1.0 / NUM_CLASSES)

        good_score = weighted_kl_score(gt, good_pred)
        bad_score = weighted_kl_score(gt, bad_pred)

        # Assert: scores in [0, 100]
        assert 0 <= good_score <= 100, f"Good score {good_score} out of [0,100]"
        assert 0 <= bad_score <= 100, f"Bad score {bad_score} out of [0,100]"

        # Assert: good prediction scores > 50
        assert good_score > 50, (
            f"Good prediction should score > 50, got {good_score:.2f}"
        )

        # Assert: good prediction scores better than bad
        assert good_score > bad_score, (
            f"Good prediction ({good_score:.2f}) should beat bad ({bad_score:.2f})"
        )

#!/usr/bin/env python3
"""Tests for bayesian_predictor.py — Tasks 1, 2, and 3."""

import numpy as np
import pytest
import sys
import os

# Ensure project root is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from bayesian_predictor import (
    DirichletCell,
    NUM_CLASSES,
    W,
    H,
    OCEAN,
    PLAINS,
    EMPTY,
    SETTLEMENT,
    PORT,
    RUIN,
    FOREST,
    MOUNTAIN,
    TERRAIN_TO_CLASS,
    compute_cell_context,
    get_prior_alpha,
    BayesianGridPredictor,
)


# ══════════════════════════════════════════════════════════════════════════════
# Task 1: DirichletCell tests
# ══════════════════════════════════════════════════════════════════════════════

class TestDirichletCell:

    def test_init_and_predict(self):
        """Prior-only prediction should be normalised and match prior proportions."""
        alpha = np.array([2.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        cell = DirichletCell(alpha)
        pred = cell.predict(floor=0.0)

        assert pred.shape == (NUM_CLASSES,)
        np.testing.assert_allclose(pred.sum(), 1.0, atol=1e-10)

        # Class 0 should have the highest probability (alpha=2 vs 1)
        assert pred[0] > pred[1]

    def test_update_shifts_posterior(self):
        """Observing class 3 should increase its predicted probability."""
        alpha = np.ones(NUM_CLASSES)
        cell = DirichletCell(alpha)
        prob_before = cell.predict(floor=0.0)[3]

        cell.update(3)
        prob_after = cell.predict(floor=0.0)[3]

        assert prob_after > prob_before

    def test_update_batch(self):
        """Batch update should produce the same result as multiple single updates."""
        alpha = np.ones(NUM_CLASSES)

        cell_single = DirichletCell(alpha.copy())
        cell_single.update(0)
        cell_single.update(0)
        cell_single.update(3)

        cell_batch = DirichletCell(alpha.copy())
        cell_batch.update_batch(np.array([2, 0, 0, 1, 0, 0]))

        np.testing.assert_allclose(cell_single.alpha, cell_batch.alpha)
        assert cell_single.n_observations == cell_batch.n_observations == 3

    def test_floor_enforcement(self):
        """No predicted probability should be below the floor; still normalised."""
        # Strongly peaked prior
        alpha = np.array([100.0, 0.01, 0.01, 0.01, 0.01, 0.01])
        cell = DirichletCell(alpha)
        pred = cell.predict(floor=0.01)

        assert pred.min() >= 0.01 - 1e-10
        np.testing.assert_allclose(pred.sum(), 1.0, atol=1e-10)

    def test_entropy(self):
        """Uniform distribution should have higher entropy than peaked one."""
        uniform_cell = DirichletCell(np.ones(NUM_CLASSES))
        peaked_cell = DirichletCell(np.array([100.0, 0.01, 0.01, 0.01, 0.01, 0.01]))

        assert uniform_cell.entropy() > peaked_cell.entropy()

    def test_n_observations_tracking(self):
        """n_observations should track total evidence received."""
        cell = DirichletCell(np.ones(NUM_CLASSES))
        assert cell.n_observations == 0

        cell.update(1)
        assert cell.n_observations == 1

        cell.update_batch(np.array([3, 0, 0, 2, 0, 0]))
        assert cell.n_observations == 6  # 1 + 5


# ══════════════════════════════════════════════════════════════════════════════
# Task 2: Context and prior factory tests
# ══════════════════════════════════════════════════════════════════════════════

def _make_grid(fill=OCEAN, w=W, h=H):
    """Create a grid filled with a single terrain type."""
    return [[fill] * w for _ in range(h)]


class TestComputeCellContext:

    def test_ocean_interior(self):
        """Interior ocean cell: all neighbours are ocean."""
        grid = _make_grid(OCEAN)
        ctx = compute_cell_context(grid, 5, 5)

        assert ctx["adjacent_ocean"] == 8
        assert ctx["adjacent_forests"] == 0
        assert ctx["is_coastal"] is True  # adjacent to ocean counts as coastal
        assert ctx["is_isolated"] is True  # no settlements anywhere

    def test_settlement_with_forests(self):
        """Settlement surrounded by forest should have high adj_forests."""
        grid = _make_grid(FOREST)
        grid[5][5] = SETTLEMENT
        ctx = compute_cell_context(grid, 5, 5)

        assert ctx["adjacent_forests"] == 8
        assert ctx["adjacent_settlements"] == 0
        assert ctx["dist_to_nearest_settlement"] == max(W, H)  # no other settlement
        assert ctx["is_isolated"] is True

    def test_nearby_settlement_count(self):
        """Settlements within radius 5 should be counted."""
        grid = _make_grid(PLAINS)
        grid[5][5] = SETTLEMENT
        grid[5][8] = SETTLEMENT  # distance 3
        grid[5][10] = SETTLEMENT  # distance 5
        grid[5][12] = SETTLEMENT  # distance 7, outside radius

        ctx = compute_cell_context(grid, 5, 5)
        assert ctx["nearby_settlement_count"] == 2  # (5,8) and (5,10)
        assert ctx["dist_to_nearest_settlement"] == 3
        assert ctx["is_isolated"] is False

    def test_corner_cell(self):
        """Corner cell at (0,0) should handle boundary correctly."""
        grid = _make_grid(PLAINS)
        grid[0][0] = SETTLEMENT
        ctx = compute_cell_context(grid, 0, 0)

        # Only 3 neighbours for a corner cell
        total_adj = (
            ctx["adjacent_forests"]
            + ctx["adjacent_ocean"]
            + ctx["adjacent_settlements"]
            + ctx["adjacent_mountains"]
        )
        # Should be at most 3 (since remainder are plains, not counted above)
        assert total_adj <= 3


class TestGetPriorAlpha:

    def test_ocean_prior(self):
        """Ocean cells should get a very strong class-0 prior."""
        ctx = {"adjacent_forests": 0, "adjacent_ocean": 8,
               "adjacent_settlements": 0, "adjacent_mountains": 0,
               "is_coastal": True, "dist_to_nearest_settlement": 40,
               "nearby_settlement_count": 0, "is_isolated": True}
        alpha = get_prior_alpha(OCEAN, ctx)
        assert alpha[0] == 50.0
        assert alpha.sum() > 50.0

    def test_mountain_prior(self):
        """Mountain cells should get a very strong class-5 prior."""
        ctx = {"adjacent_forests": 0, "adjacent_ocean": 0,
               "adjacent_settlements": 0, "adjacent_mountains": 8,
               "is_coastal": False, "dist_to_nearest_settlement": 40,
               "nearby_settlement_count": 0, "is_isolated": True}
        alpha = get_prior_alpha(MOUNTAIN, ctx)
        assert alpha[5] == 50.0

    def test_settlement_isolated_prior(self):
        """Isolated settlement should get extra settlement class weight."""
        ctx_iso = {"adjacent_forests": 0, "adjacent_ocean": 0,
                   "adjacent_settlements": 0, "adjacent_mountains": 0,
                   "is_coastal": False, "dist_to_nearest_settlement": 40,
                   "nearby_settlement_count": 0, "is_isolated": True}
        ctx_not_iso = {"adjacent_forests": 0, "adjacent_ocean": 0,
                       "adjacent_settlements": 0, "adjacent_mountains": 0,
                       "is_coastal": False, "dist_to_nearest_settlement": 2,
                       "nearby_settlement_count": 3, "is_isolated": False}
        alpha_iso = get_prior_alpha(SETTLEMENT, ctx_iso)
        alpha_not_iso = get_prior_alpha(SETTLEMENT, ctx_not_iso)

        # Isolated settlement should have higher settlement class weight
        assert alpha_iso[1] > alpha_not_iso[1]

    def test_plains_near_settlement(self):
        """Plains near a settlement should have more settlement class weight."""
        ctx_near = {"adjacent_forests": 0, "adjacent_ocean": 0,
                    "adjacent_settlements": 1, "adjacent_mountains": 0,
                    "is_coastal": False, "dist_to_nearest_settlement": 1,
                    "nearby_settlement_count": 1, "is_isolated": False}
        ctx_far = {"adjacent_forests": 0, "adjacent_ocean": 0,
                   "adjacent_settlements": 0, "adjacent_mountains": 0,
                   "is_coastal": False, "dist_to_nearest_settlement": 10,
                   "nearby_settlement_count": 0, "is_isolated": True}
        alpha_near = get_prior_alpha(PLAINS, ctx_near)
        alpha_far = get_prior_alpha(PLAINS, ctx_far)

        # Near settlement: higher settlement class weight
        assert alpha_near[1] > alpha_far[1]

    def test_ruin_prior(self):
        """Ruin prior should favour ruin and forest classes."""
        ctx = {"adjacent_forests": 2, "adjacent_ocean": 0,
               "adjacent_settlements": 0, "adjacent_mountains": 0,
               "is_coastal": False, "dist_to_nearest_settlement": 5,
               "nearby_settlement_count": 0, "is_isolated": True}
        alpha = get_prior_alpha(RUIN, ctx)
        assert alpha[3] >= 1.0  # ruin class
        assert alpha[4] >= 1.0  # forest class

    def test_fallback_uniform(self):
        """Unknown terrain code should give uniform prior."""
        ctx = {"adjacent_forests": 0, "adjacent_ocean": 0,
               "adjacent_settlements": 0, "adjacent_mountains": 0,
               "is_coastal": False, "dist_to_nearest_settlement": 40,
               "nearby_settlement_count": 0, "is_isolated": True}
        alpha = get_prior_alpha(999, ctx)
        np.testing.assert_array_equal(alpha, np.ones(NUM_CLASSES))

    def test_port_prior(self):
        """Port should have strongest weight on port class."""
        ctx = {"adjacent_forests": 0, "adjacent_ocean": 3,
               "adjacent_settlements": 1, "adjacent_mountains": 0,
               "is_coastal": True, "dist_to_nearest_settlement": 1,
               "nearby_settlement_count": 1, "is_isolated": False}
        alpha = get_prior_alpha(PORT, ctx)
        assert alpha[2] == max(alpha)  # port class should dominate

    def test_all_priors_positive(self):
        """Every prior vector should have all-positive entries."""
        terrains = [OCEAN, MOUNTAIN, SETTLEMENT, PORT, PLAINS, EMPTY,
                    FOREST, RUIN, 999]
        ctx = {"adjacent_forests": 1, "adjacent_ocean": 1,
               "adjacent_settlements": 1, "adjacent_mountains": 1,
               "is_coastal": True, "dist_to_nearest_settlement": 3,
               "nearby_settlement_count": 2, "is_isolated": False}
        for t in terrains:
            alpha = get_prior_alpha(t, ctx)
            assert (alpha > 0).all(), f"Terrain {t} has non-positive alpha: {alpha}"


# ══════════════════════════════════════════════════════════════════════════════
# Task 3: BayesianGridPredictor tests
# ══════════════════════════════════════════════════════════════════════════════

class TestBayesianGridPredictor:

    def test_init_creates_cells(self):
        """Ocean cell should have a strong class-0 prior."""
        grid = _make_grid(OCEAN)
        predictor = BayesianGridPredictor(grid)

        cell = predictor.cells[5][5]
        pred = cell.predict(floor=0.0)
        assert pred[0] > 0.9  # class 0 dominates for ocean

    def test_predict_all_shape_and_normalization(self):
        """predict_all should return (H, W, 6) with rows summing to 1."""
        grid = _make_grid(PLAINS)
        # Place a few features
        grid[5][5] = SETTLEMENT
        grid[10][10] = FOREST
        grid[0][0] = OCEAN

        predictor = BayesianGridPredictor(grid)
        pred = predictor.predict_all(floor=0.01)

        assert pred.shape == (H, W, NUM_CLASSES)
        np.testing.assert_allclose(pred.sum(axis=-1), 1.0, atol=1e-10)
        assert pred.min() >= 0.01 - 1e-10

    def test_observe_updates_cells(self):
        """Observing FOREST at a settlement cell should increase forest prob."""
        grid = _make_grid(PLAINS)
        grid[5][5] = SETTLEMENT

        predictor = BayesianGridPredictor(grid)
        prob_forest_before = predictor.cells[5][5].predict(floor=0.0)[4]

        # Observe forest (terrain code 4) at cell (5, 5)
        obs = [[FOREST]]
        predictor.observe(5, 5, 1, 1, obs)

        prob_forest_after = predictor.cells[5][5].predict(floor=0.0)[4]
        assert prob_forest_after > prob_forest_before

    def test_uncertainty_map(self):
        """Ocean cells should have lower uncertainty than settlement cells."""
        grid = _make_grid(OCEAN)
        grid[20][20] = SETTLEMENT

        predictor = BayesianGridPredictor(grid)
        ent_map = predictor.get_uncertainty_map()

        assert ent_map.shape == (H, W)
        assert ent_map[5][5] < ent_map[20][20]  # ocean < settlement

    def test_observe_does_not_affect_outside_viewport(self):
        """Cells outside the viewport should be unchanged after observe."""
        grid = _make_grid(PLAINS)
        predictor = BayesianGridPredictor(grid)

        # Record alpha of cell (0, 0) before observation
        alpha_before = predictor.cells[0][0].alpha.copy()

        # Observe a 2x2 viewport at (10, 10)
        obs = [[FOREST, FOREST], [FOREST, FOREST]]
        predictor.observe(10, 10, 2, 2, obs)

        alpha_after = predictor.cells[0][0].alpha
        np.testing.assert_array_equal(alpha_before, alpha_after)

    def test_predict_all_adaptive_floor(self):
        """Adaptive-floor prediction should produce valid probabilities."""
        grid = _make_grid(PLAINS)
        grid[5][5] = OCEAN  # high confidence cell

        predictor = BayesianGridPredictor(grid)
        pred = predictor.predict_all_adaptive_floor(min_floor=0.005, max_floor=0.03)

        assert pred.shape == (H, W, NUM_CLASSES)
        np.testing.assert_allclose(pred.sum(axis=-1), 1.0, atol=1e-10)
        # All probabilities should be non-negative
        assert pred.min() >= 0.0

    def test_calibrated_priors(self):
        """Calibrated priors should override default priors."""
        grid = _make_grid(OCEAN)
        # Calibrated priors use tuple key: (terrain, dist_bucket, adj_forests, is_coastal)
        ctx = compute_cell_context(grid, 5, 5)
        bucket = (int(OCEAN), min(ctx['dist_to_nearest_settlement'], 10),
                  ctx['adjacent_forests'], ctx['is_coastal'])
        custom = {bucket: [10.0, 5.0, 5.0, 5.0, 5.0, 5.0]}
        predictor = BayesianGridPredictor(grid, calibrated_priors=custom)

        # With custom prior, class 0 is less dominant than default (50)
        pred = predictor.cells[5][5].predict(floor=0.0)
        assert pred[0] < 0.5  # 10/35 ~ 0.286, much less than default 50/50.05

    def test_cell_confidence(self):
        """Confidence should increase with more evidence."""
        cell_weak = DirichletCell(np.ones(NUM_CLASSES))
        cell_strong = DirichletCell(np.ones(NUM_CLASSES) * 100)

        conf_weak = BayesianGridPredictor._cell_confidence(cell_weak)
        conf_strong = BayesianGridPredictor._cell_confidence(cell_strong)

        assert 0.0 <= conf_weak <= 1.0
        assert 0.0 <= conf_strong <= 1.0
        assert conf_strong > conf_weak

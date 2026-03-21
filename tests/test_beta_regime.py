import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from beta_regime import BetaRegimeEstimator


class TestBetaRegimeEstimator:

    def test_initial_state(self):
        est = BetaRegimeEstimator(mu_surv=0.40, mu_coll=0.04)
        assert est.alpha == 2.0
        assert est.beta == 2.0
        assert est.mean() == pytest.approx(0.5)

    def test_blend_weight_clipping(self):
        est = BetaRegimeEstimator(mu_surv=0.40, mu_coll=0.04, gamma=1.0)
        assert est.blend_weight() == pytest.approx(1.0)

    def test_gamma_scaling(self):
        est = BetaRegimeEstimator(mu_surv=0.40, mu_coll=0.04, gamma=1.3)
        # Force theta to specific value by setting alpha/beta
        est.alpha = 7.0  # theta = 7/107 ≈ 0.065
        est.beta = 100.0
        raw_w = (est.mean() - 0.04) / (0.40 - 0.04)
        expected = max(0, min(1, raw_w)) ** 1.3
        assert est.blend_weight() == pytest.approx(expected, abs=0.001)

    def test_pure_survival_observations(self):
        est = BetaRegimeEstimator(mu_surv=0.40, mu_coll=0.04)
        est.update(n_survived=10, n_collapsed=0, n_in_viewport=10)
        assert est.mean() > 0.5

    def test_pure_collapse_observations(self):
        est = BetaRegimeEstimator(mu_surv=0.40, mu_coll=0.04)
        initial_blend = est.blend_weight()
        est.update(n_survived=0, n_collapsed=10, n_in_viewport=10)
        # After observing only collapses, blend weight must drop significantly
        assert est.blend_weight() < initial_blend
        assert est.mean() < 0.5

    def test_no_settlements_no_change(self):
        est = BetaRegimeEstimator(mu_surv=0.40, mu_coll=0.04)
        alpha_before = est.alpha
        est.update(n_survived=0, n_collapsed=0, n_in_viewport=0)
        assert est.alpha == alpha_before

    def test_sqrt_discount(self):
        est = BetaRegimeEstimator(mu_surv=0.40, mu_coll=0.04)
        est.update(n_survived=9, n_collapsed=0, n_in_viewport=9)
        expected_alpha = 2.0 + 9 * (1.0 / 3.0)
        assert est.alpha == pytest.approx(expected_alpha)

    def test_equal_mu_returns_half(self):
        est = BetaRegimeEstimator(mu_surv=0.04, mu_coll=0.04)
        assert est.blend_weight() == pytest.approx(0.5)


class TestUpdateFromViewport:

    def test_settlement_survived(self):
        est = BetaRegimeEstimator(mu_surv=0.40, mu_coll=0.04)
        initial_grid = [[11, 11, 11], [11, 1, 11], [11, 11, 11]]
        obs_grid = [[11, 11, 11], [11, 1, 11], [11, 11, 11]]
        est.update_from_viewport(obs_grid, initial_grid, vx=0, vy=0, vw=3, vh=3)
        assert est.alpha == pytest.approx(3.0)
        assert est.beta == pytest.approx(2.0)

    def test_settlement_collapsed(self):
        est = BetaRegimeEstimator(mu_surv=0.40, mu_coll=0.04)
        initial_grid = [[11, 11, 11], [11, 1, 11], [11, 11, 11]]
        obs_grid = [[11, 11, 11], [11, 4, 11], [11, 11, 11]]
        est.update_from_viewport(obs_grid, initial_grid, vx=0, vy=0, vw=3, vh=3)
        assert est.alpha == pytest.approx(2.0)
        assert est.beta == pytest.approx(3.0)

    def test_port_counts_as_settlement(self):
        est = BetaRegimeEstimator(mu_surv=0.40, mu_coll=0.04)
        initial_grid = [[2, 11], [11, 11]]
        obs_grid = [[2, 11], [11, 11]]
        est.update_from_viewport(obs_grid, initial_grid, vx=0, vy=0, vw=2, vh=2)
        assert est.alpha == pytest.approx(3.0)

    def test_non_settlement_cells_ignored(self):
        est = BetaRegimeEstimator(mu_surv=0.40, mu_coll=0.04)
        initial_grid = [[11, 4, 10], [0, 5, 11]]
        obs_grid = [[1, 1, 10], [1, 5, 4]]
        est.update_from_viewport(obs_grid, initial_grid, vx=0, vy=0, vw=3, vh=2)
        assert est.alpha == pytest.approx(2.0)
        assert est.beta == pytest.approx(2.0)

    def test_viewport_offset(self):
        est = BetaRegimeEstimator(mu_surv=0.40, mu_coll=0.04)
        initial_grid = [[11]*5 for _ in range(5)]
        initial_grid[3][3] = 1
        obs_grid = [[11, 11, 11], [11, 1, 11], [11, 11, 11]]
        est.update_from_viewport(obs_grid, initial_grid, vx=2, vy=2, vw=3, vh=3)
        assert est.alpha == pytest.approx(3.0)

# tests/test_components_regime_detection.py
import numpy as np
from core.types import SETTLEMENT, PORT, EMPTY, H, W
from components.regime_detection import (
    classify_round_regime,
    detect_regime_from_observations,
    select_regime_detection_viewports,
    BetaRegimeEstimator,
)


def test_classify_survival():
    grid = np.full((H, W), EMPTY, dtype=int).tolist()
    grid[5][5] = SETTLEMENT
    gt = np.zeros((H, W, 6))
    gt[:, :, 0] = 1.0
    gt[5, 5, 1] = 0.4
    gt[5, 5, 0] = 0.6
    seeds = [{"initial_grid": grid, "ground_truth": gt, "round_id": "test"}]
    regime, _ = classify_round_regime(seeds)
    assert regime == "survival"


def test_classify_collapse():
    grid = np.full((H, W), EMPTY, dtype=int).tolist()
    grid[5][5] = SETTLEMENT
    gt = np.zeros((H, W, 6))
    gt[:, :, 0] = 1.0
    gt[5, 5, 1] = 0.02
    gt[5, 5, 0] = 0.98
    seeds = [{"initial_grid": grid, "ground_truth": gt, "round_id": "test"}]
    regime, _ = classify_round_regime(seeds)
    assert regime == "collapse"


def test_detect_regime_from_observations():
    grid = np.full((H, W), EMPTY, dtype=int).tolist()
    grid[5][5] = SETTLEMENT
    grid[6][5] = SETTLEMENT
    obs = [{"vx": 0, "vy": 0, "vw": 15, "vh": 15,
            "grid": [[EMPTY]*15 for _ in range(15)]}]
    regime, confidence, stats = detect_regime_from_observations(obs, grid)
    assert regime in ("survival", "collapse")
    assert isinstance(confidence, float)
    assert isinstance(stats, dict)


def test_select_viewports_returns_tuples():
    grid = np.full((H, W), EMPTY)
    grid[10, 10] = SETTLEMENT
    grid[30, 30] = SETTLEMENT
    viewports = select_regime_detection_viewports(grid, n_viewports=2)
    assert len(viewports) <= 2
    for vp in viewports:
        assert len(vp) == 4


def test_beta_regime_estimator():
    est = BetaRegimeEstimator(mu_surv=0.40, mu_coll=0.04)
    est.update(10, 0, 10)
    assert est.mean() > 0.5
    assert est.blend_weight() > 0.5


def test_beta_regime_collapse():
    est = BetaRegimeEstimator(mu_surv=0.40, mu_coll=0.04)
    est.update(0, 10, 10)
    assert est.mean() < 0.3
    assert est.blend_weight() < 0.3

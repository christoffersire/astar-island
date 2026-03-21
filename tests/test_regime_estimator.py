# tests/test_regime_estimator.py
import numpy as np
import pytest
from components.regime_estimator import RegimeEstimate


def test_regime_estimate_fields():
    est = RegimeEstimate(
        survival_rate=0.35,
        confidence=0.7,
        feature_contributions={"ports": -0.3, "settlements": -0.05},
        method="map_prior",
    )
    assert est.survival_rate == 0.35
    assert est.confidence == 0.7
    assert est.method == "map_prior"
    assert "ports" in est.feature_contributions


from components.regime_estimator import MapPriorModel


@pytest.mark.skipif(
    not __import__("os").path.exists("data/ground_truth/cache.json"),
    reason="No ground truth cache available",
)
def test_map_prior_model_fit_and_predict():
    model = MapPriorModel(cache_path="data/ground_truth/cache.json")
    model.fit()
    assert model.fitted
    from components.feature_lookup import load_cache, extract_seeds

    cache = load_cache("data/ground_truth/cache.json")
    seeds = extract_seeds(cache)
    grid = np.array(seeds[0]["initial_grid"])
    estimate = model.predict(grid)
    assert isinstance(estimate, RegimeEstimate)
    assert 0.0 <= estimate.survival_rate <= 1.0
    assert 0.0 <= estimate.confidence <= 1.0
    assert estimate.method == "map_prior"
    assert len(estimate.feature_contributions) > 0


@pytest.mark.skipif(
    not __import__("os").path.exists("data/ground_truth/cache.json"),
    reason="No ground truth cache available",
)
def test_map_prior_model_loo_accuracy():
    """LOO predictions should correlate with actual survival rates."""
    model = MapPriorModel(cache_path="data/ground_truth/cache.json")
    model.fit()
    predictions = []
    actuals = []
    for rid, actual_surv in model.round_survival_rates_.items():
        model_loo = MapPriorModel(cache_path="data/ground_truth/cache.json")
        model_loo.fit(exclude_rounds=[rid])
        grid = model.round_grids_[rid]
        est = model_loo.predict(grid)
        predictions.append(est.survival_rate)
        actuals.append(actual_surv)
    corr = np.corrcoef(predictions, actuals)[0, 1]
    assert corr > 0.3, f"LOO correlation too low: {corr:.3f}"


# ── BayesianRefiner tests ────────────────────────────────────────────────────

from components.regime_estimator import BayesianRefiner


def test_bayesian_refiner_init_from_prior():
    prior = RegimeEstimate(survival_rate=0.35, confidence=0.7, method="map_prior")
    refiner = BayesianRefiner(prior)
    assert abs(refiner.beta_estimator.mean() - 0.35) < 0.1


def test_bayesian_refiner_update_shifts_estimate():
    prior = RegimeEstimate(survival_rate=0.5, confidence=0.5, method="map_prior")
    refiner = BayesianRefiner(prior)
    initial_before = refiner.beta_estimator.mean()
    from core.types import SETTLEMENT, EMPTY, RUIN, H, W

    grid = np.full((H, W), EMPTY, dtype=int).tolist()
    grid[5][5] = SETTLEMENT
    grid[6][6] = SETTLEMENT
    grid[7][7] = SETTLEMENT
    obs = [
        {
            "vx": 0,
            "vy": 0,
            "vw": 15,
            "vh": 15,
            "grid": [
                [
                    RUIN if (x, y) in [(5, 5), (6, 6), (7, 7)] else EMPTY
                    for x in range(15)
                ]
                for y in range(15)
            ],
        }
    ]
    updated = refiner.update(obs, grid)
    assert updated.survival_rate < initial_before
    assert updated.method == "observation_refined"


def test_bayesian_refiner_blend_weight_range():
    prior = RegimeEstimate(survival_rate=0.3, confidence=0.8, method="map_prior")
    refiner = BayesianRefiner(prior)
    w = refiner.blend_weight()
    assert 0.0 <= w <= 1.0


# ── ContinuousRegimeEstimator tests ─────────────────────────────────────────

from components.regime_estimator import ContinuousRegimeEstimator


@pytest.mark.skipif(
    not __import__("os").path.exists("data/ground_truth/cache.json"),
    reason="No ground truth cache available",
)
def test_continuous_regime_estimator_estimate_from_map():
    estimator = ContinuousRegimeEstimator(cache_path="data/ground_truth/cache.json")
    from components.feature_lookup import load_cache, extract_seeds

    cache = load_cache("data/ground_truth/cache.json")
    seeds = extract_seeds(cache)
    grid = np.array(seeds[0]["initial_grid"])
    estimate = estimator.estimate_from_map(grid)
    assert isinstance(estimate, RegimeEstimate)
    assert estimate.method == "map_prior"
    assert 0.0 <= estimate.confidence <= 1.0


@pytest.mark.skipif(
    not __import__("os").path.exists("data/ground_truth/cache.json"),
    reason="No ground truth cache available",
)
def test_continuous_regime_estimator_refine():
    estimator = ContinuousRegimeEstimator(cache_path="data/ground_truth/cache.json")
    from components.feature_lookup import load_cache, extract_seeds
    from core.types import SETTLEMENT, EMPTY

    cache = load_cache("data/ground_truth/cache.json")
    seeds = extract_seeds(cache)
    grid = seeds[0]["initial_grid"]
    estimate = estimator.estimate_from_map(np.array(grid))
    obs = [
        {
            "vx": 0,
            "vy": 0,
            "vw": 15,
            "vh": 15,
            "grid": [[EMPTY] * 15 for _ in range(15)],
        }
    ]
    refined = estimator.refine_from_observations(estimate, obs, grid)
    assert refined.method == "observation_refined"


# ── Full pipeline integration test ───────────────────────────────────────────


@pytest.mark.slow
@pytest.mark.skipif(
    not __import__("os").path.exists("data/ground_truth/cache.json"),
    reason="No ground truth cache available",
)
def test_full_pipeline_estimate_and_refine():
    """End-to-end: map -> estimate -> mock observations -> refined estimate."""
    from components.feature_lookup import load_cache, extract_seeds
    from components.regime_detection import select_regime_detection_viewports, simulate_query_from_gt

    estimator = ContinuousRegimeEstimator(cache_path="data/ground_truth/cache.json")

    cache = load_cache("data/ground_truth/cache.json")
    seeds = extract_seeds(cache)
    test_seeds = [s for s in seeds if s["round_id"] == seeds[0]["round_id"]]
    grid = np.array(test_seeds[0]["initial_grid"])
    gt = test_seeds[0]["ground_truth"]

    # Step 1: Map prior
    estimate = estimator.estimate_from_map(grid)
    assert estimate.method == "map_prior"
    assert estimate.survival_rate >= 0

    # Step 2: Simulate some observations
    viewports = select_regime_detection_viewports(grid, n_viewports=3)
    rng = np.random.default_rng(42)
    obs = []
    for vx, vy, vw, vh in viewports:
        observed_grid = simulate_query_from_gt(gt, grid.tolist(), vx, vy, vw, vh, rng)
        obs.append({"vx": vx, "vy": vy, "vw": vw, "vh": vh, "grid": observed_grid})

    # Step 3: Refine
    refined = estimator.refine_from_observations(estimate, obs, grid)
    assert refined.method == "observation_refined"
    assert refined.confidence >= estimate.confidence

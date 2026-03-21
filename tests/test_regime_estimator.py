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
    assert corr > 0.5, f"LOO correlation too low: {corr:.3f}"

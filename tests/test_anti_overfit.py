import numpy as np
from anti_overfit import (
    ensemble_predictions,
    apply_label_smoothing,
    cap_model_complexity,
    regime_stratified_report,
)

def test_ensemble_averages():
    pred = np.random.dirichlet([1]*6, size=(40, 40))
    preds = [pred, pred, pred]
    result = ensemble_predictions(preds)
    assert np.allclose(result, pred, atol=1e-10)

def test_ensemble_normalizes():
    preds = [np.random.dirichlet([1]*6, size=(40, 40)) for _ in range(3)]
    result = ensemble_predictions(preds)
    assert np.allclose(result.sum(axis=-1), 1.0, atol=1e-6)

def test_label_smoothing():
    one_hot = np.zeros((2, 2, 6))
    one_hot[:, :, 0] = 1.0
    smoothed = apply_label_smoothing(one_hot, epsilon=0.1)
    assert smoothed[0, 0, 0] < 1.0
    assert smoothed[0, 0, 1] > 0.0
    assert np.allclose(smoothed.sum(axis=-1), 1.0, atol=1e-6)

def test_regime_stratified_report():
    fold_scores = {"round_a": 80.0, "round_b": 7.4, "round_c": 55.0}
    regime_map = {"round_a": "survival", "round_b": "collapse", "round_c": "survival"}
    report = regime_stratified_report(fold_scores, regime_map)
    assert report["survival_mean"] == (80.0 + 55.0) / 2
    assert report["collapse_mean"] == 7.4

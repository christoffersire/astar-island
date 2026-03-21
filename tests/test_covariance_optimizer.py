import numpy as np
import pytest

from components.covariance_optimizer import (
    classify_cell_context,
    compute_strategy_errors,
    compute_shrunk_covariance,
)
from core.types import SETTLEMENT, PORT, FOREST, PLAINS, OCEAN, MOUNTAIN, NUM_CLASSES, H, W


def _make_fake_data(n_rounds=5, n_strategies=3, n_seeds=2):
    """Create synthetic prediction data for testing."""
    data = {}
    for r in range(n_rounds):
        rid = f"round_{r}"
        gts, grids, preds = [], [], {}
        for s in range(n_seeds):
            gt = np.random.dirichlet([1] * NUM_CLASSES, size=(H, W)).astype(np.float64)
            gts.append(gt)
            grid = np.full((H, W), PLAINS, dtype=int)
            grid[0, :] = OCEAN
            grid[-1, :] = OCEAN
            grid[5, 5] = SETTLEMENT
            grid[10, 10] = FOREST
            grids.append(grid.tolist())
        for strat_idx in range(n_strategies):
            name = f"strat_{strat_idx}"
            strat_preds = []
            for s in range(n_seeds):
                pred = np.random.dirichlet([1] * NUM_CLASSES, size=(H, W)).astype(np.float64)
                strat_preds.append(pred)
            preds[name] = strat_preds
        data[rid] = {
            "ground_truths": gts,
            "initial_grids": grids,
            "predictions": preds,
            "survival_rate": 0.4,
        }
    return data


def test_classify_cell_context():
    assert classify_cell_context(SETTLEMENT) == "settlement"
    assert classify_cell_context(PORT) == "settlement"
    assert classify_cell_context(FOREST) == "forest"
    assert classify_cell_context(PLAINS) == "other"
    assert classify_cell_context(OCEAN) is None
    assert classify_cell_context(MOUNTAIN) is None


def test_compute_strategy_errors_shape():
    data = _make_fake_data(n_rounds=5, n_strategies=3)
    errors = compute_strategy_errors(data)
    assert "global" in errors
    for group_name, group_errors in errors.items():
        assert len(group_errors) == 5
        for rid, err_vec in group_errors.items():
            assert err_vec.shape == (3,)


def test_compute_strategy_errors_with_context_groups():
    data = _make_fake_data(n_rounds=5, n_strategies=3)
    errors = compute_strategy_errors(data, context_groups=True)
    assert "settlement" in errors
    assert "forest" in errors
    assert "other" in errors


def test_compute_shrunk_covariance_shape():
    n_strategies = 4
    errors = np.random.randn(14, n_strategies)
    cov = compute_shrunk_covariance(errors)
    assert cov.shape == (n_strategies, n_strategies)


def test_compute_shrunk_covariance_is_positive_definite():
    n_strategies = 4
    errors = np.random.randn(14, n_strategies)
    cov = compute_shrunk_covariance(errors)
    eigenvalues = np.linalg.eigvalsh(cov)
    assert np.all(eigenvalues > 0)


def test_compute_shrunk_covariance_between_raw_and_identity():
    n_strategies = 3
    errors = np.random.randn(14, n_strategies) * np.array([1, 2, 3])
    raw_cov = np.cov(errors.T)
    shrunk = compute_shrunk_covariance(errors)
    mean_var = np.mean(np.diag(raw_cov))
    for i in range(n_strategies):
        assert min(raw_cov[i, i], mean_var) <= shrunk[i, i] + 0.01
        assert shrunk[i, i] <= max(raw_cov[i, i], mean_var) + 0.01


from components.covariance_optimizer import (
    optimize_weights,
    blend_predictions,
    save_weights,
    load_weights,
)


def test_blend_predictions_weighted_average():
    preds = [
        np.full((H, W, NUM_CLASSES), 1.0 / NUM_CLASSES),
        np.zeros((H, W, NUM_CLASSES)),
    ]
    preds[1][:, :, 0] = 1.0  # deterministic class 0
    weights = np.array([0.5, 0.5])
    blend = blend_predictions(preds, weights)
    expected_c0 = (1.0 / NUM_CLASSES + 1.0) / 2
    assert abs(blend[0, 0, 0] - expected_c0) < 1e-6


def test_blend_predictions_single_strategy():
    pred = np.random.dirichlet([1] * NUM_CLASSES, size=(H, W))
    weights = np.array([1.0])
    blend = blend_predictions([pred], weights)
    assert np.allclose(blend, pred)


def test_optimize_weights_returns_valid_weights():
    data = _make_fake_data(n_rounds=5, n_strategies=3)
    errors = compute_strategy_errors(data, context_groups=False)
    round_ids = sorted(errors["global"].keys())
    err_matrix = np.array([errors["global"][rid] for rid in round_ids])
    cov = compute_shrunk_covariance(err_matrix)

    result = optimize_weights(data, {"global": cov})
    assert "global" in result
    for regime_key in ["collapse_weights", "survival_weights"]:
        w = result["global"][regime_key]
        assert len(w) == 3
        assert all(wi >= -0.01 for wi in w)
        assert abs(sum(w) - 1.0) < 0.01


def test_save_load_weights_roundtrip(tmp_path):
    weights = {
        "global": {
            "collapse_weights": [0.3, 0.3, 0.4],
            "survival_weights": [0.5, 0.2, 0.3],
        }
    }
    names = ["strat_a", "strat_b", "strat_c"]
    path = str(tmp_path / "weights.json")
    save_weights(weights, names, path)
    loaded = load_weights(path)
    assert loaded["strategy_names"] == names
    assert loaded["weights"]["global"]["collapse_weights"] == [0.3, 0.3, 0.4]
    assert loaded["weights"]["global"]["survival_weights"] == [0.5, 0.2, 0.3]

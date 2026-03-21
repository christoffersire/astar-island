"""End-to-end test: collect predictions → optimize weights → ensemble predict."""
import os
import tempfile
import numpy as np
import pytest

from core.types import H, W, NUM_CLASSES
from evaluation.collect_predictions import (
    collect_strategy_predictions,
    load_collected_predictions,
)
from components.covariance_optimizer import (
    compute_strategy_errors,
    compute_shrunk_covariance,
    optimize_weights,
    save_weights,
)
from strategies.covariance_ensemble import CovarianceEnsemble
from strategies.v3_regime import V3Strategy
from evaluation.backtest import make_mock_query_fn
from components.feature_lookup import load_cache, extract_seeds


@pytest.mark.slow
def test_end_to_end_pipeline():
    """Full pipeline: collect → optimize → predict."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        pred_dir = os.path.join(tmp_dir, "predictions")
        weights_path = os.path.join(tmp_dir, "weights.json")

        # Step 1: Collect predictions for v3 (just 2 folds for speed)
        collect_strategy_predictions(
            strategy_cls=V3Strategy,
            output_dir=pred_dir,
            n_folds=2,
            n_runs=1,
            budget=10,
        )

        # Step 2: Load collected data
        data = load_collected_predictions(pred_dir)
        assert len(data) >= 2

        # Step 3: Compute errors and covariance
        errors = compute_strategy_errors(data, context_groups=False)
        round_ids = sorted(errors["global"].keys())
        err_matrix = np.array([errors["global"][rid] for rid in round_ids])
        cov = compute_shrunk_covariance(err_matrix)

        # Step 4: Optimize weights
        weights = optimize_weights(data, {"global": cov})
        strategy_names = sorted(next(iter(data.values()))["predictions"].keys())
        save_weights(weights, strategy_names, weights_path)

        # Step 5: Use ensemble to predict
        cache = load_cache()
        all_seeds = extract_seeds(cache)
        test_round = all_seeds[0]["round_id"]
        test_seeds = [s for s in all_seeds if s["round_id"] == test_round]

        initial_states = [{"grid": s["initial_grid"]} for s in test_seeds]
        ground_truths = [np.array(s["ground_truth"]) for s in test_seeds]
        initial_grids = [s["initial_grid"] for s in test_seeds]
        mock_fn = make_mock_query_fn(ground_truths, initial_grids)

        # Create ensemble with only v3 as sub-strategy
        sub = V3Strategy(train_round_ids=[
            r for r in sorted(set(s["round_id"] for s in all_seeds))
            if r != test_round
        ])
        ensemble = CovarianceEnsemble(
            weights_path=weights_path,
            sub_strategies=[sub],
        )
        result = ensemble.predict(test_round, initial_states, mock_fn, budget=50)

        # Verify output
        assert len(result.predictions) == len(test_seeds)
        for pred in result.predictions:
            assert pred.shape == (H, W, NUM_CLASSES)
            assert np.allclose(pred.sum(axis=-1), 1.0, atol=0.02)
        assert result.queries_used > 0

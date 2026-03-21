# tests/test_diversity.py
import numpy as np
import pytest
from core.types import H, W, NUM_CLASSES


def test_error_correlation_matrix_shape():
    from evaluation.diversity import compute_error_correlation
    predictions = {
        "strat_a": [np.random.dirichlet(np.ones(NUM_CLASSES), (H, W)) for _ in range(2)],
        "strat_b": [np.random.dirichlet(np.ones(NUM_CLASSES), (H, W)) for _ in range(2)],
        "strat_c": [np.random.dirichlet(np.ones(NUM_CLASSES), (H, W)) for _ in range(2)],
    }
    ground_truths = [np.random.dirichlet(np.ones(NUM_CLASSES), (H, W)) for _ in range(2)]
    corr = compute_error_correlation(predictions, ground_truths)
    assert corr.shape == (3, 3)
    np.testing.assert_allclose(np.diag(corr), 1.0, atol=1e-6)
    np.testing.assert_allclose(corr, corr.T, atol=1e-6)


def test_pca_analysis_dimensions():
    from evaluation.diversity import compute_pca_dimensions
    n_cells = H * W * 2
    errors = np.random.randn(4, n_cells)
    result = compute_pca_dimensions(errors)
    assert "n_effective_dimensions" in result
    assert "explained_variance_ratios" in result
    assert result["n_effective_dimensions"] >= 1
    assert len(result["explained_variance_ratios"]) == 4


def test_strategy_diversity_analyzer_report():
    from evaluation.diversity import StrategyDiversityAnalyzer
    analyzer = StrategyDiversityAnalyzer()
    analyzer.predictions = {
        "strat_a": [np.random.dirichlet(np.ones(NUM_CLASSES), (H, W)) for _ in range(3)],
        "strat_b": [np.random.dirichlet(np.ones(NUM_CLASSES), (H, W)) for _ in range(3)],
    }
    analyzer.ground_truths = [np.random.dirichlet(np.ones(NUM_CLASSES), (H, W)) for _ in range(3)]
    analyzer.scores = {
        "strat_a": [75.0, 80.0, 72.0],
        "strat_b": [78.0, 76.0, 81.0],
    }
    report = analyzer.report()
    assert "Strategy Diversity Report" in report
    assert "strat_a" in report
    assert "PCA Analysis" in report
    assert "Recommendations" in report

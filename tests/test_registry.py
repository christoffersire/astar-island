import numpy as np
import pytest

from strategies.registry import list_strategies, get_strategy, rank_strategies
from strategies.base import Strategy
from core.grid import analyze_map
from core.types import EMPTY, SETTLEMENT, H, W


def test_list_strategies_returns_all():
    strategies = list_strategies()
    names = {s.name for s in strategies}
    assert "v3_regime" in names


def test_get_strategy_by_name():
    s = get_strategy("v3_regime")
    assert isinstance(s, Strategy)
    assert s.name == "v3_regime"


def test_get_strategy_unknown_raises():
    with pytest.raises(KeyError):
        get_strategy("nonexistent")


def test_rank_strategies():
    grid = np.full((H, W), EMPTY)
    grid[5, 5] = SETTLEMENT
    ma = analyze_map(grid)
    ranked = rank_strategies(ma)
    assert len(ranked) >= 2
    confidences = [c for _, c in ranked]
    assert confidences == sorted(confidences, reverse=True)


def test_covariance_ensemble_not_in_default_list():
    """CovarianceEnsemble requires a weights file, so it should not be
    in the default strategy list (which is used for backtesting)."""
    from strategies.registry import _all_strategy_classes
    from strategies.covariance_ensemble import CovarianceEnsemble
    classes = _all_strategy_classes()
    assert CovarianceEnsemble not in classes


def test_registry_includes_new_strategies():
    strategies = list_strategies()
    names = [s.name for s in strategies]
    assert "markov_standalone" in names
    assert "v2_feature" in names
    assert "spatial_smooth" in names

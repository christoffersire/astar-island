"""Strategy registry — discovery, lookup, and ranking."""
from __future__ import annotations

from core.types import MapAnalysis
from strategies.base import Strategy
from strategies.v3_regime import V3Strategy
from strategies.v3_plus import V3PlusStrategy
from strategies.v7 import V7Strategy


def _all_strategy_classes() -> list[type[Strategy]]:
    """Return list of all available strategy classes.

    Attempts to load optional strategies (like V5) and falls back gracefully
    if they're not available.
    """
    classes = [V3Strategy, V3PlusStrategy, V7Strategy]
    try:
        from strategies.v5_bayesian import V5Strategy
        classes.append(V5Strategy)
    except ImportError:
        pass
    try:
        from strategies.markov_standalone import MarkovStandaloneStrategy
        classes.append(MarkovStandaloneStrategy)
    except ImportError:
        pass
    try:
        from strategies.v2_feature import V2FeatureStrategy
        classes.append(V2FeatureStrategy)
    except ImportError:
        pass
    try:
        from strategies.spatial_smooth import SpatialSmoothStrategy
        classes.append(SpatialSmoothStrategy)
    except ImportError:
        pass
    try:
        from strategies.jax_neural import JaxNeuralStrategy
        classes.append(JaxNeuralStrategy)
    except ImportError:
        pass
    try:
        from strategies.v9_continuous import V9Strategy
        classes.append(V9Strategy)
    except ImportError:
        pass
    return classes


def list_strategies(**kwargs) -> list[Strategy]:
    """Instantiate and return all available strategies.

    Args:
        **kwargs: Passed to each strategy's __init__ (e.g., cache_path, replay_dir)

    Returns:
        List of Strategy instances, one for each registered strategy class.
    """
    return [cls(**kwargs) for cls in _all_strategy_classes()]


def get_strategy(name: str, **kwargs) -> Strategy:
    """Retrieve a strategy by name.

    Args:
        name: Strategy name (e.g., 'v3_regime', 'v7', 'v5_bayesian').
        **kwargs: Passed to the strategy's __init__.

    Returns:
        Strategy instance with the given name.

    Raises:
        KeyError: If no strategy with that name is registered.
    """
    for cls in _all_strategy_classes():
        s = cls(**kwargs)
        if s.name == name:
            return s
    raise KeyError(f"Unknown strategy: {name}")


def rank_strategies(
    map_analysis: MapAnalysis, **kwargs
) -> list[tuple[Strategy, float]]:
    """Rank strategies by suitability for a given map.

    Args:
        map_analysis: Analysis of the round's initial grid.
        **kwargs: Passed to each strategy's __init__.

    Returns:
        List of (strategy, confidence) tuples, sorted by confidence descending.
    """
    strategies = list_strategies(**kwargs)
    ranked = [(s, s.recommended_for(map_analysis)) for s in strategies]
    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked

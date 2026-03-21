import numpy as np
import pytest
from core.types import SETTLEMENT, EMPTY, H, W, NUM_CLASSES


def test_jax_neural_query_budget():
    from strategies.jax_neural import JaxNeuralStrategy

    s = JaxNeuralStrategy()
    min_q, max_q = s.query_budget()
    assert min_q == 5
    assert max_q == 10


def test_jax_neural_recommended_for():
    from strategies.jax_neural import JaxNeuralStrategy
    from core.grid import analyze_map

    grid = np.full((H, W), EMPTY)
    grid[5, 5] = SETTLEMENT
    ma = analyze_map(grid)
    s = JaxNeuralStrategy()
    assert 0.0 <= s.recommended_for(ma) <= 1.0

import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.types import H, W, NUM_CLASSES, OCEAN, MOUNTAIN, SETTLEMENT, FOREST, PLAINS


def test_mountain_floor_is_zero_on_non_mountain():
    """Mountains should never appear where they weren't initially."""
    from components.class_aware_floor import enforce_class_aware_floor

    pred = np.full((H, W, NUM_CLASSES), 1.0 / NUM_CLASSES)
    grid = np.full((H, W), PLAINS, dtype=int)
    grid[0, 0] = MOUNTAIN  # one mountain cell

    result = enforce_class_aware_floor(pred, grid)

    # Non-mountain cells should have 0 probability for mountain class (5)
    assert result[5, 5, 5] == 0.0, f"Mountain prob should be 0, got {result[5, 5, 5]}"
    # The actual mountain cell can keep its mountain probability
    assert result[0, 0, 5] > 0.0


def test_port_floor_zero_on_non_coastal():
    """Ports should have zero floor on cells not adjacent to ocean."""
    from components.class_aware_floor import enforce_class_aware_floor

    pred = np.full((H, W, NUM_CLASSES), 1.0 / NUM_CLASSES)
    grid = np.full((H, W), PLAINS, dtype=int)
    grid[0, :] = OCEAN  # top row is ocean -> row 1 is coastal

    result = enforce_class_aware_floor(pred, grid)

    # Interior cell (20,20) has no ocean neighbors -> port floor should be 0
    assert result[20, 20, 2] == 0.0, f"Port prob should be 0 inland, got {result[20, 20, 2]}"
    # Coastal cell (1,5) is adjacent to ocean row -> port floor should be > 0
    assert result[1, 5, 2] > 0.0


def test_distributions_sum_to_one():
    """After floor enforcement, distributions must still sum to 1."""
    from components.class_aware_floor import enforce_class_aware_floor

    pred = np.random.dirichlet([1] * NUM_CLASSES, size=(H, W))
    grid = np.full((H, W), SETTLEMENT, dtype=int)
    grid[0, :] = OCEAN
    grid[1, :] = MOUNTAIN

    result = enforce_class_aware_floor(pred, grid)
    sums = result.sum(axis=-1)
    np.testing.assert_allclose(sums, 1.0, atol=1e-6)


def test_settlement_and_ruin_floors_applied():
    """Settlement, ruin, forest classes should have small positive floors on dynamic cells."""
    from components.class_aware_floor import enforce_class_aware_floor

    # Start with all prob on class 0
    pred = np.zeros((H, W, NUM_CLASSES))
    pred[:, :, 0] = 1.0
    grid = np.full((H, W), SETTLEMENT, dtype=int)

    result = enforce_class_aware_floor(pred, grid)

    # Settlement (1), ruin (3), forest (4) should have floor > 0
    assert result[5, 5, 1] >= 0.005
    assert result[5, 5, 3] >= 0.005
    assert result[5, 5, 4] >= 0.005

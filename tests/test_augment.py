import numpy as np
from augment import augment_grid, augment_distribution, ALL_TRANSFORMS, INVERSE_TRANSFORMS

def test_identity_in_transforms():
    grid = np.arange(16).reshape(4, 4)
    results = [t(grid) for t in ALL_TRANSFORMS]
    assert any(np.array_equal(grid, r) for r in results)

def test_eight_unique_transforms():
    grid = np.array([[1, 2], [3, 4]])
    results = [t(grid).tobytes() for t in ALL_TRANSFORMS]
    assert len(set(results)) == 8

def test_distribution_augment_consistency():
    grid = np.random.randint(0, 6, (40, 40))
    dist = np.zeros((40, 40, 6))
    for y in range(40):
        for x in range(40):
            dist[y, x, grid[y, x]] = 1.0
    for i in range(8):
        t_grid = ALL_TRANSFORMS[i](grid)
        t_dist = augment_distribution(dist, i)
        for y in range(40):
            for x in range(40):
                assert t_dist[y, x, t_grid[y, x]] == 1.0

def test_roundtrip():
    grid = np.random.randint(0, 6, (40, 40))
    for t, t_inv in zip(ALL_TRANSFORMS, INVERSE_TRANSFORMS):
        assert np.array_equal(t_inv(t(grid)), grid)

# tests/test_components_post_processing.py
import numpy as np
from components.post_processing import enforce_floor, normalize, spatial_smooth


def test_enforce_floor_minimum():
    pred = np.zeros((5, 5, 6))
    pred[:, :, 0] = 1.0
    result = enforce_floor(pred)
    assert np.all(result >= 0.005)
    np.testing.assert_allclose(result.sum(axis=-1), 1.0, atol=1e-6)


def test_normalize():
    rng = np.random.default_rng(42)
    pred = rng.random((5, 5, 6))
    result = normalize(pred)
    np.testing.assert_allclose(result.sum(axis=-1), 1.0, atol=1e-6)
    assert np.all(result > 0)  # all positive after floor + normalize


def test_spatial_smooth_preserves_shape():
    pred = np.random.dirichlet([1]*6, size=(10, 10))
    result = spatial_smooth(pred, sigma=0.3)
    assert result.shape == pred.shape
    np.testing.assert_allclose(result.sum(axis=-1), 1.0, atol=0.01)

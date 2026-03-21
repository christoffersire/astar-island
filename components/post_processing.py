# components/post_processing.py
"""Shared post-processing: floor enforcement, smoothing, normalization."""
import numpy as np
from scipy.ndimage import gaussian_filter


def enforce_floor(pred: np.ndarray, min_floor: float = 0.005,
                  max_floor: float = 0.01) -> np.ndarray:
    """Entropy-scaled probability floor.

    Uses iterative clamp-and-redistribute so that renormalization never
    pushes floored values back below the floor.
    """
    result = pred.copy()
    h, w = result.shape[:2]
    n_classes = pred.shape[-1]
    for y in range(h):
        for x in range(w):
            p = result[y, x].copy()
            cell_ent = -np.sum(p * np.log(np.clip(p, 1e-10, 1.0)))
            floor = min_floor + (max_floor - min_floor) * min(cell_ent / 1.5, 1.0)
            # Iterative floor enforcement (same approach as DirichletCell.predict)
            for _ in range(n_classes):
                below = p < floor
                if not below.any():
                    break
                n_below = below.sum()
                reserved = floor * n_below
                free_mass = p[~below].sum()
                if free_mass > 0:
                    p[~below] *= (1.0 - reserved) / free_mass
                p[below] = floor
            p /= p.sum()
            result[y, x] = p
    return result


def normalize(pred: np.ndarray, min_prob: float = 0.001) -> np.ndarray:
    """Floor + renormalize prediction array.

    Applies iterative clamp-and-redistribute so renormalization never pushes
    floored values back below min_prob.
    """
    result = pred.copy().astype(np.float64)
    n_classes = result.shape[-1]
    orig_shape = result.shape
    flat = result.reshape(-1, n_classes)
    for i in range(flat.shape[0]):
        p = flat[i]
        for _ in range(n_classes):
            below = p < min_prob
            if not below.any():
                break
            n_below = below.sum()
            reserved = min_prob * n_below
            free_mass = p[~below].sum()
            if free_mass > 0:
                p[~below] *= (1.0 - reserved) / free_mass
            p[below] = min_prob
        p /= p.sum()
    return flat.reshape(orig_shape)


def spatial_smooth(pred: np.ndarray, sigma: float = 0.3) -> np.ndarray:
    """Gaussian smoothing per class channel, then renormalize."""
    result = pred.copy()
    for c in range(pred.shape[-1]):
        result[..., c] = gaussian_filter(pred[..., c], sigma=sigma)
    result = np.maximum(result, 1e-6)
    result /= result.sum(axis=-1, keepdims=True)
    return result

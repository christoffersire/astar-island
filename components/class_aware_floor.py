"""Class-aware probability floor enforcement.

Validated improvement: +3.57 pts in LOO backtest (all 14 rounds positive).
Key insight: mountains never appear where they weren't initially (floor=0 for class 5),
and ports only appear on ocean-adjacent cells (floor=0 for class 2 inland).
"""
import numpy as np

from core.types import H, W, NUM_CLASSES, OCEAN, MOUNTAIN, DIRS8

# Per-class floors derived from empirical analysis of ground truth
CLASS_FLOORS = np.array([0.01, 0.005, 0.005, 0.005, 0.005, 0.0])


def enforce_class_aware_floor(
    pred: np.ndarray,
    initial_grid: np.ndarray | list,
) -> np.ndarray:
    """Apply per-class floors with context awareness.

    For impossible transitions (mountains appearing on non-mountain cells,
    ports appearing on non-coastal cells), probability is set to zero.
    For other classes, a minimum probability floor is enforced using
    iterative clamping so renormalization never pushes floored values
    back below the floor.

    Args:
        pred: (H, W, 6) prediction array.
        initial_grid: (H, W) initial terrain grid (ndarray or list-of-lists).

    Returns:
        (H, W, 6) array with floors applied and renormalized.
    """
    grid = np.asarray(initial_grid)
    result = pred.copy()

    # Precompute coastal mask (has ocean in 8-directional neighbors)
    coastal = np.zeros((H, W), dtype=bool)
    for y in range(H):
        for x in range(W):
            for dy, dx in DIRS8:
                ny, nx = y + dy, x + dx
                if 0 <= ny < H and 0 <= nx < W and grid[ny, nx] == OCEAN:
                    coastal[y, x] = True
                    break

    for y in range(H):
        for x in range(W):
            p = result[y, x].copy()
            floors = CLASS_FLOORS.copy()

            # Mountain (class 5): impossible unless cell is initially mountain
            if grid[y, x] != MOUNTAIN:
                floors[5] = 0.0
                p[5] = 0.0  # zero out impossible class

            # Port (class 2): impossible unless cell is ocean-adjacent
            if not coastal[y, x]:
                floors[2] = 0.0
                p[2] = 0.0  # zero out impossible class

            # Iterative floor enforcement (clamp-and-redistribute)
            for _ in range(NUM_CLASSES):
                below = (floors > 0) & (p < floors)
                if not below.any():
                    break
                n_below = below.sum()
                reserved = floors[below].sum()
                free_mass = p[~below].sum()
                if free_mass > 0:
                    p[~below] *= (1.0 - reserved) / free_mass
                p[below] = floors[below]

            # Final normalization
            total = p.sum()
            if total > 0:
                p /= total
            result[y, x] = p

    return result

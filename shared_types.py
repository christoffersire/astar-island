# shared_types.py
"""Shared data structures and constants for v7 pipeline.

All v7 modules import from here. No module-to-module dependencies.
"""
from dataclasses import dataclass, field
import numpy as np

# ── Grid constants ───────────────────────────────────────────────────────────
NUM_CLASSES = 6
W, H = 40, 40
VP_SIZE = 15

# ── Terrain codes (from initial grid) ────────────────────────────────────────
OCEAN = 10
PLAINS = 11
EMPTY = 0
SETTLEMENT = 1
PORT = 2
RUIN = 3
FOREST = 4
MOUNTAIN = 5

TERRAIN_TO_CLASS = {0: 0, 10: 0, 11: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}

DIRS8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def is_dynamic(terrain_code: int) -> bool:
    """True if this terrain code can change (not ocean or mountain)."""
    return terrain_code not in (OCEAN, MOUNTAIN)


def extract_context(initial_grid, x: int, y: int) -> tuple:
    """Extract cell context tuple for transition table lookup.

    Returns: (terrain_class, n_settlement_neighbors, n_forest_neighbors, is_coastal)
    """
    grid = initial_grid if isinstance(initial_grid, np.ndarray) else np.asarray(initial_grid)
    h, w = grid.shape
    terrain = int(grid[y, x])
    terrain_class = TERRAIN_TO_CLASS.get(terrain, 0)

    n_settlement = 0
    n_forest = 0
    is_coastal = False

    for dy, dx in DIRS8:
        ny, nx = y + dy, x + dx
        if 0 <= ny < h and 0 <= nx < w:
            nb = int(grid[ny, nx])
            if nb in (SETTLEMENT, PORT):
                n_settlement += 1
            elif nb == FOREST:
                n_forest += 1
            elif nb == OCEAN:
                is_coastal = True
        else:
            is_coastal = True  # map edge

    return (terrain_class, n_settlement, n_forest, is_coastal)


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass
class Scenario:
    """One predicted outcome for a given initial grid."""
    name: str
    source: str                     # "replay", "jax", "v3_lookup", "markov"
    prediction: np.ndarray          # (H, W, NUM_CLASSES)
    uncertainty: np.ndarray         # (H, W) — per-cell entropy of prediction
    fingerprint: dict               # {survival_rate, expansion_rate, ...}
    prior_weight: float = 1.0       # 2.0 for v3 scenarios


@dataclass
class Observation:
    """One viewport observation from the API."""
    vx: int
    vy: int
    vw: int
    vh: int
    grid: list                      # raw terrain codes [vh][vw]
    seed_index: int = 0


@dataclass
class ScoredEnsemble:
    """Result of scoring scenarios against observations."""
    scenarios: list                  # list[Scenario]
    weights: np.ndarray             # posterior weights, shape (n_scenarios,)
    effective_count: float          # 1/sum(w_k^2)
    best_idx: int                   # index of highest-weight scenario
    best_weight: float              # weight of dominant scenario

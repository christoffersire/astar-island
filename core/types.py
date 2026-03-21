# core/types.py
"""Shared types and constants for the Astar Island competition.

Single source of truth for terrain codes, grid dimensions, and data structures
used across all packages. No internal imports.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field

# Grid constants
NUM_CLASSES = 6
W, H = 40, 40
VP_SIZE = 15

# Terrain codes
OCEAN = 10
PLAINS = 11
EMPTY = 0
SETTLEMENT = 1
PORT = 2
RUIN = 3
FOREST = 4
MOUNTAIN = 5

# Map raw terrain codes to class indices [0..5]
TERRAIN_TO_CLASS = {0: 0, 10: 0, 11: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}

# 8-directional neighbor offsets (dy, dx)
DIRS8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


@dataclass
class MapAnalysis:
    """Result of analyzing a round's initial grid."""
    n_settlements: int
    n_ports: int
    n_forests: int
    settlement_clusters: list
    all_isolated: bool
    coastal_settlements: int
    terrain_distribution: dict
    quadrant_balance: np.ndarray


@dataclass
class Observation:
    """One viewport observation from the API or mock."""
    vx: int
    vy: int
    vw: int
    vh: int
    grid: list
    seed_index: int = 0


@dataclass
class PredictionResult:
    """Output of a strategy's predict() method."""
    predictions: list
    regime_detected: str | None = None
    survival_rate_observed: float | None = None
    queries_used: int = 0
    metadata: dict = field(default_factory=dict)

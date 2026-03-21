"""Core package — shared types, grid analysis, scoring, and API client.

This package has no internal dependencies beyond standard library + numpy.
"""
from core.types import (
    NUM_CLASSES, W, H, VP_SIZE,
    OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN,
    TERRAIN_TO_CLASS, DIRS8,
    MapAnalysis, Observation, PredictionResult,
)
from core.grid import is_dynamic, extract_context, compute_cell_context, analyze_map
from core.scoring import entropy, kl_divergence, weighted_kl_score

__all__ = [
    "NUM_CLASSES", "W", "H", "VP_SIZE",
    "OCEAN", "PLAINS", "EMPTY", "SETTLEMENT", "PORT", "RUIN", "FOREST", "MOUNTAIN",
    "TERRAIN_TO_CLASS", "DIRS8",
    "MapAnalysis", "Observation", "PredictionResult",
    "is_dynamic", "extract_context", "compute_cell_context", "analyze_map",
    "entropy", "kl_divergence", "weighted_kl_score",
]

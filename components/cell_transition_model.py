# components/cell_transition_model.py
"""Cell-level terrain transition model using XGBoost.

Trains on per-cell observations from replay simulations: each cell in each
replay is one training example.  Predicts terrain class distributions at
year 50 given initial grid features.

Dual purpose:
  1. Predictor consumed by ContinuousRegimeEstimator.cell_transition_probs()
  2. Research tool (SHAP / feature importance analysis)
"""
from __future__ import annotations

import json
import logging
import os
from collections import deque
from typing import Any

import numpy as np

from core.types import (
    DIRS8,
    EMPTY,
    FOREST,
    H,
    MOUNTAIN,
    NUM_CLASSES,
    OCEAN,
    PLAINS,
    PORT,
    RUIN,
    SETTLEMENT,
    TERRAIN_TO_CLASS,
    W,
)

logger = logging.getLogger(__name__)

__all__ = [
    "extract_cell_features_for_grid",
    "CellTransitionModel",
]

# Feature names for documentation / SHAP labelling
FEATURE_NAMES = [
    "terrain_cls",
    "adj_settlement",
    "adj_forest",
    "adj_plains",
    "adj_mountain",
    "coastal",
    "dist_settlement",
    "dist_port",
    "round_n_ports",
    "round_n_settlements",
    "round_n_coastal",
    "pos_y",
    "pos_x",
]


# ── BFS helper ───────────────────────────────────────────────────────────────

def _bfs_distance(grid: np.ndarray, targets: set[int], cap: int = 10) -> np.ndarray:
    """BFS distance from any cell matching *targets*, capped at *cap*.

    Parameters
    ----------
    grid : np.ndarray, shape (H, W)
        Terrain grid.
    targets : set[int]
        Set of terrain codes that are considered sources (distance 0).
    cap : int
        Maximum distance returned.  Unreachable cells also get *cap*.

    Returns
    -------
    np.ndarray, shape (H, W), dtype int
    """
    h, w = grid.shape
    dist = np.full((h, w), cap, dtype=int)
    queue: deque[tuple[int, int]] = deque()

    for y in range(h):
        for x in range(w):
            if int(grid[y, x]) in targets:
                dist[y, x] = 0
                queue.append((y, x))

    while queue:
        cy, cx = queue.popleft()
        nd = dist[cy, cx] + 1
        if nd > cap:
            continue
        for dy, dx in DIRS8:
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < h and 0 <= nx < w and dist[ny, nx] > nd:
                dist[ny, nx] = nd
                queue.append((ny, nx))

    return dist


# ── Feature extraction ────────────────────────────────────────────────────────

def extract_cell_features_for_grid(
    grid: np.ndarray,
    round_features: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract per-cell features for all dynamic cells in *grid*.

    Parameters
    ----------
    grid : np.ndarray, shape (H, W)
        Initial terrain grid.
    round_features : dict
        Must contain keys ``n_ports``, ``n_settlements``, ``n_coastal``.

    Returns
    -------
    features : np.ndarray, shape (n_dynamic, 13)
        Feature matrix for dynamic cells only.
    dynamic_mask : np.ndarray, shape (H, W), dtype bool
        True where cells are dynamic (not ocean/mountain).
    """
    h, w = grid.shape
    arr = grid if isinstance(grid, np.ndarray) else np.asarray(grid, dtype=int)

    # Dynamic mask: everything except ocean and mountain
    dynamic_mask = np.ones((h, w), dtype=bool)
    for y in range(h):
        for x in range(w):
            v = int(arr[y, x])
            if v == OCEAN or v == MOUNTAIN:
                dynamic_mask[y, x] = False

    n_dynamic = int(dynamic_mask.sum())

    # Pre-compute BFS distances
    dist_settlement = _bfs_distance(arr, {SETTLEMENT, PORT}, cap=6)
    dist_port = _bfs_distance(arr, {PORT}, cap=10)

    # Build padded grid for fast neighbor counting (pad with -1 sentinel)
    padded = np.full((h + 2, w + 2), -1, dtype=int)
    padded[1 : h + 1, 1 : w + 1] = arr

    features = np.empty((n_dynamic, 13), dtype=np.float32)
    idx = 0

    for y in range(h):
        for x in range(w):
            if not dynamic_mask[y, x]:
                continue

            terrain_cls = TERRAIN_TO_CLASS.get(int(arr[y, x]), 0)

            # Count 8-directional neighbors
            adj_settlement = 0
            adj_forest = 0
            adj_plains = 0
            adj_mountain = 0
            adj_ocean = 0

            for dy, dx in DIRS8:
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w:
                    nb = int(arr[ny, nx])
                    if nb in (SETTLEMENT, PORT):
                        adj_settlement += 1
                    elif nb == FOREST:
                        adj_forest += 1
                    elif nb in (EMPTY, PLAINS):
                        adj_plains += 1
                    elif nb == MOUNTAIN:
                        adj_mountain += 1
                    elif nb == OCEAN:
                        adj_ocean += 1

            coastal = 1.0 if adj_ocean > 0 else 0.0

            features[idx] = [
                terrain_cls,
                adj_settlement,
                adj_forest,
                adj_plains,
                adj_mountain,
                coastal,
                dist_settlement[y, x],
                dist_port[y, x],
                round_features.get("n_ports", 0),
                round_features.get("n_settlements", 0),
                round_features.get("n_coastal", 0),
                y / h,  # normalized position
                x / w,
            ]
            idx += 1

    return features, dynamic_mask


# ── CellTransitionModel ──────────────────────────────────────────────────────

class CellTransitionModel:
    """XGBoost-based cell-level terrain transition predictor.

    Learns P(terrain_class_at_year50 | initial_cell_features) from replay
    data.  Falls back to a uniform distribution when unfitted.
    """

    def __init__(self) -> None:
        self.model = None
        self.fitted = False

    # ── fit ────────────────────────────────────────────────────────────────

    def fit(
        self,
        replay_dir: str = "data/replays",
        include_rounds: list[str] | None = None,
        max_replays_per_seed: int = 10,
        xgb_params: dict | None = None,
        entropy_weighted: bool = True,
    ) -> None:
        """Train the XGBoost model on replay data.

        Uses two-pass training when *entropy_weighted* is True (default):

        - **Pass 1:** Train normally with equal sample weights.
        - **Pass 2:** Predict on training data, compute per-sample entropy
          of the predicted distribution, and retrain with
          ``sample_weight=entropy``.  This focuses the model on uncertain
          (high-entropy) cells that dominate the competition scoring.

        Parameters
        ----------
        replay_dir : str
            Root directory containing ``{round_id}/seed_{n}/replay_*.json``.
        include_rounds : list[str] | None
            If given, only these round subdirectories are used.
        max_replays_per_seed : int
            Cap on replays loaded per seed directory (to limit memory).
        xgb_params : dict | None
            Override XGBoost constructor parameters.
        entropy_weighted : bool
            If True, perform two-pass training with entropy-based sample
            weights.  Default True.
        """
        try:
            from xgboost import XGBClassifier
        except ImportError:
            logger.warning(
                "xgboost not installed — CellTransitionModel.fit() is a no-op. "
                "Install with: pip install xgboost"
            )
            return

        all_features: list[np.ndarray] = []
        all_targets: list[np.ndarray] = []

        rounds = include_rounds or sorted(
            d for d in os.listdir(replay_dir)
            if os.path.isdir(os.path.join(replay_dir, d))
        )

        for round_id in rounds:
            round_path = os.path.join(replay_dir, round_id)
            if not os.path.isdir(round_path):
                continue

            seed_dirs = sorted(
                d for d in os.listdir(round_path)
                if os.path.isdir(os.path.join(round_path, d))
            )

            for seed_dir_name in seed_dirs:
                seed_path = os.path.join(round_path, seed_dir_name)
                replay_files = sorted(
                    f for f in os.listdir(seed_path)
                    if f.endswith(".json")
                )[:max_replays_per_seed]

                for replay_file in replay_files:
                    filepath = os.path.join(seed_path, replay_file)
                    try:
                        with open(filepath) as f:
                            replay = json.load(f)
                    except (json.JSONDecodeError, OSError) as exc:
                        logger.debug("Skipping %s: %s", filepath, exc)
                        continue

                    frames = replay.get("frames", [])
                    if len(frames) < 2:
                        continue

                    grid_initial = np.array(frames[0]["grid"], dtype=int)
                    grid_final = np.array(frames[-1]["grid"], dtype=int)

                    # Derive round-level features from the initial grid
                    n_settlements = int(np.sum(
                        (grid_initial == SETTLEMENT) | (grid_initial == PORT)
                    ))
                    n_ports = int(np.sum(grid_initial == PORT))
                    # Coastal = settlements/ports adjacent to ocean
                    n_coastal = 0
                    for y in range(grid_initial.shape[0]):
                        for x in range(grid_initial.shape[1]):
                            v = int(grid_initial[y, x])
                            if v in (SETTLEMENT, PORT):
                                for dy, dx in DIRS8:
                                    ny, nx = y + dy, x + dx
                                    if 0 <= ny < grid_initial.shape[0] and 0 <= nx < grid_initial.shape[1]:
                                        if int(grid_initial[ny, nx]) == OCEAN:
                                            n_coastal += 1
                                            break

                    round_features = {
                        "n_ports": n_ports,
                        "n_settlements": n_settlements,
                        "n_coastal": n_coastal,
                    }

                    features, dynamic_mask = extract_cell_features_for_grid(
                        grid_initial, round_features
                    )

                    # Extract targets for dynamic cells
                    targets = np.array([
                        TERRAIN_TO_CLASS.get(int(grid_final[y, x]), 0)
                        for y in range(grid_final.shape[0])
                        for x in range(grid_final.shape[1])
                        if dynamic_mask[y, x]
                    ], dtype=int)

                    if len(targets) != features.shape[0]:
                        logger.warning(
                            "Shape mismatch in %s: %d features vs %d targets",
                            filepath, features.shape[0], len(targets),
                        )
                        continue

                    all_features.append(features)
                    all_targets.append(targets)

        if not all_features:
            logger.warning("No replay data found — model not fitted.")
            return

        X = np.concatenate(all_features, axis=0)
        y = np.concatenate(all_targets, axis=0)

        logger.info(
            "Training CellTransitionModel on %d samples (%d features)",
            X.shape[0], X.shape[1],
        )

        # Default XGBoost parameters tuned for this task
        default_params: dict[str, Any] = {
            "n_estimators": 200,
            "max_depth": 6,
            "learning_rate": 0.1,
            "objective": "multi:softprob",
            "num_class": NUM_CLASSES,
            "n_jobs": -1,
            "verbosity": 0,
            "random_state": 42,
        }
        if xgb_params:
            default_params.update(xgb_params)

        # Pass 1: Train with equal weights
        self.model = XGBClassifier(**default_params)
        self.model.fit(X, y)

        if entropy_weighted and len(X) > 0:
            # Pass 2: Compute entropy weights from first-pass predictions
            probs = self.model.predict_proba(X)
            # Entropy of predicted distribution per sample
            log_probs = np.log(np.clip(probs, 1e-10, 1.0))
            entropy = -np.sum(probs * log_probs, axis=1)
            # Normalize weights to mean 1.0
            weights = entropy / (entropy.mean() + 1e-10)
            weights = np.clip(weights, 0.1, 10.0)  # prevent extreme weights

            logger.info(
                "Pass 2: retraining with entropy weights "
                "(mean=%.3f, min=%.3f, max=%.3f)",
                weights.mean(), weights.min(), weights.max(),
            )

            # Retrain with entropy weights
            self.model = XGBClassifier(**default_params)
            self.model.fit(X, y, sample_weight=weights)

        self.fitted = True
        logger.info("CellTransitionModel fitted successfully.")

    # ── predict ────────────────────────────────────────────────────────────

    def predict(
        self,
        initial_grid: np.ndarray,
        round_features: dict[str, Any],
    ) -> np.ndarray:
        """Predict terrain class probabilities at year 50 for every cell.

        Parameters
        ----------
        initial_grid : np.ndarray, shape (H, W)
            Initial terrain grid.
        round_features : dict
            Must contain keys ``n_ports``, ``n_settlements``, ``n_coastal``.

        Returns
        -------
        np.ndarray, shape (H, W, NUM_CLASSES)
            Per-cell class probabilities summing to 1.
        """
        grid = initial_grid if isinstance(initial_grid, np.ndarray) else np.asarray(initial_grid, dtype=int)
        h, w = grid.shape
        pred = np.zeros((h, w, NUM_CLASSES), dtype=np.float64)

        # Static cells: deterministic predictions
        for y in range(h):
            for x in range(w):
                v = int(grid[y, x])
                if v == OCEAN:
                    pred[y, x, 0] = 1.0
                elif v == MOUNTAIN:
                    pred[y, x, 5] = 1.0

        # Dynamic cells
        features, dynamic_mask = extract_cell_features_for_grid(grid, round_features)
        n_dynamic = features.shape[0]

        if n_dynamic == 0:
            return pred

        if self.fitted and self.model is not None:
            probas = self.model.predict_proba(features)
            # Ensure shape matches NUM_CLASSES (XGBoost may omit absent classes)
            if probas.shape[1] < NUM_CLASSES:
                full_probas = np.zeros((n_dynamic, NUM_CLASSES), dtype=np.float64)
                classes = self.model.classes_
                for i, cls_idx in enumerate(classes):
                    full_probas[:, cls_idx] = probas[:, i]
                probas = full_probas
        else:
            # Uniform fallback for unfitted model
            probas = np.full((n_dynamic, NUM_CLASSES), 1.0 / NUM_CLASSES, dtype=np.float64)

        # Floor at 0.005, renormalize
        probas = np.maximum(probas, 0.005)
        probas = probas / probas.sum(axis=1, keepdims=True)

        # Write back into prediction array
        idx = 0
        for y in range(h):
            for x in range(w):
                if dynamic_mask[y, x]:
                    pred[y, x] = probas[idx]
                    idx += 1

        return pred

    # ── shap_analysis ──────────────────────────────────────────────────────

    def shap_analysis(self) -> dict[str, Any]:
        """Return feature importance / SHAP values if available.

        Returns
        -------
        dict with keys:
            - "feature_names": list[str]
            - "importance": dict[str, float]  (gain-based)
            - "shap_values": np.ndarray or None  (if shap is installed)
        """
        result: dict[str, Any] = {
            "feature_names": FEATURE_NAMES,
            "importance": {},
            "shap_values": None,
        }

        if not self.fitted or self.model is None:
            logger.warning("Model not fitted — no importance available.")
            return result

        # Gain-based feature importance from XGBoost
        try:
            importance = self.model.feature_importances_
            result["importance"] = {
                name: float(imp)
                for name, imp in zip(FEATURE_NAMES, importance)
            }
        except Exception as exc:
            logger.debug("Could not get feature importances: %s", exc)

        # SHAP TreeExplainer if available
        try:
            import shap
            explainer = shap.TreeExplainer(self.model)
            result["shap_values"] = explainer  # Store explainer for later use
        except ImportError:
            logger.debug("shap not installed — skipping SHAP analysis.")
        except Exception as exc:
            logger.debug("SHAP analysis failed: %s", exc)

        return result

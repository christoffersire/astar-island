#!/usr/bin/env python3
"""
Markov chain terrain predictor from replay trajectory data.

Key insight: replays give us 51 frames (year 0→50), so instead of just
using the year-0→year-50 outcome (like feature_predictor does), we extract
per-cell transition matrices from ALL frame pairs. This gives us:
  - 50x more data per replay (50 transitions vs 1 outcome)
  - Temporal dynamics (early expansion vs late collapse)
  - Per-regime transition signatures

Usage:
    predictor = MarkovPredictor()
    predictor.fit(replay_dir="data/replays")
    pred = predictor.predict(initial_grid)  # -> (40, 40, 6) distributions
"""

import json
import os
import numpy as np
from collections import defaultdict

from core.types import (
    OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN,
    W, H, NUM_CLASSES, TERRAIN_TO_CLASS, DIRS8,
)


def _cell_context(grid, x, y):
    """Compute context key for a cell based on its initial grid neighborhood."""
    terrain = grid[y][x]
    if terrain in (OCEAN, MOUNTAIN):
        return None  # static cells don't transition

    n_settl = 0
    n_forest = 0
    n_ocean = 0
    for dy, dx in DIRS8:
        nx, ny = x + dx, y + dy
        if 0 <= nx < W and 0 <= ny < H:
            nb = grid[ny][nx]
            if nb in (SETTLEMENT, PORT):
                n_settl += 1
            elif nb == FOREST:
                n_forest += 1
            elif nb == OCEAN:
                n_ocean += 1

    terrain_cls = TERRAIN_TO_CLASS.get(terrain, 0)
    is_coastal = int(n_ocean > 0)
    # Bucket neighbors to avoid sparse keys
    settl_bucket = min(n_settl, 3)  # 0, 1, 2, 3+
    forest_bucket = min(n_forest, 3)  # 0, 1, 2, 3+

    return (terrain_cls, settl_bucket, forest_bucket, is_coastal)


class MarkovPredictor:
    """Predict terrain distributions using Markov transition matrices from replays.

    Builds context-dependent transition matrices P(class_j | class_i, context)
    from replay frame pairs. Predicts by raising the matrix to the 50th power.
    """

    def __init__(self):
        # transition_counts[context_key] = (6, 6) count matrix
        # transition_counts[ctx][i, j] = count of class i → class j transitions
        self.transition_counts = defaultdict(lambda: np.zeros((NUM_CLASSES, NUM_CLASSES)))
        # direct year-0→year-50 counts (for comparison/blending)
        self.direct_counts = defaultdict(lambda: np.zeros(NUM_CLASSES))
        self.direct_totals = defaultdict(int)
        self.fitted = False
        self.regime_transitions = {}  # regime -> {ctx -> (6,6) matrix}
        self.round_transitions = {}   # round_id -> {ctx -> (6,6) matrix}

    def fit(self, replay_dir="data/replays", max_replays_per_seed=50,
            include_rounds: list[str] | None = None):
        """Fit transition matrices from all available replay data.

        Extracts transitions from consecutive frame pairs and groups
        by cell context (computed from the initial grid, year 0).

        Args:
            replay_dir: Directory containing replay round subdirectories.
            max_replays_per_seed: Maximum replays to load per seed directory.
            include_rounds: If provided, only use these round directory names.
        """
        if not os.path.exists(replay_dir):
            print(f"[markov] No replay dir at {replay_dir}")
            return

        round_dirs = [d for d in os.listdir(replay_dir)
                      if os.path.isdir(os.path.join(replay_dir, d))]
        if include_rounds is not None:
            round_dirs = [d for d in round_dirs if d in include_rounds]
        total_replays = 0
        total_transitions = 0

        for round_id in sorted(round_dirs):
            round_path = os.path.join(replay_dir, round_id)
            seed_dirs = [d for d in os.listdir(round_path)
                         if d.startswith("seed_") and os.path.isdir(os.path.join(round_path, d))]

            for seed_dir in sorted(seed_dirs):
                seed_path = os.path.join(round_path, seed_dir)
                files = sorted([f for f in os.listdir(seed_path) if f.endswith(".json")])
                files = files[:max_replays_per_seed]

                for fname in files:
                    with open(os.path.join(seed_path, fname)) as f:
                        replay = json.load(f)

                    n_trans = self._extract_transitions(replay)
                    total_transitions += n_trans
                    total_replays += 1

        self.fitted = True
        n_contexts = len(self.transition_counts)
        print(f"[markov] Fitted from {total_replays} replays: "
              f"{total_transitions:,} transitions across {n_contexts} contexts")

    def fit_per_regime(self, replay_dir="data/replays", regime_map=None,
                       max_replays_per_seed=50,
                       include_rounds: list[str] | None = None):
        """Fit separate transition matrices per regime.

        Args:
            replay_dir: Directory containing replay round subdirectories.
            regime_map: dict {round_id: "survival" | "collapse"}.
                If not provided, uses all data as single regime.
            max_replays_per_seed: Maximum replays to load per seed directory.
            include_rounds: If provided, only use these round directory names.
        """
        if not os.path.exists(replay_dir):
            return

        # Collect transitions per regime
        regime_counts = defaultdict(
            lambda: defaultdict(lambda: np.zeros((NUM_CLASSES, NUM_CLASSES)))
        )

        round_dirs = [d for d in os.listdir(replay_dir)
                      if os.path.isdir(os.path.join(replay_dir, d))]
        if include_rounds is not None:
            round_dirs = [d for d in round_dirs if d in include_rounds]

        for round_id in sorted(round_dirs):
            regime = "unknown"
            if regime_map:
                regime = regime_map.get(round_id, "unknown")

            round_path = os.path.join(replay_dir, round_id)
            seed_dirs = [d for d in os.listdir(round_path)
                         if d.startswith("seed_") and os.path.isdir(os.path.join(round_path, d))]

            for seed_dir in sorted(seed_dirs):
                seed_path = os.path.join(round_path, seed_dir)
                files = sorted([f for f in os.listdir(seed_path) if f.endswith(".json")])
                files = files[:max_replays_per_seed]

                for fname in files:
                    with open(os.path.join(seed_path, fname)) as f:
                        replay = json.load(f)

                    initial_grid = replay["frames"][0]["grid"]
                    frames = replay["frames"]

                    for t in range(len(frames) - 1):
                        grid_t = frames[t]["grid"]
                        grid_t1 = frames[t + 1]["grid"]

                        for y in range(H):
                            for x in range(W):
                                ctx = _cell_context(initial_grid, x, y)
                                if ctx is None:
                                    continue
                                cls_t = TERRAIN_TO_CLASS.get(grid_t[y][x], 0)
                                cls_t1 = TERRAIN_TO_CLASS.get(grid_t1[y][x], 0)
                                regime_counts[regime][ctx][cls_t, cls_t1] += 1

        # Normalize to transition matrices
        for regime, counts_dict in regime_counts.items():
            matrices = {}
            for ctx, counts in counts_dict.items():
                row_sums = counts.sum(axis=1, keepdims=True)
                row_sums = np.maximum(row_sums, 1)
                matrices[ctx] = counts / row_sums
            self.regime_transitions[regime] = matrices

        print(f"[markov] Per-regime fit: {list(regime_counts.keys())}")
        for regime, matrices in self.regime_transitions.items():
            print(f"  {regime}: {len(matrices)} context keys")

    def fit_from_preprocessed(self, preprocessed_dir="data/preprocessed",
                              include_rounds: list[str] | None = None):
        """Fit from preprocessed .npz files instead of raw JSON replays.

        ~100x faster than fit() since it loads compact numpy arrays
        instead of parsing thousands of JSON files.
        """
        from gcp.preprocess_replays import load_transitions

        if not os.path.exists(preprocessed_dir):
            print(f"[markov] No preprocessed dir at {preprocessed_dir}, falling back to raw")
            return False

        round_dirs = [d for d in os.listdir(preprocessed_dir)
                      if os.path.isdir(os.path.join(preprocessed_dir, d))]
        if include_rounds is not None:
            round_dirs = [d for d in round_dirs if d in include_rounds]

        if not round_dirs:
            return False

        for round_id in sorted(round_dirs):
            try:
                transitions, direct_counts = load_transitions(round_id, preprocessed_dir)
            except (FileNotFoundError, Exception):
                continue

            for ctx, counts in transitions.items():
                self.transition_counts[ctx] += counts
            for ctx, counts in direct_counts.items():
                self.direct_counts[ctx] += counts
                self.direct_totals[ctx] += int(counts.sum())

        self.fitted = True
        n_contexts = len(self.transition_counts)
        total = sum(int(c.sum()) for c in self.transition_counts.values())
        print(f"[markov] Fitted from preprocessed: {len(round_dirs)} rounds, "
              f"{total:,} transitions across {n_contexts} contexts")
        return True

    def fit_per_round_from_preprocessed(self, preprocessed_dir="data/preprocessed",
                                         include_rounds: list[str] | None = None):
        """Fit per-round transition matrices from preprocessed data.

        Stores self.round_transitions[round_id][ctx] = (6,6) normalized matrix.
        Used by predict_weighted() for regime-weighted Markov prediction.
        """
        from gcp.preprocess_replays import load_transitions

        if not os.path.exists(preprocessed_dir):
            return False

        round_dirs = [d for d in os.listdir(preprocessed_dir)
                      if os.path.isdir(os.path.join(preprocessed_dir, d))]
        if include_rounds is not None:
            round_dirs = [d for d in round_dirs if d in include_rounds]

        if not round_dirs:
            return False

        for round_id in sorted(round_dirs):
            try:
                transitions, _ = load_transitions(round_id, preprocessed_dir)
            except (FileNotFoundError, Exception):
                continue

            # Normalize counts to transition probabilities
            matrices = {}
            for ctx, counts in transitions.items():
                row_sums = counts.sum(axis=1, keepdims=True)
                row_sums = np.maximum(row_sums, 1)
                matrices[ctx] = counts / row_sums

            self.round_transitions[round_id] = matrices

            # Also accumulate into global counts
            for ctx, counts in transitions.items():
                self.transition_counts[ctx] += counts

        self.fitted = True
        print(f"[markov] Per-round fit from preprocessed: {len(self.round_transitions)} rounds")
        return True

    def _extract_transitions(self, replay):
        """Extract transitions from one replay. Returns count of transitions."""
        frames = replay["frames"]
        initial_grid = frames[0]["grid"]
        count = 0

        for t in range(len(frames) - 1):
            grid_t = frames[t]["grid"]
            grid_t1 = frames[t + 1]["grid"]

            for y in range(H):
                for x in range(W):
                    ctx = _cell_context(initial_grid, x, y)
                    if ctx is None:
                        continue

                    cls_t = TERRAIN_TO_CLASS.get(grid_t[y][x], 0)
                    cls_t1 = TERRAIN_TO_CLASS.get(grid_t1[y][x], 0)
                    self.transition_counts[ctx][cls_t, cls_t1] += 1
                    count += 1

        # Also record direct year-0 → year-50
        grid_0 = frames[0]["grid"]
        grid_50 = frames[-1]["grid"]
        for y in range(H):
            for x in range(W):
                ctx = _cell_context(initial_grid, x, y)
                if ctx is None:
                    continue
                cls_50 = TERRAIN_TO_CLASS.get(grid_50[y][x], 0)
                self.direct_counts[ctx][cls_50] += 1
                self.direct_totals[ctx] += 1

        return count

    def _get_transition_matrix(self, ctx, regime=None):
        """Get normalized transition matrix for a context, optionally per-regime."""
        if regime and regime in self.regime_transitions:
            matrices = self.regime_transitions[regime]
            if ctx in matrices:
                return matrices[ctx]

        # Fall back to global transitions
        counts = self.transition_counts.get(ctx)
        if counts is None:
            return np.eye(NUM_CLASSES) / NUM_CLASSES  # uniform fallback

        row_sums = counts.sum(axis=1, keepdims=True)
        row_sums = np.maximum(row_sums, 1)
        return counts / row_sums

    def predict(self, initial_grid, n_steps=50, regime=None, blend_direct=0.3):
        """Predict year-50 distributions by applying transition matrices.

        For each cell:
        1. Compute context from initial grid
        2. Get transition matrix for that context
        3. Start from one-hot for initial terrain class
        4. Apply matrix n_steps times (via matrix power)
        5. Optionally blend with direct year-0→year-50 observations

        Args:
            initial_grid: 40x40 terrain grid
            n_steps: number of transition steps (default 50)
            regime: "survival", "collapse", or None for global
            blend_direct: weight for direct observations (0-1)

        Returns:
            (40, 40, 6) probability distribution
        """
        grid = initial_grid
        if not isinstance(grid, np.ndarray):
            grid = np.array(grid)

        pred = np.zeros((H, W, NUM_CLASSES))

        # Cache matrix powers per context
        power_cache = {}

        for y in range(H):
            for x in range(W):
                terrain = grid[y, x] if grid.ndim == 2 else grid[y][x]

                # Static cells
                if terrain == OCEAN:
                    pred[y, x, 0] = 1.0
                    continue
                if terrain == MOUNTAIN:
                    pred[y, x, 5] = 1.0
                    continue

                ctx = _cell_context(initial_grid, x, y)
                if ctx is None:
                    pred[y, x, 0] = 1.0
                    continue

                # Get or compute matrix power
                cache_key = (ctx, regime)
                if cache_key not in power_cache:
                    T = self._get_transition_matrix(ctx, regime)
                    power_cache[cache_key] = np.linalg.matrix_power(T, n_steps)
                T_n = power_cache[cache_key]

                # Start from one-hot for initial terrain class
                initial_cls = TERRAIN_TO_CLASS.get(int(terrain), 0)
                one_hot = np.zeros(NUM_CLASSES)
                one_hot[initial_cls] = 1.0

                # Apply transition matrix
                markov_pred = one_hot @ T_n

                # Blend with direct observations if available
                if blend_direct > 0 and ctx in self.direct_counts:
                    total = self.direct_totals[ctx]
                    if total > 5:  # need enough samples
                        direct_pred = self.direct_counts[ctx] / total
                        markov_pred = ((1 - blend_direct) * markov_pred +
                                       blend_direct * direct_pred)

                pred[y, x] = markov_pred

        # Normalize
        pred = np.maximum(pred, 0.005)
        pred /= pred.sum(axis=-1, keepdims=True)
        return pred

    def fit_per_round(self, replay_dir="data/replays", max_replays_per_seed=50,
                      include_rounds: list[str] | None = None):
        """Build per-round transition matrices for weighted prediction.

        Stores self.round_transitions[round_id][context_key] = (6, 6) transition matrix.
        """
        self.round_transitions = {}

        if not os.path.isdir(replay_dir):
            return

        for round_id in sorted(os.listdir(replay_dir)):
            round_dir = os.path.join(replay_dir, round_id)
            if not os.path.isdir(round_dir):
                continue
            if include_rounds is not None and round_id not in include_rounds:
                continue

            counts = defaultdict(lambda: np.zeros((NUM_CLASSES, NUM_CLASSES)))

            for seed_name in sorted(os.listdir(round_dir)):
                seed_dir = os.path.join(round_dir, seed_name)
                if not os.path.isdir(seed_dir):
                    continue

                replay_files = sorted(
                    f for f in os.listdir(seed_dir) if f.endswith(".json")
                )[:max_replays_per_seed]

                for fname in replay_files:
                    try:
                        with open(os.path.join(seed_dir, fname)) as f:
                            data = json.load(f)
                    except (json.JSONDecodeError, OSError):
                        continue

                    frames = data.get("frames", [])
                    if len(frames) < 2:
                        continue

                    initial_grid = frames[0]["grid"]
                    for fi in range(len(frames) - 1):
                        grid_a = frames[fi]["grid"]
                        grid_b = frames[fi + 1]["grid"]
                        for y in range(len(grid_a)):
                            for x in range(len(grid_a[0])):
                                ctx = _cell_context(initial_grid, x, y)
                                if ctx is None:
                                    continue
                                cls_a = TERRAIN_TO_CLASS.get(grid_a[y][x], 0)
                                cls_b = TERRAIN_TO_CLASS.get(grid_b[y][x], 0)
                                counts[ctx][cls_a, cls_b] += 1

            if counts:
                matrices = {}
                for ctx, count_matrix in counts.items():
                    row_sums = count_matrix.sum(axis=1, keepdims=True)
                    row_sums = np.maximum(row_sums, 1e-10)
                    matrices[ctx] = count_matrix / row_sums
                self.round_transitions[round_id] = matrices

        self.fitted = True

    def predict_weighted(self, initial_grid, round_weights: dict[str, float],
                         n_steps: int = 50) -> np.ndarray | None:
        """Predict using weighted combination of per-round transition matrices.

        Args:
            initial_grid: 2D grid (list-of-lists or ndarray).
            round_weights: {round_id: weight} for blending per-round matrices.
            n_steps: Number of simulation steps (default 50).

        Returns:
            (H, W, 6) prediction array, or None if no data.
        """
        if not hasattr(self, 'round_transitions') or not self.round_transitions:
            return None

        grid = initial_grid if isinstance(initial_grid, list) else initial_grid.tolist()
        h = len(grid)
        w = len(grid[0]) if h > 0 else 0

        result = np.zeros((h, w, NUM_CLASSES))

        # Cache P^n_steps per context key to avoid redundant matrix powers
        powered_cache = {}

        for y in range(h):
            for x in range(w):
                ctx = _cell_context(grid, x, y)
                if ctx is None:
                    cls = TERRAIN_TO_CLASS.get(grid[y][x], 0)
                    result[y, x, cls] = 1.0
                    continue

                if ctx not in powered_cache:
                    # Weighted average of per-round matrices
                    weighted_matrix = np.zeros((NUM_CLASSES, NUM_CLASSES))
                    total_weight = 0.0
                    for rid, w_r in round_weights.items():
                        if rid in self.round_transitions and ctx in self.round_transitions[rid]:
                            weighted_matrix += w_r * self.round_transitions[rid][ctx]
                            total_weight += w_r

                    if total_weight < 1e-10:
                        powered_cache[ctx] = None
                    else:
                        weighted_matrix /= total_weight
                        powered_cache[ctx] = np.linalg.matrix_power(
                            weighted_matrix.astype(np.float64), n_steps
                        )

                P = powered_cache[ctx]
                if P is None:
                    result[y, x, 0] = 1.0
                    continue

                initial_cls = TERRAIN_TO_CLASS.get(grid[y][x], 0)
                result[y, x] = P[initial_cls]

        return result

    def predict_regime_blend(self, initial_grid, regime="survival",
                             confidence=0.5, n_steps=50):
        """Predict with regime-weighted blend of transition matrices.

        High confidence → use regime-specific matrix.
        Low confidence → blend survival and collapse predictions.
        """
        if not self.regime_transitions:
            return self.predict(initial_grid, n_steps=n_steps)

        regime_pred = self.predict(initial_grid, n_steps=n_steps, regime=regime)

        if confidence > 0.8:
            return regime_pred

        # Blend with global prediction
        global_pred = self.predict(initial_grid, n_steps=n_steps, regime=None)
        blended = confidence * regime_pred + (1 - confidence) * global_pred
        blended = np.maximum(blended, 0.005)
        blended /= blended.sum(axis=-1, keepdims=True)
        return blended

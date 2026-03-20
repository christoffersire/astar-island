#!/usr/bin/env python3
"""
Bayesian terrain predictor using Dirichlet-Categorical conjugate model.

Replaces flat lookup tables with proper Bayesian updating:
  Task 1: DirichletCell — per-cell Dirichlet posterior
  Task 2: Context-based prior factory — informed priors from map context
  Task 3: BayesianGridPredictor — full-grid prediction engine
"""

import numpy as np

# ── Constants ────────────────────────────────────────────────────────────────

NUM_CLASSES = 6
W, H = 40, 40

# Terrain codes (redefined here to avoid circular imports with feature_predictor)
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

_DIRS8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


# ══════════════════════════════════════════════════════════════════════════════
# Task 1: DirichletCell
# ══════════════════════════════════════════════════════════════════════════════

class DirichletCell:
    """Single-cell Dirichlet-Categorical conjugate model.

    Maintains a Dirichlet posterior over NUM_CLASSES terrain probabilities.
    The posterior is parameterised by alpha (concentration) vector; the
    predictive distribution is the posterior mean.
    """

    def __init__(self, prior_alpha: np.ndarray):
        """Initialise with a Dirichlet prior.

        Args:
            prior_alpha: np.array of shape (NUM_CLASSES,) — Dirichlet concentration.
        """
        self.alpha = np.array(prior_alpha, dtype=np.float64)
        self.n_observations = 0

    def update(self, terrain_class: int) -> None:
        """Observe a single terrain class and update the posterior."""
        self.alpha[terrain_class] += 1.0
        self.n_observations += 1

    def update_batch(self, counts: np.ndarray) -> None:
        """Observe a vector of class counts and update the posterior.

        Args:
            counts: np.array of shape (NUM_CLASSES,) — count per class.
        """
        counts = np.asarray(counts, dtype=np.float64)
        self.alpha += counts
        self.n_observations += int(counts.sum())

    def predict(self, floor: float = 0.01) -> np.ndarray:
        """Return posterior predictive (posterior mean) with floor enforcement.

        Every class gets at least `floor` probability mass; the result is
        renormalised to sum to 1.  Uses an iterative clamp-and-redistribute
        approach so that renormalisation never pushes floored values back below
        the floor.
        """
        mean = self.alpha / self.alpha.sum()
        if floor <= 0.0:
            return mean

        # Iterative floor enforcement: clamp small values, redistribute
        # remaining mass among unclamped entries.  Converges in at most
        # NUM_CLASSES iterations.
        for _ in range(NUM_CLASSES):
            below = mean < floor
            if not below.any():
                break
            n_below = below.sum()
            reserved = floor * n_below
            free_mass = mean[~below].sum()
            # Scale the unclamped entries so total is 1
            if free_mass > 0:
                mean[~below] *= (1.0 - reserved) / free_mass
            mean[below] = floor

        # Final safety normalisation (handles float rounding)
        mean /= mean.sum()
        return mean

    def entropy(self) -> float:
        """Shannon entropy of the posterior predictive distribution."""
        p = self.alpha / self.alpha.sum()
        p_safe = np.maximum(p, 1e-15)
        return float(-np.sum(p_safe * np.log(p_safe)))


# ══════════════════════════════════════════════════════════════════════════════
# Task 2: Context-based prior factory
# ══════════════════════════════════════════════════════════════════════════════

def compute_cell_context(grid, x: int, y: int) -> dict:
    """Compute contextual features for cell (x, y) on the initial grid.

    Args:
        grid: 2-D list or array, indexed as grid[y][x].
        x: column index.
        y: row index.

    Returns:
        dict with keys:
            adjacent_forests, adjacent_ocean, adjacent_settlements,
            adjacent_mountains, is_coastal, dist_to_nearest_settlement,
            nearby_settlement_count, is_isolated.
    """
    h = len(grid)
    w = len(grid[0]) if h > 0 else 0

    adj_forests = 0
    adj_ocean = 0
    adj_settlements = 0
    adj_mountains = 0

    for dy, dx in _DIRS8:
        nx, ny = x + dx, y + dy
        if 0 <= nx < w and 0 <= ny < h:
            cell = grid[ny][nx]
            if cell == FOREST:
                adj_forests += 1
            elif cell == OCEAN:
                adj_ocean += 1
            elif cell in (SETTLEMENT, PORT):
                adj_settlements += 1
            elif cell == MOUNTAIN:
                adj_mountains += 1

    is_coastal = adj_ocean > 0

    # Chebyshev distance to nearest settlement/port, and count within radius 5
    dist_to_nearest = max(w, h)  # large sentinel
    nearby_count = 0
    radius = 5

    for sy in range(h):
        for sx in range(w):
            if (sx, sy) == (x, y):
                continue
            if grid[sy][sx] in (SETTLEMENT, PORT):
                d = max(abs(sx - x), abs(sy - y))  # Chebyshev
                if d < dist_to_nearest:
                    dist_to_nearest = d
                if d <= radius:
                    nearby_count += 1

    # If no settlement found at all, keep dist as the sentinel
    is_isolated = nearby_count == 0

    return {
        "adjacent_forests": adj_forests,
        "adjacent_ocean": adj_ocean,
        "adjacent_settlements": adj_settlements,
        "adjacent_mountains": adj_mountains,
        "is_coastal": is_coastal,
        "dist_to_nearest_settlement": dist_to_nearest,
        "nearby_settlement_count": nearby_count,
        "is_isolated": is_isolated,
    }


def get_prior_alpha(initial_terrain: int, context: dict) -> np.ndarray:
    """Return a Dirichlet alpha vector informed by terrain type and context.

    Args:
        initial_terrain: raw terrain code of the cell.
        context: dict produced by compute_cell_context.

    Returns:
        np.array of shape (NUM_CLASSES,).
    """
    # Classes: [Empty/Plains/Ocean=0, Settlement=1, Port=2, Ruin=3, Forest=4, Mountain=5]

    if initial_terrain == OCEAN:
        return np.array([50.0, 0.01, 0.01, 0.01, 0.01, 0.01])

    if initial_terrain == MOUNTAIN:
        return np.array([0.01, 0.01, 0.01, 0.01, 0.01, 50.0])

    if initial_terrain == SETTLEMENT:
        adj_f = context["adjacent_forests"]
        is_iso = context["is_isolated"]
        nearby = context["nearby_settlement_count"]

        # Base settlement prior
        alpha = np.array([0.3, 2.0, 0.3, 0.3, 0.5, 0.01])

        # More adjacent forest -> higher forest class probability
        if adj_f >= 2:
            alpha[4] += 1.0  # forest class

        # Isolated settlements tend to stay settlement-heavy
        if is_iso:
            alpha[1] += 1.0

        # Clustered settlements get a slight boost to empty/plains (spread)
        if nearby >= 3:
            alpha[0] += 0.5

        return alpha

    if initial_terrain == PORT:
        return np.array([0.1, 0.3, 2.0, 0.3, 0.1, 0.01])

    if initial_terrain in (PLAINS, EMPTY):
        dist = context["dist_to_nearest_settlement"]
        if dist <= 2:
            # Close to settlement: could become settlement or stay empty
            return np.array([1.0, 1.0, 0.3, 0.3, 0.5, 0.1])
        elif dist <= 5:
            return np.array([2.0, 0.3, 0.1, 0.2, 0.5, 0.1])
        else:
            # Far from settlement: likely stays empty/plains
            return np.array([5.0, 0.1, 0.05, 0.1, 0.3, 0.1])

    if initial_terrain == FOREST:
        dist = context["dist_to_nearest_settlement"]
        if dist <= 3:
            return np.array([0.3, 0.3, 0.1, 0.3, 3.0, 0.1])
        else:
            return np.array([0.1, 0.05, 0.02, 0.1, 5.0, 0.05])

    if initial_terrain == RUIN:
        return np.array([0.2, 0.3, 0.05, 1.0, 1.0, 0.01])

    # Fallback: uninformative
    return np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])


# ══════════════════════════════════════════════════════════════════════════════
# Task 3: BayesianGridPredictor
# ══════════════════════════════════════════════════════════════════════════════

class BayesianGridPredictor:
    """Full-grid Bayesian predictor that maintains a DirichletCell per cell.

    Supports observation (viewport updates) and prediction with adaptive floors.
    """

    def __init__(self, initial_grid, calibrated_priors=None,
                 prior_predictions=None, prior_strength=5.0):
        """Initialise from the initial (visible) grid.

        Args:
            initial_grid: 2-D list or array, shape (H, W), raw terrain codes.
            calibrated_priors: optional dict mapping (terrain, context_key) -> alpha.
                               If None, uses get_prior_alpha.
            prior_predictions: optional (H, W, 6) array of probability predictions
                               (e.g. from feature_predictor.predict_feature_lookup).
                               Converted to Dirichlet alphas: pred * prior_strength + eps.
                               Takes precedence over calibrated_priors and defaults.
            prior_strength: total Dirichlet concentration when using prior_predictions.
                           Higher = trust the prior more vs observations.
                           Static cells (ocean/mountain) always get strength 50.
        """
        self.grid = initial_grid
        self.h = len(initial_grid)
        self.w = len(initial_grid[0]) if self.h > 0 else 0
        self.calibrated_priors = calibrated_priors
        self.prior_predictions = np.asarray(prior_predictions) if prior_predictions is not None else None
        self.prior_strength = prior_strength

        self.cells = [[None] * self.w for _ in range(self.h)]
        for y in range(self.h):
            for x in range(self.w):
                terrain = initial_grid[y][x]
                alpha = self._get_prior_for_cell(y, x, terrain)
                self.cells[y][x] = DirichletCell(alpha)

    def _get_prior_for_cell(self, y: int, x: int, terrain: int) -> np.ndarray:
        """Get Dirichlet prior alpha for cell (y, x).

        Priority order:
        1. prior_predictions (H,W,6) array — converted to alpha
        2. calibrated_priors dict — looked up by context bucket
        3. get_prior_alpha() — hand-coded domain-knowledge defaults

        Static cells (ocean/mountain) always get strong priors (alpha_0=50)
        regardless of source, since they never change.
        """
        # Static cells — always use strong fixed priors
        if terrain == OCEAN:
            return np.array([50.0, 0.01, 0.01, 0.01, 0.01, 0.01])
        if terrain == MOUNTAIN:
            return np.array([0.01, 0.01, 0.01, 0.01, 0.01, 50.0])

        # Source 1: prior_predictions array (e.g. from feature lookup)
        if self.prior_predictions is not None:
            pred = self.prior_predictions[y, x]
            # Convert probability prediction to Dirichlet alpha
            alpha = pred * self.prior_strength + 0.01
            return alpha

        # Source 2: calibrated_priors dict
        if self.calibrated_priors is not None:
            ctx = compute_cell_context(self.grid, x, y)
            bucket = (
                int(terrain),
                min(ctx.get('dist_to_nearest_settlement', 100), 10),
                ctx.get('adjacent_forests', 0),
                ctx.get('is_coastal', False),
            )
            if bucket in self.calibrated_priors:
                return np.array(self.calibrated_priors[bucket], dtype=np.float64)

        # Source 3: hand-coded defaults
        ctx = compute_cell_context(self.grid, x, y)
        return get_prior_alpha(terrain, ctx)

    def observe(self, vp_x: int, vp_y: int, vp_w: int, vp_h: int,
                grid_observation) -> None:
        """Update cells within the viewport with observed class data.

        Args:
            vp_x, vp_y: top-left corner of viewport (column, row).
            vp_w, vp_h: width and height of viewport.
            grid_observation: 2-D array of shape (vp_h, vp_w) containing
                              raw terrain codes for the observed area.
        """
        for oy in range(vp_h):
            for ox in range(vp_w):
                gy = vp_y + oy
                gx = vp_x + ox
                if 0 <= gy < self.h and 0 <= gx < self.w:
                    raw_terrain = grid_observation[oy][ox]
                    cls = TERRAIN_TO_CLASS.get(raw_terrain, 0)
                    self.cells[gy][gx].update(cls)

    def predict_all(self, floor: float = 0.01) -> np.ndarray:
        """Return full prediction tensor of shape (H, W, NUM_CLASSES).

        Each cell's prediction is the Dirichlet posterior mean with floor
        enforcement and renormalisation.
        """
        pred = np.zeros((self.h, self.w, NUM_CLASSES))
        for y in range(self.h):
            for x in range(self.w):
                pred[y, x] = self.cells[y][x].predict(floor=floor)
        return pred

    def predict_all_adaptive_floor(self, min_floor: float = 0.005,
                                   max_floor: float = 0.03) -> np.ndarray:
        """Return predictions with per-cell adaptive floor.

        Low-confidence cells get a higher floor (more hedging);
        high-confidence cells get a lower floor (sharper predictions).
        """
        pred = np.zeros((self.h, self.w, NUM_CLASSES))
        for y in range(self.h):
            for x in range(self.w):
                cell = self.cells[y][x]
                conf = self._cell_confidence(cell)
                # Interpolate: high confidence -> min_floor, low -> max_floor
                floor = max_floor - conf * (max_floor - min_floor)
                pred[y, x] = cell.predict(floor=floor)
        return pred

    def get_uncertainty_map(self) -> np.ndarray:
        """Return entropy map of shape (h, w)."""
        ent = np.zeros((self.h, self.w))
        for y in range(self.h):
            for x in range(self.w):
                ent[y, x] = self.cells[y][x].entropy()
        return ent

    @staticmethod
    def _cell_confidence(cell: DirichletCell) -> float:
        """Confidence score in [0, 1] derived from total concentration.

        Higher alpha_sum means more evidence -> higher confidence.
        Uses a saturating function: conf = 1 - 1/(1 + alpha_sum/10).
        """
        alpha_sum = cell.alpha.sum()
        return 1.0 - 1.0 / (1.0 + alpha_sum / 10.0)

"""Continuous regime estimation for Astar Island.

Three-layer estimator:
  - MapPriorModel: round-level map features -> survival rate estimate
  - BayesianRefiner: live observation updates via Beta-Binomial
  - ContinuousRegimeEstimator: orchestrator
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from components.feature_lookup import load_cache, extract_seeds
from components.regime_detection import BetaRegimeEstimator, classify_round_regime
from core.grid import analyze_map


@dataclass
class RegimeEstimate:
    """Output of regime estimation at any stage."""

    survival_rate: float
    confidence: float
    feature_contributions: dict[str, float] = field(default_factory=dict)
    method: str = "unknown"


# All extracted feature names (full set for reporting)
_FEATURE_NAMES = [
    "n_settlements",
    "n_ports",
    "coastal_settlements",
    "n_forests",
    "n_mountains",
    "port_to_settlement_ratio",
    "quadrant_balance_std",
]

# Features used for Ridge fitting — domain-informed subset that avoids
# overfitting with small training sets.  port_to_settlement_ratio is the
# strongest univariate predictor of collapse (-0.89 correlation), and
# coastal_settlements adds orthogonal geographic signal.
_ACTIVE_FEATURE_INDICES = [
    _FEATURE_NAMES.index("n_ports"),
    _FEATURE_NAMES.index("coastal_settlements"),
    _FEATURE_NAMES.index("n_mountains"),
    _FEATURE_NAMES.index("port_to_settlement_ratio"),
    _FEATURE_NAMES.index("quadrant_balance_std"),
]


def _extract_map_features(grid: np.ndarray) -> np.ndarray:
    """Extract round-level features from an initial grid.

    Returns a 1-D array of shape (len(_FEATURE_NAMES),).
    """
    analysis = analyze_map(grid)
    n_settlements = analysis.n_settlements
    n_ports = analysis.n_ports
    n_mountains = analysis.terrain_distribution.get(5, 0)
    port_to_settlement_ratio = (
        n_ports / n_settlements if n_settlements > 0 else 0.0
    )
    quadrant_balance_std = float(np.std(analysis.quadrant_balance))

    return np.array(
        [
            n_settlements,
            n_ports,
            analysis.coastal_settlements,
            analysis.n_forests,
            n_mountains,
            port_to_settlement_ratio,
            quadrant_balance_std,
        ],
        dtype=float,
    )


class MapPriorModel:
    """Ridge regression from map features to survival rate.

    Uses the initial grid's structural features (settlement count, port ratio,
    mountain count, etc.) to predict the round's survival rate before any
    observations are made.

    A fixed domain-informed feature subset is used for the regression to
    prevent overfitting with small training sets (n ~ 6-14 rounds).  All
    features are still extracted and the active ones are reported in
    ``feature_contributions``.
    """

    def __init__(self, cache_path: str = "data/ground_truth/cache.json"):
        self.cache_path = cache_path
        self.fitted = False
        self.model_: Ridge | None = None
        self.scaler_: StandardScaler | None = None
        self.round_survival_rates_: dict[str, float] = {}
        self.round_grids_: dict[str, np.ndarray] = {}
        self._residual_std: float = 0.0

    def fit(self, exclude_rounds: list[str] | None = None) -> None:
        """Fit Ridge regression on ground truth cache.

        Args:
            exclude_rounds: list of round_ids to exclude (for LOO evaluation).
        """
        cache = load_cache(self.cache_path)
        seeds = extract_seeds(cache)

        # Group seeds by round
        by_round: dict[str, list] = defaultdict(list)
        for s in seeds:
            by_round[s["round_id"]].append(s)

        exclude = set(exclude_rounds or [])

        # Compute per-round features and survival rates
        X_rows = []
        y_rows = []
        for rid, rseeds in by_round.items():
            # Always store round data for LOO access (even if excluded from fit)
            grid = np.array(rseeds[0]["initial_grid"])
            _, surv = classify_round_regime(rseeds)
            self.round_survival_rates_[rid] = surv
            self.round_grids_[rid] = grid

            if rid in exclude:
                continue

            features = _extract_map_features(grid)
            X_rows.append(features)
            y_rows.append(surv)

        X_all = np.array(X_rows)
        y = np.array(y_rows)

        # Use the fixed active feature subset
        X = X_all[:, _ACTIVE_FEATURE_INDICES]

        # Fit scaler + Ridge
        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X)

        self.model_ = Ridge(alpha=1.0)
        self.model_.fit(X_scaled, y)

        # Compute LOO residual std for confidence estimation
        # Use proper LOO with scaler refitting per fold to avoid leakage
        if len(X) > 2:
            residuals = []
            for i in range(len(X)):
                X_train = np.delete(X, i, axis=0)
                y_train = np.delete(y, i)
                loo_scaler = StandardScaler()
                X_train_scaled = loo_scaler.fit_transform(X_train)
                X_test_scaled = loo_scaler.transform(X[[i]])
                loo_model = Ridge(alpha=1.0)
                loo_model.fit(X_train_scaled, y_train)
                pred = loo_model.predict(X_test_scaled)[0]
                residuals.append(y[i] - pred)
            self._residual_std = float(np.std(residuals))
        else:
            self._residual_std = 0.2  # conservative default

        self.fitted = True

    def predict(self, grid: np.ndarray) -> RegimeEstimate:
        """Predict survival rate from initial grid features.

        Args:
            grid: 2-D numpy array of terrain codes, shape (H, W).

        Returns:
            RegimeEstimate with survival_rate clamped to [0, 1].
        """
        if not self.fitted:
            raise RuntimeError("MapPriorModel has not been fitted. Call fit() first.")

        arr = grid if isinstance(grid, np.ndarray) else np.asarray(grid)
        features = _extract_map_features(arr)

        # Select active features for prediction
        X = features[_ACTIVE_FEATURE_INDICES].reshape(1, -1)
        X_scaled = self.scaler_.transform(X)

        raw_pred = float(self.model_.predict(X_scaled)[0])
        survival_rate = float(np.clip(raw_pred, 0.0, 1.0))

        # Feature contributions: coefficient * scaled feature value
        # Report only for active features; zero for inactive ones.
        scaled_features = X_scaled[0]
        contributions: dict[str, float] = {}
        active_idx = 0
        for i, name in enumerate(_FEATURE_NAMES):
            if i in _ACTIVE_FEATURE_INDICES:
                contributions[name] = float(
                    self.model_.coef_[active_idx] * scaled_features[active_idx]
                )
                active_idx += 1
            else:
                contributions[name] = 0.0

        # Confidence: inverse of residual std, mapped to [0, 1]
        # Lower residual std -> higher confidence
        confidence = float(np.clip(1.0 - 2.0 * self._residual_std, 0.1, 0.95))

        return RegimeEstimate(
            survival_rate=survival_rate,
            confidence=confidence,
            feature_contributions=contributions,
            method="map_prior",
        )


class BayesianRefiner:
    """Bayesian observation updater wrapping BetaRegimeEstimator.

    Initializes Beta prior from MapPriorModel output instead of
    hardcoded mu_surv/mu_coll defaults.
    """

    def __init__(self, prior: RegimeEstimate):
        self.prior = prior
        concentration = max(1.0, prior.confidence * 10.0)
        sr = max(0.01, min(0.99, prior.survival_rate))
        alpha = sr * concentration
        beta = (1.0 - sr) * concentration
        self.beta_estimator = BetaRegimeEstimator(
            mu_surv=0.40,
            mu_coll=0.04,
            alpha=alpha,
            beta=beta,
        )

    def update(self, observations: list, initial_grid) -> RegimeEstimate:
        """Update the Beta posterior from viewport observations.

        Args:
            observations: list of dicts with keys vx, vy, vw, vh, grid.
            initial_grid: the round's initial grid (list-of-lists or ndarray).

        Returns:
            Updated RegimeEstimate with method="observation_refined".
        """
        for obs in observations:
            self.beta_estimator.update_from_viewport(
                obs["grid"],
                initial_grid,
                obs["vx"],
                obs["vy"],
                obs.get("vw", len(obs["grid"][0])),
                obs.get("vh", len(obs["grid"])),
            )
        return RegimeEstimate(
            survival_rate=self.beta_estimator.mean(),
            confidence=min(1.0, self.prior.confidence + 0.1 * len(observations)),
            feature_contributions=self.prior.feature_contributions,
            method="observation_refined",
        )

    def blend_weight(self) -> float:
        """Return the gamma-scaled blend weight from the Beta estimator."""
        return self.beta_estimator.blend_weight()


class ContinuousRegimeEstimator:
    """Orchestrates map-prior estimation and Bayesian observation refinement.

    Optionally wraps a CellTransitionModel for cell-level predictions
    (requires XGBoost + replay data; lazy-loaded).
    """

    def __init__(
        self,
        cache_path: str = "data/ground_truth/cache.json",
        replay_dir: str = "data/replays",
        exclude_rounds: list[str] | None = None,
    ):
        self.cache_path = cache_path
        self.replay_dir = replay_dir
        self.exclude_rounds = exclude_rounds
        self.map_prior = MapPriorModel(cache_path=cache_path)
        self.map_prior.fit(exclude_rounds=exclude_rounds)
        self._cell_model = None  # Lazy-loaded

    def estimate_from_map(self, initial_grid: np.ndarray) -> RegimeEstimate:
        """Predict survival rate from the initial grid using map-prior model."""
        return self.map_prior.predict(initial_grid)

    def refine_from_observations(
        self,
        estimate: RegimeEstimate,
        observations: list,
        initial_grid,
    ) -> RegimeEstimate:
        """Refine an estimate using viewport observations via Bayesian updating."""
        refiner = BayesianRefiner(estimate)
        return refiner.update(observations, initial_grid)

    def cell_transition_probs(
        self,
        initial_grid: np.ndarray,
        regime_estimate: float,
    ) -> np.ndarray:
        """Predict (H, W, 6) per-cell distributions using CellTransitionModel.

        Lazy-loads the cell model on first call.
        """
        if self._cell_model is None:
            import os

            from components.cell_transition_model import CellTransitionModel

            self._cell_model = CellTransitionModel()
            if os.path.exists(self.replay_dir):
                include = (
                    None
                    if self.exclude_rounds is None
                    else [
                        d
                        for d in os.listdir(self.replay_dir)
                        if d not in (self.exclude_rounds or [])
                    ]
                )
                self._cell_model.fit(
                    replay_dir=self.replay_dir,
                    include_rounds=include,
                    max_replays_per_seed=20,
                )
        analysis = analyze_map(initial_grid)
        round_features = {
            "n_ports": analysis.n_ports,
            "n_settlements": analysis.n_settlements,
            "n_coastal": analysis.coastal_settlements,
        }
        return self._cell_model.predict(initial_grid, round_features)

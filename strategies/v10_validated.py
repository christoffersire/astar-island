"""V10 Strategy: Class-aware floors + cross-seed pooling + 2D regime kernel + confidence-dependent Markov.

Clean rewrite integrating all empirically validated improvements over V9:
  1. Phase 1: ParameterExtractor for wealth_port (2D regime vector)
  2. Phase 2: Detection observations accumulated into seed_obs_counts[0]/seed_observed[0]
  3. Phase 3: 2D-kernel-weighted feature lookup + confidence-dependent Markov blend
  4. Phase 4: Augmented Dirichlet update with cross-seed pooling
  5. Phase 5: Class-aware floor (enforce_class_aware_floor) instead of enforce_floor + normalize
"""
from __future__ import annotations

import math
import os
import numpy as np
from collections import defaultdict

from strategies.base import Strategy
from core.types import (
    MapAnalysis, PredictionResult,
    H, W, NUM_CLASSES, TERRAIN_TO_CLASS,
    OCEAN, MOUNTAIN, SETTLEMENT, PORT, PLAINS, EMPTY, FOREST,
)
from core.scoring import entropy
from components.feature_lookup import (
    load_cache, extract_seeds, extract_cell_features,
    build_feature_lookup, build_terrain_baseline, predict_feature_lookup,
    normalize_pred,
)
from components.regime_detection import (
    select_regime_detection_viewports,
)
from components.regime_estimator import ContinuousRegimeEstimator
from components.class_aware_floor import enforce_class_aware_floor

try:
    from components.markov_predictor import MarkovPredictor
except ImportError:
    MarkovPredictor = None  # type: ignore[misc,assignment]

try:
    from components.parameter_extractor import ParameterExtractor
except ImportError:
    ParameterExtractor = None  # type: ignore[misc,assignment]

# Static terrains that never change
_STATIC_TERRAINS = frozenset({OCEAN, MOUNTAIN})


class V10Strategy(Strategy):
    """V10: class-aware floors + cross-seed pooling + 2D regime kernel + confidence-dependent Markov.

    Pipeline:
        Phase 1: Parameter-based regime estimation (2D: survival_rate + wealth_port)
        Phase 2: Regime detection queries on seed 0 (observations accumulated)
        Phase 3: 2D-kernel-weighted feature lookup + confidence-dependent Markov blend
        Phase 4: Observation queries + augmented cross-seed Dirichlet pooling
        Phase 5: Class-aware floor + normalize
    """

    name = "v10_validated"
    description = (
        "V10: class-aware floors + cross-seed pooling + 2D regime kernel + "
        "confidence-dependent Markov."
    )

    def __init__(
        self,
        bandwidth=(0.10, 0.05),
        markov_base=0.00,
        markov_uncertainty_bonus=0.00,
        regime_dims=1,
        cross_seed_weight=0.10,
        tune_hyperparams=False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.bandwidth = bandwidth
        self.markov_base = markov_base
        self.markov_uncertainty_bonus = markov_uncertainty_bonus
        self.regime_dims = regime_dims
        self.cross_seed_weight = cross_seed_weight
        self.tune_hyperparams = tune_hyperparams

    def recommended_for(self, map_analysis: MapAnalysis) -> float:
        """V10 is our best general approach."""
        return 0.95

    def query_budget(self) -> tuple[int, int]:
        return (10, 50)

    def predict(
        self,
        round_id: str,
        initial_states: list,
        query_fn,
        budget: int,
    ) -> PredictionResult:
        """Run the full V10 pipeline."""
        n_seeds = len(initial_states)
        seed0_grid = np.asarray(initial_states[0]["grid"])

        # ── Phase 1: Parameter-based regime estimation ────────────────────
        exclude = [round_id] if self.train_round_ids is None else None
        estimator = ContinuousRegimeEstimator(
            cache_path=self.cache_path,
            replay_dir=self.replay_dir,
            exclude_rounds=exclude,
        )
        map_estimate = estimator.estimate_from_map(seed0_grid)

        # Extract wealth_port via ParameterExtractor (prefer preprocessed)
        wealth_port = -0.27  # default
        param_extractor = None
        try:
            if ParameterExtractor is not None:
                param_extractor = ParameterExtractor(replay_dir=self.replay_dir)
                preprocessed_dir = os.path.join(os.path.dirname(self.replay_dir), "preprocessed")
                fitted = param_extractor.fit_from_preprocessed(
                    preprocessed_dir=preprocessed_dir, exclude_rounds=exclude
                )
                if not fitted:
                    param_extractor.fit(exclude_rounds=exclude)
                wealth_port = param_extractor.default_wealth_port()
        except Exception:
            pass  # Fall back to default if no replay data

        est_surv = map_estimate.survival_rate
        est_vector = (est_surv, wealth_port)

        # Effective bandwidths: when regime_dims=1, ignore wealth dimension
        if self.regime_dims == 1:
            effective_bandwidths = (self.bandwidth[0], float('inf'))
        else:
            effective_bandwidths = self.bandwidth

        # ── Phase 2: Adaptive detection budget + queries on seed 0 ────────
        n_detection = int(2 + 8 * (1 - map_estimate.confidence))
        n_detection = min(n_detection, budget // 2)

        viewports = select_regime_detection_viewports(
            seed0_grid, n_viewports=n_detection
        )

        # Initialize obs tracking for ALL seeds BEFORE detection queries
        seed_obs_counts = [
            np.zeros((H, W, NUM_CLASSES), dtype=np.float64)
            for _ in range(n_seeds)
        ]
        seed_observed = [
            np.zeros((H, W), dtype=bool)
            for _ in range(n_seeds)
        ]

        detection_obs = []
        queries_used = 0
        for vx, vy, vw, vh in viewports[:n_detection]:
            vw = min(vw, W - vx)
            vh = min(vh, H - vy)
            result = query_fn(round_id, 0, vx, vy, vw, vh)
            detection_obs.append({
                "vx": vx, "vy": vy, "vw": vw, "vh": vh,
                "grid": result["grid"],
            })
            queries_used += 1

            # Accumulate detection observations into seed 0's tracking
            self._accumulate_observations(
                result["grid"], vx, vy, vw, vh,
                seed_obs_counts[0],
                seed_observed[0],
            )

        # ── Phase 3: Refine regime + 2D-kernel-weighted feature lookup ────
        refined_estimate = estimator.refine_from_observations(
            map_estimate, detection_obs, initial_states[0]["grid"]
        )
        est_surv = refined_estimate.survival_rate
        confidence = refined_estimate.confidence

        # Update regime vector with refined survival rate
        est_vector = (est_surv, wealth_port)

        # Load training data
        seeds, round_survivals = self._load_training_data(round_id)

        if seeds:
            # Get training regime vectors from ParameterExtractor for each round
            train_vectors: dict[str, tuple[float, float]] = {}
            if param_extractor is not None and param_extractor.round_params:
                for rid in round_survivals:
                    if rid in param_extractor.round_params:
                        train_vectors[rid] = param_extractor.get_regime_vector(rid)
                    else:
                        # Use survival from cache, default wealth
                        train_vectors[rid] = (
                            round_survivals[rid],
                            param_extractor.default_wealth_port(),
                        )
            else:
                # No ParameterExtractor data: use survival rate only
                for rid, surv in round_survivals.items():
                    train_vectors[rid] = (surv, wealth_port)

            # Compute per-round weights via 2D kernel
            round_weights = self._compute_2d_regime_weights(
                est_vector, train_vectors, effective_bandwidths
            )

            # Convert per-round weights to per-seed weights
            weights = []
            for s in seeds:
                rid = s["round_id"]
                w = round_weights.get(rid, 0.01)
                weights.append(w)

            lookup = build_feature_lookup(seeds, weights=weights)
            baseline = build_terrain_baseline(seeds, weights=weights)
        else:
            lookup = {}
            baseline = {}
            round_weights = {}

        # Pre-compute lookup_counts for adaptive prior_strength
        lookup_counts = self._compute_lookup_counts(seeds)

        # Build weighted feature lookup prior per seed
        adjusted_priors = []
        for seed_idx in range(n_seeds):
            grid = initial_states[seed_idx]["grid"]
            prior = predict_feature_lookup(grid, lookup, baseline)
            adjusted_priors.append(prior)

        # ── Phase 3b: Confidence-dependent Markov blend ───────────────────
        markov_weight = self._compute_markov_weight(confidence)
        actual_markov_weight = 0.0
        try:
            preprocessed_dir = os.path.join(os.path.dirname(self.replay_dir), "preprocessed")
            has_preprocessed = os.path.isdir(preprocessed_dir)
            has_replays = os.path.exists(self.replay_dir)

            if MarkovPredictor is not None and (has_preprocessed or has_replays) and markov_weight > 0:
                predictor = MarkovPredictor()
                include = self.train_round_ids
                if include is None:
                    include = list(round_survivals.keys()) if round_survivals else None

                # Prefer preprocessed data (~100x faster)
                fitted = False
                if has_preprocessed:
                    fitted = predictor.fit_per_round_from_preprocessed(
                        preprocessed_dir=preprocessed_dir,
                        include_rounds=include,
                    )
                if not fitted and has_replays:
                    predictor.fit_per_round(
                        replay_dir=self.replay_dir,
                        include_rounds=include,
                    )

                for seed_idx in range(n_seeds):
                    grid = initial_states[seed_idx]["grid"]
                    markov_pred = predictor.predict_weighted(grid, round_weights)
                    if markov_pred is not None:
                        actual_markov_weight = markov_weight
                        adjusted_priors[seed_idx] = (
                            (1 - markov_weight) * adjusted_priors[seed_idx]
                            + markov_weight * markov_pred
                        )
        except Exception:
            pass  # Markov is optional

        # ── Phase 4: Observation queries + augmented cross-seed pooling ───
        remaining_budget = budget - queries_used
        if remaining_budget > 0 and n_seeds > 0:
            per_seed_budget = remaining_budget // n_seeds
            extra = remaining_budget % n_seeds

            for seed_idx in range(n_seeds):
                seed_budget = per_seed_budget + (1 if seed_idx < extra else 0)
                if seed_budget <= 0:
                    continue

                grid = initial_states[seed_idx]["grid"]

                for q in range(seed_budget):
                    vp = self._select_score_weighted_viewport(
                        adjusted_priors[seed_idx],
                        seed_obs_counts[seed_idx],
                        seed_observed[seed_idx],
                        grid,
                    )
                    vx, vy, vw, vh = vp

                    result = query_fn(round_id, seed_idx, vx, vy, vw, vh)
                    obs_grid = result["grid"]
                    queries_used += 1

                    self._accumulate_observations(
                        obs_grid, vx, vy, vw, vh,
                        seed_obs_counts[seed_idx],
                        seed_observed[seed_idx],
                    )

            # Augmented Dirichlet update with cross-seed pooling for each seed
            all_grids = [np.asarray(s["grid"]) for s in initial_states]
            for seed_idx in range(n_seeds):
                grid = initial_states[seed_idx]["grid"]
                adjusted_priors[seed_idx] = self._augmented_dirichlet_update(
                    adjusted_priors[seed_idx],
                    seed_obs_counts[seed_idx],
                    seed_observed[seed_idx],
                    grid,
                    confidence,
                    lookup_counts,
                    seed_obs_counts,
                    seed_observed,
                    all_grids,
                )

        # ── Phase 5: Class-aware floor + normalize ────────────────────────
        predictions = []
        for seed_idx in range(n_seeds):
            grid = np.asarray(initial_states[seed_idx]["grid"])
            pred = enforce_class_aware_floor(adjusted_priors[seed_idx], grid)
            predictions.append(pred)

        return PredictionResult(
            predictions=predictions,
            regime_detected=f"2d_{est_surv:.3f}_{wealth_port:.3f}",
            survival_rate_observed=est_surv,
            queries_used=queries_used,
            metadata={
                "confidence": confidence,
                "wealth_port": wealth_port,
                "markov_weight": actual_markov_weight,
                "bandwidths": list(effective_bandwidths),
                "regime_dims": self.regime_dims,
                "cross_seed_weight": self.cross_seed_weight,
            },
        )

    # ── Helper methods ────────────────────────────────────────────────────────

    def _compute_markov_weight(self, confidence: float) -> float:
        """Confidence-dependent Markov blend weight.

        Higher confidence -> lower Markov weight (trust feature lookup more).
        Lower confidence -> higher Markov weight (hedge with Markov).
        """
        return self.markov_base + self.markov_uncertainty_bonus * (1 - confidence)

    @staticmethod
    def _compute_2d_regime_weights(
        est_vector: tuple[float, float],
        train_vectors: dict[str, tuple[float, float]],
        bandwidths: tuple[float, float],
    ) -> dict[str, float]:
        """Compute per-round Gaussian kernel weights from 2D regime vectors.

        Args:
            est_vector: (survival_rate, wealth_port) for the current round.
            train_vectors: {round_id: (survival_rate, wealth_port)} for training rounds.
            bandwidths: (bw_survival, bw_wealth). Use float('inf') for bw_wealth
                       to ignore the wealth dimension (regime_dims=1 mode).

        Returns:
            {round_id: weight} dict with weights >= 0.01.
        """
        weights = {}
        for rid, train_vec in train_vectors.items():
            d_surv = (est_vector[0] - train_vec[0]) / bandwidths[0]
            # When bw_wealth is inf, d_wealth becomes 0
            if math.isinf(bandwidths[1]):
                d_wealth = 0.0
            else:
                d_wealth = (est_vector[1] - train_vec[1]) / bandwidths[1]
            w = max(math.exp(-(d_surv ** 2 + d_wealth ** 2)), 0.01)
            weights[rid] = w
        return weights

    def _load_training_data(self, round_id: str):
        """Load training seeds and compute per-round survival rates.

        Returns (seeds_list, round_survival_dict).
        """
        if not os.path.exists(self.cache_path):
            return [], {}

        cache = load_cache(self.cache_path)
        seeds = extract_seeds(cache)

        if self.train_round_ids is not None:
            seeds = [s for s in seeds if s["round_id"] in self.train_round_ids]
        else:
            seeds = [s for s in seeds if s["round_id"] != round_id]

        if not seeds:
            return [], {}

        rounds = defaultdict(list)
        for s in seeds:
            rounds[s["round_id"]].append(s)

        round_survivals = {}
        for rid, rseeds in rounds.items():
            from components.regime_detection import classify_round_regime
            _, surv = classify_round_regime(rseeds)
            round_survivals[rid] = surv

        return seeds, round_survivals

    def _compute_lookup_counts(self, seeds) -> dict:
        """Pre-compute per-context sample count from training seeds."""
        counts: dict = defaultdict(int)
        for seed in seeds:
            grid = seed["initial_grid"]
            for y in range(H):
                for x in range(W):
                    key = extract_cell_features(x, y, grid)
                    counts[key] += 1
        return dict(counts)

    def _select_score_weighted_viewport(
        self,
        prior: np.ndarray,
        obs_counts: np.ndarray,
        observed: np.ndarray,
        initial_grid,
        vp_size: int = 15,
    ) -> tuple[int, int, int, int]:
        """Select viewport using score-weighted placement.

        Importance = P(settlement) * (1 - P(settlement)) for each cell,
        combined with entropy. Down-weights already-observed cells.
        """
        grid = np.asarray(initial_grid)

        p_settlement = prior[:, :, 1] + prior[:, :, 2]
        importance = p_settlement * (1.0 - p_settlement)

        ent_map = entropy(prior)
        score_map = importance + 0.3 * ent_map

        weight_map = np.where(observed, 0.1, 1.0)
        static_mask = np.isin(grid, list(_STATIC_TERRAINS))
        weight_map[static_mask] = 0.0

        score_map = score_map * weight_map

        best_score = -1.0
        best_vx, best_vy = 0, 0

        for vy in range(0, H - vp_size + 1, 3):
            for vx in range(0, W - vp_size + 1, 3):
                window_score = score_map[vy:vy + vp_size, vx:vx + vp_size].sum()
                if window_score > best_score:
                    best_score = window_score
                    best_vx, best_vy = vx, vy

        vw = min(vp_size, W - best_vx)
        vh = min(vp_size, H - best_vy)
        return best_vx, best_vy, vw, vh

    def _accumulate_observations(
        self,
        obs_grid: list,
        vx: int, vy: int, vw: int, vh: int,
        obs_counts: np.ndarray,
        observed: np.ndarray,
    ) -> None:
        """Accumulate per-cell class counts from a viewport observation."""
        for dy in range(len(obs_grid)):
            for dx in range(len(obs_grid[0])):
                gy = vy + dy
                gx = vx + dx
                if 0 <= gy < H and 0 <= gx < W:
                    terrain_code = obs_grid[dy][dx]
                    cls = TERRAIN_TO_CLASS.get(terrain_code, 0)
                    obs_counts[gy, gx, cls] += 1.0
                    observed[gy, gx] = True

    def _augmented_dirichlet_update(
        self,
        prior: np.ndarray,
        obs_counts: np.ndarray,
        observed: np.ndarray,
        initial_grid,
        confidence: float,
        lookup_counts: dict,
        all_seed_obs_counts: list[np.ndarray],
        all_seed_observed: list[np.ndarray],
        all_grids: list[np.ndarray] | None = None,
    ) -> np.ndarray:
        """Dirichlet posterior update with cross-seed pooling augmentation.

        Same as V9's _adaptive_dirichlet_update but with cross-seed augmentation:
        1. For each directly observed cell in THIS seed:
           - Get its feature key
           - Sum obs_counts from ALL seeds for cells with the same feature key
           - Augmented obs = direct_obs + cross_seed_weight * cross_seed_obs
           - Apply adaptive Dirichlet update with augmented counts

        CRITICAL: Only augment directly observed cells. Never apply pooled
        data to unobserved cells. Each seed's feature keys must be computed
        using that seed's own grid (not the current seed's grid).
        """
        grid = np.asarray(initial_grid)
        result = prior.copy()

        obs_mask = observed & ~np.isin(grid, list(_STATIC_TERRAINS))

        if not obs_mask.any():
            return result

        # Build cross-seed pool: for each feature key, sum obs from ALL seeds
        # IMPORTANT: use each seed's own grid for feature key computation
        cross_pool: dict[tuple, np.ndarray] = defaultdict(
            lambda: np.zeros(NUM_CLASSES, dtype=np.float64)
        )
        if self.cross_seed_weight > 0:
            for si in range(len(all_seed_obs_counts)):
                si_observed = all_seed_observed[si]
                si_counts = all_seed_obs_counts[si]
                si_grid = all_grids[si] if all_grids is not None else grid
                si_ys, si_xs = np.where(
                    si_observed & ~np.isin(si_grid, list(_STATIC_TERRAINS))
                )
                for j in range(len(si_ys)):
                    sy, sx = si_ys[j], si_xs[j]
                    key = extract_cell_features(sx, sy, si_grid)
                    cross_pool[key] += si_counts[sy, sx]

        conf_factor = min(confidence, 1.0)
        ys, xs = np.where(obs_mask)

        for i in range(len(ys)):
            y, x = ys[i], xs[i]
            key = extract_cell_features(x, y, grid)
            n_context_samples = lookup_counts.get(key, 0)
            ps = 5.0 + 7.0 * conf_factor * min(n_context_samples / 20.0, 1.0)

            # Start with direct observations for this cell
            direct_obs = obs_counts[y, x].copy()

            if self.cross_seed_weight > 0 and key in cross_pool:
                # Cross-seed obs = total pool for this key minus this cell's direct obs
                cross_seed_obs = cross_pool[key] - direct_obs
                cross_seed_obs = np.maximum(cross_seed_obs, 0.0)
                augmented_obs = direct_obs + self.cross_seed_weight * cross_seed_obs
            else:
                augmented_obs = direct_obs

            alpha = ps * prior[y, x] + augmented_obs
            alpha_sum = alpha.sum()
            if alpha_sum > 1e-10:
                result[y, x] = alpha / alpha_sum

        return result

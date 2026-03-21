"""V5 Strategy: Dual Bayesian endpoint model with Beta-Binomial regime blending.

Wraps the logic of pipeline.py, replacing:
- All API calls with query_fn parameter
- All constants with core.types imports
- All component internals with components.* imports

Architecture:
1. Build survival + collapse endpoint priors from training data
2. Create dual BayesianGridPredictor per seed
3. Create shared BetaRegimeEstimator
4. Query loop: viewport planning → query_fn → dual Bayesian update + Beta update
5. Cross-seed pooling
6. Blend predictions (regime-weighted) + rate rescale + spatial smooth
"""
from __future__ import annotations

import os
import numpy as np
from collections import defaultdict

from strategies.base import Strategy
from core.types import (
    MapAnalysis, PredictionResult,
    H, W, NUM_CLASSES, TERRAIN_TO_CLASS,
    OCEAN, MOUNTAIN, SETTLEMENT, PORT, PLAINS, EMPTY, FOREST,
)
from components.bayesian_predictor import BayesianGridPredictor
from components.markov_predictor import MarkovPredictor
from components.regime_detection import BetaRegimeEstimator, classify_round_regime
from components.viewport_planning import (
    compute_importance_map,
    greedy_viewport_placement,
    allocate_budget,
)
from components.feature_lookup import (
    load_cache, extract_seeds,
    build_feature_lookup, build_terrain_baseline, predict_feature_lookup,
    build_feature_lookup_v2, predict_feature_lookup_v2,
    normalize_pred,
)
from components.post_processing import spatial_smooth

# Static terrains that never change
_STATIC_TERRAINS = frozenset({OCEAN, MOUNTAIN})


class V5Strategy(Strategy):
    """Dual Bayesian endpoint model with Beta-Binomial continuous regime blending.

    Uses all available budget (up to 50 queries) distributed across seeds.
    Maintains survival and collapse Bayesian predictors per seed and blends
    them according to the continuously-updated BetaRegimeEstimator.
    """

    name = "v5_bayesian"
    description = (
        "Beta-Binomial dual-prior Bayesian pipeline. "
        "Heavy (30-50 queries). Best general-purpose strategy."
    )

    # ── Hyper-parameters (matching pipeline.py) ───────────────────────────────
    pool_weight: float = 0.13
    prior_strength: float = 19.2
    coverage_fraction: float = 0.3
    min_floor: float = 0.035
    max_floor: float = 0.05
    markov_weight: float = 0.4
    markov_weight_collapse: float = 0.0
    spatial_smooth_sigma: float = 0.3
    blend_gamma: float = 1.3
    spatial_propagation_discount: float = 0.5
    rate_rescale: bool = True
    rate_rescale_damping: float = 0.7

    def recommended_for(self, map_analysis: MapAnalysis) -> float:
        """V5 is suited for any map; slightly better for complex clustered maps."""
        if map_analysis.n_settlements >= 5:
            return 0.85
        if map_analysis.n_settlements >= 2:
            return 0.75
        return 0.6

    def query_budget(self) -> tuple[int, int]:
        return (30, 50)

    def predict(
        self,
        round_id: str,
        initial_states: list,
        query_fn,
        budget: int,
    ) -> PredictionResult:
        """Run the full V5 pipeline.

        Args:
            round_id: Identifier for this round.
            initial_states: List of dicts with "grid" key per seed.
            query_fn: callable(round_id, seed_index, vx, vy, vw, vh) -> {"grid": ...}
            budget: Total query budget across all seeds.

        Returns:
            PredictionResult with per-seed (H, W, NUM_CLASSES) predictions.
        """
        n_seeds = len(initial_states)

        # ── Step 1: Build endpoint priors from training data ──────────────────
        (
            survival_lookup, survival_lookup_v2, survival_baseline,
            collapse_lookup, collapse_lookup_v2, collapse_baseline,
            mu_surv, mu_coll, markov_pred,
        ) = self._build_training_models()

        # ── Step 2: Create shared Beta regime estimator ───────────────────────
        regime_estimator = BetaRegimeEstimator(
            mu_surv=mu_surv,
            mu_coll=mu_coll,
            gamma=self.blend_gamma,
        )

        # ── Step 3: Build dual predictors per seed ────────────────────────────
        survival_predictors = []
        collapse_predictors = []

        for seed_idx in range(n_seeds):
            grid = initial_states[seed_idx]["grid"]

            surv_prior = self._build_endpoint_prior(
                grid, survival_lookup, survival_baseline,
                markov_pred, "survival", self.markov_weight,
                lookup_v2=survival_lookup_v2,
            )
            survival_predictors.append(BayesianGridPredictor(
                grid, prior_predictions=surv_prior,
                prior_strength=self.prior_strength,
            ))

            coll_prior = self._build_endpoint_prior(
                grid, collapse_lookup, collapse_baseline,
                markov_pred, "collapse", self.markov_weight_collapse,
                lookup_v2=collapse_lookup_v2,
            )
            collapse_predictors.append(BayesianGridPredictor(
                grid, prior_predictions=coll_prior,
                prior_strength=self.prior_strength,
            ))

        # ── Step 4: Allocate budget across seeds ──────────────────────────────
        grids = [initial_states[i]["grid"] for i in range(n_seeds)]
        seed_budgets = allocate_budget(grids, total_budget=budget)

        # ── Step 5: Shared count arrays for cross-seed pooling ────────────────
        shared_counts = np.zeros((H, W, NUM_CLASSES), dtype=np.float64)
        per_seed_counts = [
            np.zeros((H, W, NUM_CLASSES), dtype=np.float64)
            for _ in range(n_seeds)
        ]

        # ── Step 6: Query loop ────────────────────────────────────────────────
        all_observations: dict[int, list] = {i: [] for i in range(n_seeds)}
        queries_used = 0

        for seed_idx in range(n_seeds):
            seed_budget = seed_budgets[seed_idx]
            if seed_budget <= 0:
                continue

            grid = initial_states[seed_idx]["grid"]

            n_coverage = max(1, int(seed_budget * self.coverage_fraction))
            n_adaptive = seed_budget - n_coverage

            # Phase 1: greedy coverage viewports
            imp_map = compute_importance_map(grid)
            coverage_vps = greedy_viewport_placement(imp_map, num_viewports=n_coverage)

            for vp in coverage_vps:
                vx, vy, vw, vh = vp["x"], vp["y"], vp["w"], vp["h"]
                vw = min(vw, W - vx)
                vh = min(vh, H - vy)

                result = query_fn(round_id, seed_idx, vx, vy, vw, vh)
                obs_grid = result["grid"]
                all_observations[seed_idx].append(
                    {"vx": vx, "vy": vy, "vw": vw, "vh": vh, "grid": obs_grid}
                )
                queries_used += 1

                self._observe_with_propagation(
                    survival_predictors[seed_idx], vx, vy, vw, vh, obs_grid, grid,
                )
                self._observe_with_propagation(
                    collapse_predictors[seed_idx], vx, vy, vw, vh, obs_grid, grid,
                )
                regime_estimator.update_from_viewport(obs_grid, grid, vx, vy, vw, vh)
                self._accumulate_counts(
                    obs_grid, vx, vy, vw, vh,
                    shared_counts, per_seed_counts[seed_idx],
                )

            # Phase 2: entropy × importance adaptive viewports
            if n_adaptive > 0:
                adaptive_vps = self._entropy_importance_viewport(
                    survival_predictors[seed_idx], grid, num_viewports=n_adaptive,
                )

                for vp in adaptive_vps:
                    vx, vy, vw, vh = vp["x"], vp["y"], vp["w"], vp["h"]
                    vw = min(vw, W - vx)
                    vh = min(vh, H - vy)

                    result = query_fn(round_id, seed_idx, vx, vy, vw, vh)
                    obs_grid = result["grid"]
                    all_observations[seed_idx].append(
                        {"vx": vx, "vy": vy, "vw": vw, "vh": vh, "grid": obs_grid}
                    )
                    queries_used += 1

                    self._observe_with_propagation(
                        survival_predictors[seed_idx], vx, vy, vw, vh, obs_grid, grid,
                    )
                    self._observe_with_propagation(
                        collapse_predictors[seed_idx], vx, vy, vw, vh, obs_grid, grid,
                    )
                    regime_estimator.update_from_viewport(obs_grid, grid, vx, vy, vw, vh)
                    self._accumulate_counts(
                        obs_grid, vx, vy, vw, vh,
                        shared_counts, per_seed_counts[seed_idx],
                    )

        # ── Step 7: Cross-seed pooling ────────────────────────────────────────
        for seed_idx in range(n_seeds):
            self._apply_cross_seed_pooling(
                survival_predictors[seed_idx],
                shared_counts, per_seed_counts[seed_idx],
            )
            self._apply_cross_seed_pooling(
                collapse_predictors[seed_idx],
                shared_counts, per_seed_counts[seed_idx],
            )

        # ── Step 8: Estimate observed rates (for rate rescaling) ──────────────
        observed_rates = self._estimate_observed_rates(all_observations, initial_states, n_seeds)

        # ── Step 9: Blend, rescale, smooth, finalize ──────────────────────────
        blend_w = regime_estimator.blend_weight()
        predictions = []

        for seed_idx in range(n_seeds):
            surv_pred = survival_predictors[seed_idx].predict_all_adaptive_floor(
                self.min_floor, self.max_floor,
            )
            coll_pred = collapse_predictors[seed_idx].predict_all_adaptive_floor(
                self.min_floor, self.max_floor,
            )

            prediction = blend_w * surv_pred + (1 - blend_w) * coll_pred

            if self.rate_rescale:
                prediction = self._rescale_to_observed_rates(
                    prediction, initial_states[seed_idx]["grid"],
                    observed_rates, damping=self.rate_rescale_damping,
                )

            grid = np.asarray(initial_states[seed_idx]["grid"])
            prediction = self._spatial_smooth_static_aware(prediction, grid)

            prediction = np.maximum(prediction, self.min_floor)
            prediction /= prediction.sum(axis=-1, keepdims=True)

            predictions.append(prediction)

        regime_label = (
            "survival" if blend_w >= 0.5 else "collapse"
        )

        return PredictionResult(
            predictions=predictions,
            regime_detected=regime_label,
            survival_rate_observed=observed_rates.get("survival_rate"),
            queries_used=queries_used,
            metadata={
                "blend_weight": float(blend_w),
                "regime_theta": float(regime_estimator.mean()),
                "seed_budgets": seed_budgets,
            },
        )

    # ── Private helpers ───────────────────────────────────────────────────────

    def _build_training_models(self):
        """Load ground truth cache and build survival + collapse feature lookups.

        Returns tuple:
            (survival_lookup, survival_lookup_v2, survival_baseline,
             collapse_lookup, collapse_lookup_v2, collapse_baseline,
             mu_surv, mu_coll, markov_pred)
        """
        survival_lookup = collapse_lookup = None
        survival_lookup_v2 = collapse_lookup_v2 = None
        survival_baseline = collapse_baseline = None
        mu_surv = 0.40
        mu_coll = 0.04
        markov_pred = None

        if os.path.exists(self.cache_path):
            try:
                cache = load_cache(self.cache_path)
                all_seeds = extract_seeds(cache)

                if self.train_round_ids is not None:
                    all_seeds = [
                        s for s in all_seeds
                        if s["round_id"] in self.train_round_ids
                    ]

                if all_seeds:
                    rounds_by_id = defaultdict(list)
                    for s in all_seeds:
                        rounds_by_id[s["round_id"]].append(s)

                    survival_seeds, collapse_seeds = [], []
                    surv_rates, coll_rates = [], []

                    for rid, round_seeds in rounds_by_id.items():
                        regime, surv_rate = classify_round_regime(round_seeds)
                        if regime == "collapse":
                            collapse_seeds.extend(round_seeds)
                            coll_rates.append(surv_rate)
                        else:
                            survival_seeds.extend(round_seeds)
                            surv_rates.append(surv_rate)

                    if survival_seeds:
                        survival_lookup = build_feature_lookup(survival_seeds)
                        survival_lookup_v2 = build_feature_lookup_v2(survival_seeds)
                        survival_baseline = build_terrain_baseline(survival_seeds)

                    if collapse_seeds:
                        collapse_lookup = build_feature_lookup(collapse_seeds)
                        collapse_lookup_v2 = build_feature_lookup_v2(collapse_seeds)
                        collapse_baseline = build_terrain_baseline(collapse_seeds)

                    if surv_rates:
                        mu_surv = float(np.mean(surv_rates))
                    if coll_rates:
                        mu_coll = float(np.mean(coll_rates))

            except Exception:
                pass  # silently fall back to domain-knowledge priors

        # Try to fit Markov predictor from replay data
        if os.path.exists(self.replay_dir):
            try:
                markov_pred = MarkovPredictor()
                markov_pred.fit(self.replay_dir)
                if not markov_pred.fitted:
                    markov_pred = None
            except Exception:
                markov_pred = None

        return (
            survival_lookup, survival_lookup_v2, survival_baseline,
            collapse_lookup, collapse_lookup_v2, collapse_baseline,
            mu_surv, mu_coll, markov_pred,
        )

    def _build_endpoint_prior(
        self, grid, lookup, baseline, markov_pred, regime, markov_weight,
        lookup_v2=None,
    ) -> np.ndarray:
        """Build a single endpoint prior array (H, W, NUM_CLASSES).

        Blends feature lookup (v2 preferred over v1) with Markov predictor.
        Falls back to uniform if no training data is available.
        """
        if lookup_v2 is not None and baseline is not None:
            lookup_pred = predict_feature_lookup_v2(grid, lookup_v2, baseline)
        elif lookup is not None and baseline is not None:
            lookup_pred = predict_feature_lookup(grid, lookup, baseline)
        else:
            lookup_pred = np.full((H, W, NUM_CLASSES), 1.0 / NUM_CLASSES)

        if markov_pred is not None and markov_pred.fitted and markov_weight > 0:
            markov_out = markov_pred.predict(grid, n_steps=50, regime=regime, blend_direct=0.3)
            blended = (1 - markov_weight) * lookup_pred + markov_weight * markov_out
        else:
            blended = lookup_pred

        return normalize_pred(blended)

    def _observe_with_propagation(
        self, predictor, vx, vy, vw, vh, obs_grid, initial_grid,
        max_dist: int = 2,
    ) -> None:
        """Observe viewport and propagate soft updates to same-terrain neighbors.

        Direct observation (weight 1.0) is followed by discounted updates
        at Chebyshev distances 1 and 2 for same-terrain-type neighbors.
        """
        discount = self.spatial_propagation_discount
        grid = np.asarray(initial_grid)

        # Direct observation
        predictor.observe(vx, vy, vw, vh, obs_grid)

        # Propagate to neighbors outside the viewport
        for oy in range(vh):
            for ox in range(vw):
                gy = vy + oy
                gx = vx + ox
                if not (0 <= gy < H and 0 <= gx < W):
                    continue
                if grid[gy, gx] in _STATIC_TERRAINS:
                    continue

                raw_terrain = obs_grid[oy][ox]
                cls = TERRAIN_TO_CLASS.get(raw_terrain, 0)
                src_terrain = grid[gy, gx]

                for dist in range(1, max_dist + 1):
                    weight = discount ** dist
                    for dy in range(-dist, dist + 1):
                        for dx in range(-dist, dist + 1):
                            if max(abs(dy), abs(dx)) != dist:
                                continue
                            ny, nx = gy + dy, gx + dx
                            if not (0 <= ny < H and 0 <= nx < W):
                                continue
                            if grid[ny, nx] != src_terrain:
                                continue
                            # Skip cells already inside the viewport
                            if vx <= nx < vx + vw and vy <= ny < vy + vh:
                                continue
                            counts = np.zeros(NUM_CLASSES)
                            counts[cls] = weight
                            predictor.cells[ny][nx].update_batch(counts)

    def _entropy_importance_viewport(
        self, predictor, initial_grid, num_viewports: int, vp_size: int = 15,
    ) -> list:
        """Select viewports by entropy × importance score.

        Reduces already-selected area by 0.2x to allow overlap for depth queries.
        """
        from scipy.signal import convolve2d

        grid = np.asarray(initial_grid)
        ent_map = predictor.get_uncertainty_map()
        imp_map = compute_importance_map(grid)
        combined = ent_map * imp_map

        kernel = np.ones((vp_size, vp_size), dtype=np.float64)
        viewports = []

        for _ in range(num_viewports):
            scores = convolve2d(combined, kernel, mode="valid")
            idx = np.argmax(scores)
            vy, vx = np.unravel_index(idx, scores.shape)
            viewports.append({"x": int(vx), "y": int(vy), "w": vp_size, "h": vp_size})
            combined[vy:vy + vp_size, vx:vx + vp_size] *= 0.2

        return viewports

    def _accumulate_counts(
        self, obs_grid, vx, vy, vw, vh,
        shared_counts: np.ndarray,
        seed_counts: np.ndarray,
    ) -> None:
        """Increment shared + per-seed class counts for cross-seed pooling."""
        for oy in range(len(obs_grid)):
            for ox in range(len(obs_grid[0])):
                gy = vy + oy
                gx = vx + ox
                if 0 <= gy < H and 0 <= gx < W:
                    cls = TERRAIN_TO_CLASS.get(obs_grid[oy][ox], 0)
                    shared_counts[gy, gx, cls] += 1.0
                    seed_counts[gy, gx, cls] += 1.0

    def _apply_cross_seed_pooling(
        self, predictor, shared_counts: np.ndarray, own_counts: np.ndarray,
    ) -> None:
        """Transfer other seeds' observations (discounted) into predictor."""
        if self.pool_weight <= 0:
            return
        other_counts = shared_counts - own_counts
        for y in range(predictor.h):
            for x in range(predictor.w):
                cell_other = other_counts[y, x]
                if cell_other.sum() > 0:
                    predictor.cells[y][x].update_batch(cell_other * self.pool_weight)

    def _estimate_observed_rates(
        self, all_observations: dict, initial_states: list, n_seeds: int,
    ) -> dict:
        """Pool survival and expansion rates from all viewport observations."""
        n_surv = n_settl = n_exp = n_plains = 0

        for seed_idx in range(n_seeds):
            grid = np.asarray(initial_states[seed_idx]["grid"])
            for obs in all_observations[seed_idx]:
                vx, vy = obs["vx"], obs["vy"]
                for dy, row in enumerate(obs["grid"]):
                    for dx, cell in enumerate(row):
                        y, x = vy + dy, vx + dx
                        if y >= H or x >= W:
                            continue
                        init = grid[y, x]
                        cls = TERRAIN_TO_CLASS.get(cell, 0)
                        if init in (SETTLEMENT, PORT):
                            n_settl += 1
                            if cls in (1, 2):
                                n_surv += 1
                        if init in (PLAINS, EMPTY):
                            n_plains += 1
                            if cls in (1, 2):
                                n_exp += 1

        return {
            "survival_rate": n_surv / max(n_settl, 1),
            "expansion_rate": n_exp / max(n_plains, 1),
            "n_settlements": n_settl,
            "n_plains": n_plains,
        }

    def _rescale_to_observed_rates(
        self,
        prediction: np.ndarray,
        initial_grid,
        observed_rates: dict,
        damping: float,
    ) -> np.ndarray:
        """Rescale settlement probabilities to match observed survival/expansion rates."""
        grid = np.asarray(initial_grid)
        pred = prediction.copy()

        obs_surv = observed_rates["survival_rate"]
        obs_exp = observed_rates["expansion_rate"]

        # Compute model's current average rates
        surv_probs, exp_probs = [], []
        for y in range(H):
            for x in range(W):
                t = grid[y, x]
                p_settl = pred[y, x, 1] + pred[y, x, 2]
                if t in (SETTLEMENT, PORT):
                    surv_probs.append(p_settl)
                elif t in (PLAINS, EMPTY):
                    exp_probs.append(p_settl)

        model_surv = np.mean(surv_probs) if surv_probs else 0.3
        model_exp = np.mean(exp_probs) if exp_probs else 0.1

        # Damped scale factors
        surv_scale = (obs_surv / model_surv) if model_surv > 0.001 else 1.0
        surv_scale = 1.0 + damping * (surv_scale - 1.0)
        surv_scale = float(np.clip(surv_scale, 0.1, 5.0))

        exp_scale = (obs_exp / model_exp) if model_exp > 0.001 else 1.0
        exp_scale = 1.0 + damping * (exp_scale - 1.0)
        exp_scale = float(np.clip(exp_scale, 0.1, 5.0))

        for y in range(H):
            for x in range(W):
                t = grid[y, x]
                if t in _STATIC_TERRAINS:
                    continue

                p = pred[y, x].copy()
                if t in (SETTLEMENT, PORT):
                    scale = surv_scale
                elif t in (PLAINS, EMPTY):
                    scale = exp_scale
                elif t == FOREST:
                    scale = exp_scale
                else:
                    continue

                p[1] *= scale
                p[2] *= scale
                p = np.maximum(p, self.min_floor)
                p /= p.sum()
                pred[y, x] = p

        return pred

    def _spatial_smooth_static_aware(
        self, prediction: np.ndarray, grid: np.ndarray,
    ) -> np.ndarray:
        """Apply Gaussian smoothing only to dynamic cells; preserve static cells."""
        from scipy.ndimage import gaussian_filter

        result = prediction.copy()

        static_mask = np.isin(grid, list(_STATIC_TERRAINS))

        for cls in range(NUM_CLASSES):
            channel = result[:, :, cls].copy()
            smoothed = gaussian_filter(channel, sigma=self.spatial_smooth_sigma)
            channel[~static_mask] = smoothed[~static_mask]
            result[:, :, cls] = channel

        # Re-enforce exact values for static cells
        for y in range(H):
            for x in range(W):
                if grid[y, x] == OCEAN:
                    result[y, x] = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                elif grid[y, x] == MOUNTAIN:
                    result[y, x] = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]

        return normalize_pred(result)

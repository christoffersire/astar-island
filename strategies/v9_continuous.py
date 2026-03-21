"""V9 Strategy: Continuous regime estimation + weighted feature lookup + adaptive Bayesian updates.

Replaces binary regime classification with continuous survival rate estimation
and Gaussian-kernel-weighted feature lookup. Key improvements over V3+:
  - Continuous regime: survival rate estimate instead of binary survival/collapse
  - Weighted feature lookup: training seeds weighted by Gaussian kernel similarity
  - Adaptive detection budget: more queries when confidence is low
  - Per-context adaptive prior_strength: stronger prior where more training data exists
  - Score-weighted viewport placement: targets high-uncertainty settlement cells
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
from components.post_processing import enforce_floor, normalize

try:
    from components.markov_predictor import MarkovPredictor
except ImportError:
    MarkovPredictor = None  # type: ignore[misc,assignment]

# Static terrains that never change
_STATIC_TERRAINS = frozenset({OCEAN, MOUNTAIN})


class V9Strategy(Strategy):
    """Continuous regime estimation + weighted feature lookup + adaptive Bayesian updates.

    Pipeline:
        Phase 1: Map prior -> ContinuousRegimeEstimator.estimate_from_map(grid)
        Phase 2: Adaptive regime detection queries on seed 0
        Phase 3: Refine regime via observation updates
        Phase 4: Gaussian-kernel-weighted feature lookup per seed
        Phase 5: Score-weighted observation queries + adaptive Bayesian updates
        Phase 6: Enforce floor, normalize, return PredictionResult
    """

    name = "v9_continuous"
    description = (
        "Continuous regime estimation + Gaussian-weighted feature lookup + "
        "adaptive Bayesian observation updates."
    )

    def __init__(self, bandwidth=0.10, markov_weight=0.25, **kwargs):
        super().__init__(**kwargs)
        self.bandwidth = bandwidth
        self.markov_weight = markov_weight

    def recommended_for(self, map_analysis: MapAnalysis) -> float:
        """High confidence for all maps - V9 is our best general approach."""
        return 0.90

    def query_budget(self) -> tuple[int, int]:
        return (10, 50)

    def predict(
        self,
        round_id: str,
        initial_states: list,
        query_fn,
        budget: int,
    ) -> PredictionResult:
        """Run the full V9 pipeline.

        Args:
            round_id: Identifier for this round.
            initial_states: List of dicts with "grid" key per seed.
            query_fn: callable(round_id, seed_index, vx, vy, vw, vh) -> {"grid": ...}
            budget: Total query budget across all seeds.
        """
        n_seeds = len(initial_states)
        seed0_grid = np.asarray(initial_states[0]["grid"])

        # ── Phase 1: Map prior estimation ─────────────────────────────────
        exclude = [round_id] if self.train_round_ids is None else None
        estimator = ContinuousRegimeEstimator(
            cache_path=self.cache_path,
            replay_dir=self.replay_dir,
            exclude_rounds=exclude,
        )
        map_estimate = estimator.estimate_from_map(seed0_grid)

        # ── Phase 2: Adaptive detection budget + queries on seed 0 ────────
        n_detection = int(2 + 8 * (1 - map_estimate.confidence))
        n_detection = min(n_detection, budget // 2)

        viewports = select_regime_detection_viewports(
            seed0_grid, n_viewports=n_detection
        )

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

        # ── Phase 3: Refine regime from observations ──────────────────────
        refined_estimate = estimator.refine_from_observations(
            map_estimate, detection_obs, initial_states[0]["grid"]
        )
        est_surv = refined_estimate.survival_rate
        confidence = refined_estimate.confidence

        # ── Phase 4: Gaussian-kernel-weighted feature lookup ──────────────
        seeds, round_survivals = self._load_training_data(round_id)

        if seeds:
            # Compute per-seed Gaussian weights based on survival rate similarity
            weights = []
            for s in seeds:
                rid = s["round_id"]
                round_surv = round_survivals.get(rid, 0.5)
                w = np.exp(-((est_surv - round_surv) / 0.10) ** 2)
                weights.append(w)

            lookup = build_feature_lookup(seeds, weights=weights)
            baseline = build_terrain_baseline(seeds, weights=weights)
        else:
            lookup = {}
            baseline = {}

        # Pre-compute lookup_counts: per-context sample count for adaptive prior_strength
        lookup_counts = self._compute_lookup_counts(seeds)

        # Build weighted feature lookup prior + adaptive Bayesian update per seed
        adjusted_priors = []
        for seed_idx in range(n_seeds):
            grid = initial_states[seed_idx]["grid"]
            prior = predict_feature_lookup(grid, lookup, baseline)
            adjusted_priors.append(prior)

        # ── Phase 4b: Markov blend (if replay data available) ─────────────
        actual_markov_weight = 0.0
        try:
            if MarkovPredictor is not None and os.path.exists(self.replay_dir) and self.markov_weight > 0:
                predictor = MarkovPredictor()
                # Use train_round_ids if set, otherwise use all available
                # (current round already excluded from round_survivals keys)
                include = self.train_round_ids
                if include is None:
                    include = list(round_survivals.keys()) if round_survivals else None

                # Determine Markov regime from continuous estimate
                markov_regime = "collapse" if est_surv < 0.15 else "survival"

                predictor.fit(replay_dir=self.replay_dir, include_rounds=include)

                for seed_idx in range(n_seeds):
                    grid = initial_states[seed_idx]["grid"]
                    markov_pred = predictor.predict(grid, regime=markov_regime)
                    if markov_pred is not None:
                        actual_markov_weight = self.markov_weight
                        adjusted_priors[seed_idx] = (
                            (1 - self.markov_weight) * adjusted_priors[seed_idx]
                            + self.markov_weight * markov_pred
                        )
        except (ImportError, Exception):
            pass  # Markov is optional — don't break if replays unavailable

        # ── Phase 5: Observation queries with score-weighted viewport placement ──
        remaining_budget = budget - queries_used
        if remaining_budget > 0 and n_seeds > 0:
            per_seed_budget = remaining_budget // n_seeds
            extra = remaining_budget % n_seeds

            seed_obs_counts = [
                np.zeros((H, W, NUM_CLASSES), dtype=np.float64)
                for _ in range(n_seeds)
            ]
            seed_observed = [
                np.zeros((H, W), dtype=bool)
                for _ in range(n_seeds)
            ]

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

                # Adaptive Dirichlet update with per-context prior_strength
                adjusted_priors[seed_idx] = self._adaptive_dirichlet_update(
                    adjusted_priors[seed_idx],
                    seed_obs_counts[seed_idx],
                    seed_observed[seed_idx],
                    grid,
                    confidence,
                    lookup_counts,
                )

        # ── Phase 6: Enforce floor, normalize, return ─────────────────────
        predictions = []
        for seed_idx in range(n_seeds):
            pred = enforce_floor(adjusted_priors[seed_idx], min_floor=0.005, max_floor=0.01)
            pred = normalize(pred)
            predictions.append(pred)

        return PredictionResult(
            predictions=predictions,
            regime_detected=refined_estimate.method,
            survival_rate_observed=est_surv,
            queries_used=queries_used,
            metadata={
                "confidence": confidence,
                "map_prior_survival": map_estimate.survival_rate,
                "refined_survival": est_surv,
                "n_detection_queries": n_detection,
                "feature_contributions": map_estimate.feature_contributions,
                "markov_weight": actual_markov_weight,
            },
        )

    # ── Private helpers ──────────────────────────────────────────────────────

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
            # Exclude current round to prevent data leakage
            seeds = [s for s in seeds if s["round_id"] != round_id]

        if not seeds:
            return [], {}

        # Group seeds by round and compute survival rates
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
        """Pre-compute per-context sample count from training seeds.

        Returns dict mapping feature_key -> number of training samples.
        """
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

        Returns (vx, vy, vw, vh).
        """
        grid = np.asarray(initial_grid)

        # Settlement probability is class 1 (SETTLEMENT) + class 2 (PORT)
        p_settlement = prior[:, :, 1] + prior[:, :, 2]

        # importance = P(settlement) * (1 - P(settlement)) -- highest at p=0.5
        importance = p_settlement * (1.0 - p_settlement)

        # Combine with entropy for non-settlement cells
        ent_map = entropy(prior)
        score_map = importance + 0.3 * ent_map

        # Down-weight already-observed cells
        weight_map = np.where(observed, 0.1, 1.0)

        # Zero out static terrains
        static_mask = np.isin(grid, list(_STATIC_TERRAINS))
        weight_map[static_mask] = 0.0

        score_map = score_map * weight_map

        # Find best viewport position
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

    def _adaptive_dirichlet_update(
        self,
        prior: np.ndarray,
        obs_counts: np.ndarray,
        observed: np.ndarray,
        initial_grid,
        confidence: float,
        lookup_counts: dict,
    ) -> np.ndarray:
        """Apply Dirichlet posterior update with per-context adaptive prior_strength.

        prior_strength per cell:
            ps = 5.0 + 7.0 * min(confidence, 1.0) * min(n_context_samples / 20, 1.0)

        For each observed cell:
            alpha = ps * prior + obs_counts
            posterior = alpha / alpha.sum()
        """
        grid = np.asarray(initial_grid)
        result = prior.copy()

        obs_mask = observed & ~np.isin(grid, list(_STATIC_TERRAINS))

        if not obs_mask.any():
            return result

        # Compute per-cell prior_strength based on context sample count
        conf_factor = min(confidence, 1.0)
        ys, xs = np.where(obs_mask)

        for i in range(len(ys)):
            y, x = ys[i], xs[i]
            key = extract_cell_features(x, y, grid)
            n_context_samples = lookup_counts.get(key, 0)
            ps = 5.0 + 7.0 * conf_factor * min(n_context_samples / 20.0, 1.0)

            alpha = ps * prior[y, x] + obs_counts[y, x]
            alpha_sum = alpha.sum()
            if alpha_sum > 1e-10:
                result[y, x] = alpha / alpha_sum

        return result

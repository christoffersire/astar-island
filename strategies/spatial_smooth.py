"""SpatialSmoothStrategy: Regime-adaptive Gaussian smoothing over feature lookup."""
from __future__ import annotations

import numpy as np
from collections import defaultdict

from strategies.base import Strategy
from core.types import MapAnalysis, PredictionResult, H, W, OCEAN, MOUNTAIN
from components.feature_lookup import (
    load_cache, extract_seeds,
    build_feature_lookup, build_terrain_baseline, predict_feature_lookup,
)
from components.regime_detection import (
    classify_round_regime, detect_regime_from_observations,
    select_regime_detection_viewports,
)
from components.post_processing import spatial_smooth, normalize


class SpatialSmoothStrategy(Strategy):
    name = "spatial_smooth"
    description = "Regime detection + feature lookup + Gaussian spatial smoothing."

    def __init__(
        self,
        detection_queries: int = 10,
        sigma_survival: float = 0.5,
        sigma_collapse: float = 0.2,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.detection_queries = detection_queries
        self.sigma_survival = sigma_survival
        self.sigma_collapse = sigma_collapse

    def recommended_for(self, map_analysis: MapAnalysis) -> float:
        if map_analysis.all_isolated:
            return 0.35
        return 0.55

    def query_budget(self) -> tuple[int, int]:
        return (5, self.detection_queries)

    def predict(self, round_id, initial_states, query_fn, budget):
        # 1. Build regime-specific models
        models, fallback = self._build_regime_models()

        # 2. Regime detection via viewport queries
        seed0_grid = initial_states[0]["grid"]
        viewports = select_regime_detection_viewports(
            np.asarray(seed0_grid), n_viewports=self.detection_queries
        )

        detection_obs = []
        queries_used = 0
        for vx, vy, vw, vh in viewports[:budget]:
            vw = min(vw, W - vx)
            vh = min(vh, H - vy)
            result = query_fn(round_id, 0, vx, vy, vw, vh)
            detection_obs.append({
                "vx": vx, "vy": vy, "vw": vw, "vh": vh,
                "grid": result["grid"],
            })
            queries_used += 1

        regime, confidence, stats = detect_regime_from_observations(
            detection_obs, seed0_grid
        )

        # 3. Select model and sigma based on regime
        if regime == "collapse" and "collapse" in models and confidence >= 0.5:
            model = models["collapse"]
            sigma = self.sigma_collapse
        elif regime == "survival" and "survival" in models and confidence >= 0.5:
            model = models["survival"]
            sigma = self.sigma_survival
        elif "survival" in models:
            model = models["survival"]
            sigma = (self.sigma_survival + self.sigma_collapse) / 2.0
        else:
            model = fallback
            sigma = (self.sigma_survival + self.sigma_collapse) / 2.0

        # 4. Per-seed prediction with spatial smoothing
        grid0_arr = np.asarray(seed0_grid)
        predictions = []
        for seed_idx in range(len(initial_states)):
            grid = initial_states[seed_idx]["grid"]
            grid_arr = np.asarray(grid)

            # Feature-lookup base prediction
            prior = predict_feature_lookup(grid, model["lookup"], model["baseline"])

            # Apply Gaussian spatial smoothing
            smoothed = spatial_smooth(prior, sigma=sigma)

            # Restore static cells: ocean and mountain get deterministic predictions
            for y in range(H):
                for x in range(W):
                    cell = int(grid_arr[y, x])
                    if cell == OCEAN:
                        smoothed[y, x, :] = 0.0
                        smoothed[y, x, 0] = 1.0  # class 0 = ocean/empty
                    elif cell == MOUNTAIN:
                        smoothed[y, x, :] = 0.0
                        smoothed[y, x, 5] = 1.0  # class 5 = mountain

            # Normalize
            pred = normalize(smoothed)
            predictions.append(pred)

        return PredictionResult(
            predictions=predictions,
            regime_detected=regime,
            survival_rate_observed=stats.get("survival_rate"),
            queries_used=queries_used,
            metadata={
                "confidence": confidence,
                "stats": stats,
                "sigma": sigma,
            },
        )

    def _build_regime_models(self):
        """Build regime-specific feature lookup models (same as V3Strategy)."""
        cache = load_cache(self.cache_path)
        seeds = extract_seeds(cache)

        if self.train_round_ids is not None:
            seeds = [s for s in seeds if s["round_id"] in self.train_round_ids]

        if not seeds:
            return {}, {"lookup": {}, "baseline": {}, "n_seeds": 0}

        rounds = defaultdict(list)
        for s in seeds:
            rounds[s["round_id"]].append(s)

        # Classify each round ONCE (not per-seed)
        round_regimes = {}
        for rid, rs in rounds.items():
            round_regimes[rid] = classify_round_regime(rs)[0]

        models = {}
        for regime_type in ["survival", "collapse"]:
            regime_seeds = [
                s for rid, rs in rounds.items() for s in rs
                if round_regimes[rid] == regime_type
            ]
            if regime_seeds:
                models[regime_type] = {
                    "lookup": build_feature_lookup(regime_seeds),
                    "baseline": build_terrain_baseline(regime_seeds),
                    "n_seeds": len(regime_seeds),
                }

        fallback = {
            "lookup": build_feature_lookup(seeds),
            "baseline": build_terrain_baseline(seeds),
            "n_seeds": len(seeds),
        }

        return models, fallback

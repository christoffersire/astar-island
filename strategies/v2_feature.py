"""V2 Feature Strategy: Regime detection + enhanced distance/cluster feature lookup."""
from __future__ import annotations

import numpy as np
from collections import defaultdict

from strategies.base import Strategy
from core.types import MapAnalysis, PredictionResult, H, W
from components.feature_lookup import (
    load_cache, extract_seeds,
    build_feature_lookup_v2, build_terrain_baseline, predict_feature_lookup_v2,
)
from components.regime_detection import (
    classify_round_regime, detect_regime_from_observations,
    select_regime_detection_viewports,
)


class V2FeatureStrategy(Strategy):
    name = "v2_feature"
    description = "Enhanced distance/cluster feature lookup with regime detection. 5-10 queries."

    def __init__(self, detection_queries: int = 10, **kwargs):
        super().__init__(**kwargs)
        self.detection_queries = detection_queries

    def recommended_for(self, map_analysis: MapAnalysis) -> float:
        if not map_analysis.all_isolated:
            return 0.6
        return 0.4

    def query_budget(self) -> tuple[int, int]:
        return (5, self.detection_queries)

    def predict(self, round_id, initial_states, query_fn, budget):
        models, fallback = self._build_regime_models()

        seed0_grid = initial_states[0]["grid"]
        viewports = select_regime_detection_viewports(
            np.asarray(seed0_grid), n_viewports=self.detection_queries
        )

        detection_obs = []
        queries_used = 0
        for vx, vy, vw, vh in viewports[:min(self.detection_queries, budget)]:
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

        if regime in models and confidence >= 0.5:
            model = models[regime]
        elif "survival" in models:
            model = models["survival"]
        else:
            model = fallback

        predictions = []
        for seed_idx in range(len(initial_states)):
            grid = initial_states[seed_idx]["grid"]
            prior = predict_feature_lookup_v2(grid, model["lookup"], model["baseline"])

            # regime_adjust is in root — optional import
            try:
                from regime_adjust import adjust_prior_to_regime
                adjusted = adjust_prior_to_regime(prior, grid, stats)
            except ImportError:
                adjusted = prior

            predictions.append(adjusted)

        return PredictionResult(
            predictions=predictions,
            regime_detected=regime,
            survival_rate_observed=stats.get("survival_rate"),
            queries_used=queries_used,
            metadata={"confidence": confidence, "stats": stats},
        )

    def _build_regime_models(self):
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
                    "lookup": build_feature_lookup_v2(regime_seeds),
                    "baseline": build_terrain_baseline(regime_seeds),
                    "n_seeds": len(regime_seeds),
                }

        fallback = {
            "lookup": build_feature_lookup_v2(seeds),
            "baseline": build_terrain_baseline(seeds),
            "n_seeds": len(seeds),
        }

        return models, fallback

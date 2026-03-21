"""Portfolio-optimized ensemble strategy.

Blends N sub-strategies with KL-aware, worst-fold-minimizing,
regime-conditioned weights computed offline by covariance_optimizer.
"""
from __future__ import annotations

import numpy as np

from core.types import (
    MapAnalysis, PredictionResult, H, W, NUM_CLASSES,
    SETTLEMENT, PORT, FOREST, OCEAN, MOUNTAIN,
)
from components.covariance_optimizer import load_weights, blend_predictions
from components.post_processing import enforce_floor
from components.regime_detection import detect_regime_from_observations
from strategies.base import Strategy
from strategies.caching_query_proxy import CachingQueryProxy


class CovarianceEnsemble(Strategy):
    name = "covariance_ensemble"
    description = "Portfolio-optimized blend of all strategies"

    def __init__(
        self,
        cache_path="data/ground_truth/cache.json",
        replay_dir="data/replays",
        train_round_ids=None,
        weights_path="data/results/backtest/weights/covariance_weights.json",
        sub_strategies=None,
    ):
        super().__init__(cache_path, replay_dir, train_round_ids)
        raw = load_weights(weights_path)
        self.weight_strategy_names = raw.get("strategy_names", [])
        self.weights = raw.get("weights", raw)  # fallback for old format
        self.sub_strategies = sub_strategies or self._init_default_strategies()

    def _init_default_strategies(self):
        from strategies.registry import list_strategies
        return [
            s for s in list_strategies(
                cache_path=self.cache_path,
                replay_dir=self.replay_dir,
                train_round_ids=self.train_round_ids,
            )
            if s.name != self.name
        ]

    def recommended_for(self, map_analysis: MapAnalysis) -> float:
        return 0.95

    def query_budget(self) -> tuple[int, int]:
        return (10, 50)

    def predict(
        self,
        round_id: str,
        initial_states: list,
        query_fn,
        budget: int = 50,
    ) -> PredictionResult:
        proxy = CachingQueryProxy(query_fn, budget=budget)

        # Run all sub-strategies with shared query proxy
        all_predictions = {}
        for strat in self.sub_strategies:
            result = strat.predict(round_id, initial_states, proxy, budget)
            all_predictions[strat.name] = result

        # Estimate regime from observations collected by proxy
        initial_grid = np.array(initial_states[0]["grid"])
        alpha = self._estimate_regime_alpha(proxy, initial_grid)

        # Interpolate weights
        strategy_names = sorted(all_predictions.keys())
        weight_entry = self.weights.get("global", {})
        collapse_w = np.array(weight_entry.get(
            "collapse_weights", [1.0 / len(strategy_names)] * len(strategy_names)
        ))
        survival_w = np.array(weight_entry.get(
            "survival_weights", [1.0 / len(strategy_names)] * len(strategy_names)
        ))

        weights = alpha * survival_w + (1 - alpha) * collapse_w

        # Blend per seed
        blended = []
        for seed_idx in range(len(initial_states)):
            seed_preds = [
                all_predictions[name].predictions[seed_idx]
                for name in strategy_names
            ]
            blend = blend_predictions(seed_preds, weights)
            blend = enforce_floor(blend)
            blended.append(blend)

        return PredictionResult(
            predictions=blended,
            regime_detected=f"alpha={alpha:.2f}",
            survival_rate_observed=alpha,
            queries_used=proxy.used,
            metadata={
                "weights": weights.tolist(),
                "strategy_names": strategy_names,
                "alpha": alpha,
            },
        )

    def _estimate_regime_alpha(self, proxy, initial_grid):
        """Estimate continuous regime from cached observations.

        Returns alpha in [0, 1] where 0 = collapse, 1 = high survival.
        Uses observations already collected by sub-strategies via proxy.
        """
        observations = []
        for key, result in proxy.cache.items():
            if result is not None:
                round_id, seed_idx, vx, vy, vw, vh = key
                # detect_regime_from_observations expects dicts, not Observation dataclass
                observations.append({
                    "seed_index": seed_idx, "vx": vx, "vy": vy,
                    "vw": vw, "vh": vh, "grid": result["grid"],
                })

        if not observations:
            return 0.5  # no data, assume middle

        regime, confidence, stats = detect_regime_from_observations(
            observations, initial_grid
        )

        survival_rate = stats.get("survival_rate", 0.5)
        # Map survival rate to alpha: sigmoid-like mapping centered at 0.15
        alpha = 1.0 / (1.0 + np.exp(-10 * (survival_rate - 0.15)))
        return float(alpha)

    # ── Future extension stubs ──────────────────────────────────────────

    def reoptimize_weights(self, similar_round_ids):
        """Re-run weight optimization on similar rounds. Future extension."""
        raise NotImplementedError("Round-time reoptimization is a future extension")

    def refine_with_observations(self, prediction, observations, initial_grid):
        """Bayesian update of blended prediction. Future extension."""
        raise NotImplementedError("Observation refinement is a future extension")

    def confidence_check(self, prediction, similar_round_ids):
        """Backtest prediction against similar rounds. Future extension."""
        raise NotImplementedError("Confidence checking is a future extension")

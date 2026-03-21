"""MarkovStandaloneStrategy: Pure replay transition matrix predictions.

Uses ONLY Markov transition matrices from replay data — no feature lookup tables.
This produces errors uncorrelated with feature-lookup strategies, making it
valuable for portfolio diversification and ensemble blending.

Architecture:
1. Build regime_map from training data (ground truth cache)
2. Fit MarkovPredictor globally and per-regime (with include_rounds for LOO)
3. Detect regime from viewport observations
4. Predict using predict_regime_blend() per seed
5. Post-process: normalize
"""
from __future__ import annotations

import numpy as np
from collections import defaultdict

from strategies.base import Strategy
from core.types import MapAnalysis, PredictionResult, H, W, NUM_CLASSES
from components.markov_predictor import MarkovPredictor
from components.regime_detection import (
    classify_round_regime,
    detect_regime_from_observations,
    select_regime_detection_viewports,
)
from components.feature_lookup import load_cache, extract_seeds
from components.post_processing import normalize


class MarkovStandaloneStrategy(Strategy):
    """Pure Markov chain strategy using only replay transition matrices.

    Lower confidence than feature-lookup strategies (0.4) because it has
    no access to ground truth feature tables. However, its errors are
    structurally different, making it valuable for ensemble diversification.
    """

    name = "markov_standalone"
    description = (
        "Pure Markov transition matrices from replays. "
        "Lightweight (5-10 queries). Uncorrelated errors for ensemble diversity."
    )

    def __init__(self, detection_queries: int = 10, **kwargs):
        super().__init__(**kwargs)
        self.detection_queries = detection_queries

    def recommended_for(self, map_analysis: MapAnalysis) -> float:
        """Return low-moderate confidence — useful as ensemble component."""
        return 0.4

    def query_budget(self) -> tuple[int, int]:
        return (5, self.detection_queries)

    def predict(
        self,
        round_id: str,
        initial_states: list,
        query_fn,
        budget: int,
    ) -> PredictionResult:
        """Run pure Markov prediction pipeline.

        Steps:
        1. Build regime map from training data
        2. Fit MarkovPredictor (global + per-regime)
        3. Detect regime from viewport observations
        4. Predict per seed using regime-blended Markov transitions
        5. Normalize and return
        """
        n_seeds = len(initial_states)

        # Step 1: Build regime map from training data
        regime_map = self._build_regime_map()

        # Step 2: Fit MarkovPredictor
        predictor = MarkovPredictor()
        predictor.fit(
            replay_dir=self.replay_dir,
            include_rounds=self.train_round_ids,
        )
        predictor.fit_per_regime(
            replay_dir=self.replay_dir,
            regime_map=regime_map,
            include_rounds=self.train_round_ids,
        )

        # Step 3: Detect regime from viewport observations
        seed0_grid = initial_states[0]["grid"]
        viewports = select_regime_detection_viewports(
            np.asarray(seed0_grid), n_viewports=self.detection_queries,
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
            detection_obs, seed0_grid,
        )

        # Step 4: Predict per seed using Markov transitions
        predictions = []
        for seed_idx in range(n_seeds):
            grid = initial_states[seed_idx]["grid"]

            if predictor.fitted:
                pred = predictor.predict_regime_blend(
                    grid,
                    regime=regime if regime in ("survival", "collapse") else "survival",
                    confidence=confidence,
                    n_steps=50,
                )
            else:
                # Fallback: uniform prediction
                pred = np.full((H, W, NUM_CLASSES), 1.0 / NUM_CLASSES)

            # Step 5: Post-process
            pred = normalize(pred)
            predictions.append(pred)

        return PredictionResult(
            predictions=predictions,
            regime_detected=regime,
            survival_rate_observed=stats.get("survival_rate"),
            queries_used=queries_used,
            metadata={"confidence": confidence, "stats": stats},
        )

    def _build_regime_map(self) -> dict[str, str]:
        """Build {round_id: regime_label} map from ground truth cache.

        Returns empty dict if cache is unavailable.
        """
        try:
            cache = load_cache(self.cache_path)
        except (FileNotFoundError, Exception):
            return {}

        seeds = extract_seeds(cache)

        if self.train_round_ids is not None:
            seeds = [s for s in seeds if s["round_id"] in self.train_round_ids]

        if not seeds:
            return {}

        rounds = defaultdict(list)
        for s in seeds:
            rounds[s["round_id"]].append(s)

        regime_map = {}
        for rid, round_seeds in rounds.items():
            regime_label, _ = classify_round_regime(round_seeds)
            regime_map[rid] = regime_label

        return regime_map

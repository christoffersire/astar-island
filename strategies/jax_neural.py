"""JAX Neural Strategy: MLP trained on competition loss function."""
from __future__ import annotations

import os

import numpy as np

from strategies.base import Strategy
from core.types import (
    DIRS8,
    OCEAN,
    PORT,
    SETTLEMENT,
    MapAnalysis,
    PredictionResult,
    H,
    W,
)
from components.regime_detection import (
    detect_regime_from_observations,
    select_regime_detection_viewports,
)
from components.post_processing import normalize


class JaxNeuralStrategy(Strategy):
    """MLP trained on competition loss (entropy-weighted KL).

    Uses JAX/equinox to train an MLP directly on the entropy-weighted KL
    divergence, which is the exact competition scoring metric. Refits the
    model on each predict() call for correct LOO backtesting; in production
    you would pre-train and load weights.
    """

    name = "jax_neural"
    description = "MLP trained on competition loss (entropy-weighted KL)."

    def __init__(self, detection_queries: int = 10, **kwargs):
        super().__init__(**kwargs)
        self.detection_queries = detection_queries

    def recommended_for(self, map_analysis: MapAnalysis) -> float:
        """Return moderate confidence -- useful as ensemble component."""
        return 0.5

    def query_budget(self) -> tuple[int, int]:
        return (5, self.detection_queries)

    def predict(
        self,
        round_id: str,
        initial_states: list,
        query_fn,
        budget: int,
    ) -> PredictionResult:
        """Run JAX neural prediction pipeline.

        Steps:
        1. Detect regime from viewport observations
        2. Fit JaxPredictor on replay distribution.npy data
        3. Predict per seed
        4. Post-process and return
        """
        from components.jax_predictor import JaxPredictor

        # Step 1: Regime detection
        seed0_grid = initial_states[0]["grid"]
        viewports = select_regime_detection_viewports(
            np.asarray(seed0_grid), n_viewports=self.detection_queries,
        )

        detection_obs = []
        queries_used = 0
        for vx, vy, vw, vh in viewports[: min(self.detection_queries, budget)]:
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

        # Step 2: Fit predictor
        predictor = JaxPredictor()
        if os.path.exists(self.replay_dir):
            predictor.fit(
                replay_dir=self.replay_dir,
                cache_path=self.cache_path,
                exclude_rounds=[round_id],
                epochs=30,
            )

        # Step 3: Compute round features from first seed
        grid0 = np.asarray(initial_states[0]["grid"])
        n_ports = int(np.sum(grid0 == PORT))
        n_settlements = int(np.sum(grid0 == SETTLEMENT))
        n_coastal = 0
        for y in range(H):
            for x in range(W):
                if grid0[y, x] == SETTLEMENT:
                    for dy, dx in DIRS8:
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < H and 0 <= nx < W and grid0[ny, nx] == OCEAN:
                            n_coastal += 1
                            break
        round_features = {
            "n_ports": n_ports,
            "n_settlements": n_settlements,
            "n_coastal": n_coastal,
        }

        # Step 4: Predict per seed
        predictions = []
        for seed_idx in range(len(initial_states)):
            grid = initial_states[seed_idx]["grid"]
            pred = predictor.predict(np.asarray(grid), round_features)
            pred = normalize(pred)
            predictions.append(pred)

        return PredictionResult(
            predictions=predictions,
            regime_detected=regime,
            survival_rate_observed=stats.get("survival_rate"),
            queries_used=queries_used,
            metadata={"confidence": confidence, "strategy": "jax_neural"},
        )

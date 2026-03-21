"""V7 Strategy: Multi-Scenario Adaptive Ensemble.

Orchestrates:
1. Scenario generation (replay anchors + v3 lookups + Markov)
2. Calibration queries (2 per seed, 10 total)
3. Decision gate (effective scenario count)
4. Targeted stochastic correction (remaining queries)
5. Ensemble blend + finalize
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from core.types import (
    Observation, PredictionResult,
    NUM_CLASSES, W, H, VP_SIZE,
    TERRAIN_TO_CLASS,
)
from core.grid import analyze_map
from strategies.base import Strategy
from strategies.v7.replay_scenarios import (
    build_replay_scenario_library,
    generate_all_scenarios,
)
from strategies.v7.scenario_scorer import ScenarioScorer, Scenario
from strategies.v7.adaptive_planner import AdaptiveViewportPlanner
from strategies.v7.ensemble_blender import (
    blend_scenarios,
    blend_and_finalize,
    compute_observed_regime_stats,
)

# ── Config ───────────────────────────────────────────────────────────────────

CALIBRATION_QUERIES_PER_SEED = 2
EXTRA_CALIBRATION_PER_SEED = 3
DECISION_GATE_THRESHOLD = 3.0     # effective_count below this = dominant
SCORER_TAU = 1.0


def _update_observed_mask(mask, obs: Observation) -> None:
    for dy in range(obs.vh):
        for dx in range(obs.vw):
            y, x = obs.vy + dy, obs.vx + dx
            if 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1]:
                mask[y, x] = True


class V7Strategy(Strategy):
    """Multi-scenario adaptive ensemble strategy (v7).

    Generates a library of scenarios from replay data, v3 feature lookups,
    and a Markov predictor, then uses Bayesian scoring to identify the best
    regime hypothesis and blend scenario predictions.
    """

    name = "v7"
    description = "Multi-scenario adaptive ensemble with Bayesian calibration"

    def recommended_for(self, map_analysis) -> float:
        """V7 is the most capable strategy — recommend for all maps."""
        return 0.9

    def query_budget(self) -> tuple[int, int]:
        """Return (min_queries, max_queries) per round across all seeds.

        Min: calibration only (2 × n_seeds, conservatively 5 seeds → 10)
        Max: calibration + extra calibration + correction (50 × n_seeds)
        """
        return (10, 50)

    def predict(
        self,
        round_id: str,
        initial_states: list,
        query_fn: Callable,
        budget: int,
    ) -> PredictionResult:
        """Run full v7 prediction pipeline.

        Args:
            round_id: Identifier for this round.
            initial_states: List of dicts with "grid" key (one per seed).
            query_fn: Callable(round_id, seed_index, vx, vy, vw, vh) → dict
                      with "grid" key.
            budget: Max queries per seed.

        Returns:
            PredictionResult with per-seed predictions.
        """
        n_seeds = len(initial_states)
        grid = initial_states[0]["grid"]
        grid_arr = np.asarray(grid)

        # ── Phase 1: Build Scenarios ──────────────────────────────────────
        replay_library = build_replay_scenario_library(self.replay_dir)

        # Filter training data to avoid data leak in backtest
        train_seeds = None
        if self.train_round_ids is not None:
            # train_round_ids restricts which replay rounds are used
            replay_library = {
                rid: v for rid, v in replay_library.items()
                if rid in self.train_round_ids
            }

        scenarios = generate_all_scenarios(
            grid, replay_library,
            include_v3=True, include_markov=True,
            train_seeds=train_seeds,
        )

        # JAX gap-fill (optional)
        try:
            import json as _json
            import os as _os
            from jax_scenarios import build_gap_fill_params, generate_jax_scenarios
            base_params_file = "optimized_params_v2.json"
            if _os.path.exists(base_params_file):
                with open(base_params_file) as f:
                    base_params = _json.load(f)
                gap_params = build_gap_fill_params(base_params)
                jax_scens = generate_jax_scenarios(grid, base_params, gap_params)
                scenarios.extend(jax_scens)
        except ImportError:
            pass

        # If no scenarios were generated, return uniform predictions
        if not scenarios:
            uniform = np.full((H, W, NUM_CLASSES), 1.0 / NUM_CLASSES)
            return PredictionResult(
                predictions=[uniform.copy() for _ in range(n_seeds)],
                regime_detected=None,
                queries_used=0,
                metadata={"scenarios": 0},
            )

        # ── Phase 2: Calibration Queries ──────────────────────────────────
        scorer = ScenarioScorer(scenarios, tau=SCORER_TAU)
        planner = AdaptiveViewportPlanner(grid, vp_size=VP_SIZE)

        per_seed_obs: dict[int, list] = {i: [] for i in range(n_seeds)}
        per_seed_mask = {
            i: np.zeros((H, W), dtype=bool) for i in range(n_seeds)
        }

        cal_per_seed = min(CALIBRATION_QUERIES_PER_SEED, budget)
        for _q_round in range(cal_per_seed):
            for seed_idx in range(n_seeds):
                vx, vy, vw, vh = planner.plan_calibration_viewport(
                    scenarios, scorer.get_weights(),
                    per_seed_mask[seed_idx],
                )
                vw = min(vw, W - vx)
                vh = min(vh, H - vy)

                result = query_fn(round_id, seed_idx, vx, vy, vw, vh)
                obs = Observation(vx=vx, vy=vy, vw=vw, vh=vh,
                                  grid=result["grid"], seed_index=seed_idx)

                scorer.update(obs, grid)
                per_seed_obs[seed_idx].append(obs)
                _update_observed_mask(per_seed_mask[seed_idx], obs)

        weights = scorer.get_weights()
        eff = scorer.effective_count()
        best_idx, best_w = scorer.best_scenario()

        # ── Phase 3: Decision Gate ────────────────────────────────────────
        queries_used_per_seed = cal_per_seed
        if eff >= DECISION_GATE_THRESHOLD:
            extra = min(EXTRA_CALIBRATION_PER_SEED,
                        budget - queries_used_per_seed)
            for _q_round in range(extra):
                for seed_idx in range(n_seeds):
                    vx, vy, vw, vh = planner.plan_calibration_viewport(
                        scenarios, scorer.get_weights(),
                        per_seed_mask[seed_idx],
                    )
                    vw = min(vw, W - vx)
                    vh = min(vh, H - vy)

                    result = query_fn(round_id, seed_idx, vx, vy, vw, vh)
                    obs = Observation(vx=vx, vy=vy, vw=vw, vh=vh,
                                      grid=result["grid"], seed_index=seed_idx)

                    scorer.update(obs, grid)
                    per_seed_obs[seed_idx].append(obs)
                    _update_observed_mask(per_seed_mask[seed_idx], obs)

            queries_used_per_seed += extra
            weights = scorer.get_weights()
            eff = scorer.effective_count()
            best_idx, best_w = scorer.best_scenario()

        # ── Phase 4: Targeted Stochastic Correction ───────────────────────
        ensemble_pred = blend_scenarios(scenarios, weights)

        for seed_idx in range(n_seeds):
            queries_remaining = budget - len(per_seed_obs[seed_idx])
            for _q in range(queries_remaining):
                vx, vy, vw, vh = planner.plan_correction_viewport(
                    ensemble_pred, per_seed_mask[seed_idx],
                )
                vw = min(vw, W - vx)
                vh = min(vh, H - vy)

                result = query_fn(round_id, seed_idx, vx, vy, vw, vh)
                obs = Observation(vx=vx, vy=vy, vw=vw, vh=vh,
                                  grid=result["grid"], seed_index=seed_idx)

                scorer.update(obs, grid)
                per_seed_obs[seed_idx].append(obs)
                _update_observed_mask(per_seed_mask[seed_idx], obs)

        # Update weights after all correction queries
        weights = scorer.get_weights()

        # ── Phase 5: Blend and Finalize ───────────────────────────────────
        observed_stats = compute_observed_regime_stats(per_seed_obs, grid)

        predictions = []
        for seed_idx in range(n_seeds):
            prediction = blend_and_finalize(
                scenarios, weights,
                per_seed_obs[seed_idx],
                grid,
                observed_stats=observed_stats,
            )
            predictions.append(prediction)

        total_queries = sum(len(obs) for obs in per_seed_obs.values())

        return PredictionResult(
            predictions=predictions,
            regime_detected=scenarios[best_idx].name if scenarios else None,
            survival_rate_observed=observed_stats.get("survival_rate"),
            queries_used=total_queries,
            metadata={
                "scenarios": len(scenarios),
                "best_scenario": scenarios[best_idx].name,
                "best_weight": best_w,
                "effective_count": eff,
            },
        )

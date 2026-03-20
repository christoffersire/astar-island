#!/usr/bin/env python3
"""
Regime-specific prediction system.

Core insight: different rounds have completely different hidden parameters.
Maps look identical but outcomes are totally different.
The ONLY way to know the regime is to observe it from API queries.

This module:
1. Classifies rounds into regime types from ground truth data
2. Trains separate models per regime
3. Detects regime from a small number of API viewport observations
4. Returns regime-specific predictions

Current known regimes (from 3 rounds of data):
- "survival": settlements survive ~40%, expand onto plains, forests get colonized
- "collapse": settlements die ~100%, everything reverts to empty/forest
"""

import json
import numpy as np
from collections import defaultdict
from feature_predictor import (
    load_cache, extract_seeds, normalize_pred, weighted_kl_score,
    build_terrain_baseline, predict_terrain_baseline,
    build_feature_lookup, predict_feature_lookup,
    entropy, kl_divergence, NUM_CLASSES, W, H, MIN_PROB,
)

# Terrain codes
OCEAN = 10
PLAINS = 11
EMPTY = 0
SETTLEMENT = 1
PORT = 2
RUIN = 3
FOREST = 4
MOUNTAIN = 5


# ── Regime classification ────────────────────────────────────────────────────

def classify_round_regime(seeds_for_round):
    """Classify a round's regime from its ground truth data.
    Returns regime label and key statistics."""
    survival_rates = []
    for seed in seeds_for_round:
        grid = np.array(seed["initial_grid"])
        gt = seed["ground_truth"]
        mask = (grid == SETTLEMENT) | (grid == PORT)
        if mask.sum() > 0:
            survival = (gt[mask, 1] + gt[mask, 2]).mean()
            survival_rates.append(survival)

    avg_survival = np.mean(survival_rates) if survival_rates else 0.5

    if avg_survival < 0.10:
        return "collapse", avg_survival
    else:
        return "survival", avg_survival


def detect_regime_from_observations(observations, initial_grid):
    """Detect regime from API query viewport observations.

    observations: list of observed grids from /simulate calls
    Each observation is dict with vx, vy, vw, vh, grid

    Returns (regime_label, confidence, stats)
    """
    grid = np.array(initial_grid)

    # Count what happened to initial settlements in observed viewports
    n_initial_settlements = 0
    n_survived = 0
    n_to_empty = 0
    n_to_forest = 0
    n_to_ruin = 0

    for obs in observations:
        vx, vy = obs["vx"], obs["vy"]
        obs_grid = obs["grid"]
        for dy, row in enumerate(obs_grid):
            for dx, cell in enumerate(row):
                y, x = vy + dy, vx + dx
                if y >= H or x >= W:
                    continue
                init = grid[y, x]
                if init in (SETTLEMENT, PORT):
                    n_initial_settlements += 1
                    if cell in (SETTLEMENT, PORT):
                        n_survived += 1
                    elif cell in (EMPTY, PLAINS, OCEAN):
                        n_to_empty += 1
                    elif cell == FOREST:
                        n_to_forest += 1
                    elif cell == RUIN:
                        n_to_ruin += 1

    if n_initial_settlements == 0:
        return "unknown", 0.0, {}

    survival_rate = n_survived / n_initial_settlements

    stats = {
        "n_observed_settlements": n_initial_settlements,
        "survival_rate": survival_rate,
        "to_empty_rate": n_to_empty / n_initial_settlements,
        "to_forest_rate": n_to_forest / n_initial_settlements,
        "to_ruin_rate": n_to_ruin / n_initial_settlements,
    }

    # Classification thresholds
    if survival_rate < 0.15:
        confidence = min(1.0, n_initial_settlements / 5)
        return "collapse", confidence, stats
    elif survival_rate > 0.20:
        confidence = min(1.0, n_initial_settlements / 5)
        return "survival", confidence, stats
    else:
        # Ambiguous — need more observations
        confidence = min(0.5, n_initial_settlements / 10)
        return "uncertain", confidence, stats


# ── Regime-specific models ───────────────────────────────────────────────────

class RegimePredictor:
    """Holds separate feature lookup models per regime."""

    def __init__(self):
        self.regime_lookups = {}
        self.regime_baselines = {}
        self.fallback_lookup = None
        self.fallback_baseline = None

    def train(self, all_seeds):
        """Train per-regime models from historical data."""
        # Group seeds by round, classify each round
        rounds = defaultdict(list)
        for seed in all_seeds:
            rounds[seed["round_id"]].append(seed)

        regime_seeds = defaultdict(list)
        print("  Round regime classification:")
        for round_id, round_seeds in rounds.items():
            regime, survival = classify_round_regime(round_seeds)
            print(f"    {round_id[:8]}: {regime} (survival={survival:.3f})")
            regime_seeds[regime].extend(round_seeds)

        # Train per-regime models
        for regime, seeds in regime_seeds.items():
            print(f"  Training {regime} model ({len(seeds)} seeds)...")
            self.regime_baselines[regime] = build_terrain_baseline(seeds)
            self.regime_lookups[regime] = build_feature_lookup(seeds)

        # Fallback: trained on all data (used when regime is uncertain)
        self.fallback_baseline = build_terrain_baseline(all_seeds)
        self.fallback_lookup = build_feature_lookup(all_seeds)

    def predict(self, initial_grid, regime="uncertain", confidence=0.0):
        """Predict using regime-specific model.

        If regime is certain, use that model directly.
        If uncertain, blend regime models weighted by confidence.
        """
        if regime in self.regime_lookups and confidence > 0.5:
            # High confidence — use regime-specific model
            return predict_feature_lookup(
                initial_grid,
                self.regime_lookups[regime],
                self.regime_baselines[regime],
            )
        elif regime in self.regime_lookups and confidence > 0.2:
            # Medium confidence — blend regime-specific with fallback
            regime_pred = predict_feature_lookup(
                initial_grid,
                self.regime_lookups[regime],
                self.regime_baselines[regime],
            )
            fallback_pred = predict_feature_lookup(
                initial_grid,
                self.fallback_lookup,
                self.fallback_baseline,
            )
            blended = confidence * regime_pred + (1 - confidence) * fallback_pred
            return normalize_pred(blended)
        else:
            # Low confidence or unknown — use fallback
            return predict_feature_lookup(
                initial_grid,
                self.fallback_lookup,
                self.fallback_baseline,
            )


# ── Viewport selection for regime detection ──────────────────────────────────

def select_regime_detection_viewports(initial_grid, n_viewports=3):
    """Select viewports that will best reveal the regime.
    Prioritize viewports containing initial settlements."""
    grid = np.array(initial_grid)

    # Score each possible 15x15 viewport by settlement count
    candidates = []
    for vy in range(0, H - 14, 5):  # step by 5 to avoid too many candidates
        for vx in range(0, W - 14, 5):
            vw = min(15, W - vx)
            vh = min(15, H - vy)
            window = grid[vy:vy+vh, vx:vx+vw]
            n_settl = np.sum((window == SETTLEMENT) | (window == PORT))
            if n_settl > 0:
                candidates.append((n_settl, vx, vy, vw, vh))

    candidates.sort(reverse=True)

    # Pick non-overlapping viewports
    selected = []
    used = set()
    for n_settl, vx, vy, vw, vh in candidates:
        if len(selected) >= n_viewports:
            break
        # Check overlap with already selected
        overlap = False
        for svx, svy, svw, svh in selected:
            if (vx < svx + svw and vx + vw > svx and
                vy < svy + svh and vy + vh > svy):
                overlap = True
                break
        if not overlap:
            selected.append((vx, vy, vw, vh))

    return selected


# ── Evaluation ───────────────────────────────────────────────────────────────

def simulate_query_from_gt(ground_truth, initial_grid, vx, vy, vw, vh, rng):
    """Simulate an API query by sampling from ground truth."""
    class_to_terrain = {0: 11, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}
    observed_grid = []
    for dy in range(vh):
        row = []
        y = vy + dy
        for dx in range(vw):
            x = vx + dx
            if y >= H or x >= W:
                row.append(0)
                continue
            init = initial_grid[y][x]
            if init == OCEAN:
                row.append(OCEAN)
            elif init == MOUNTAIN:
                row.append(MOUNTAIN)
            else:
                cls = rng.choice(6, p=ground_truth[y, x])
                row.append(class_to_terrain[cls])
        observed_grid.append(row)
    return observed_grid


def evaluate_full_pipeline(cache, n_detection_queries=3, n_replay_runs=20):
    """Full pipeline evaluation: detect regime from simulated queries,
    then predict using regime-specific model."""
    seeds = extract_seeds(cache)
    round_ids = list(set(s["round_id"] for s in seeds))

    print(f"Evaluating with {n_detection_queries} regime detection queries per seed")
    print(f"Replaying {n_replay_runs} times per round\n")

    for held_out in round_ids:
        train_seeds = [s for s in seeds if s["round_id"] != held_out]
        test_seeds = [s for s in seeds if s["round_id"] == held_out]

        # Train regime predictor on training rounds
        predictor = RegimePredictor()
        predictor.train(train_seeds)

        # Also compute the non-regime baseline for comparison
        baseline_lookup = build_feature_lookup(train_seeds)
        baseline_terrain = build_terrain_baseline(train_seeds)

        # Run multiple replays
        regime_scores = []
        baseline_scores = []
        detected_regimes = []

        for run in range(n_replay_runs):
            rng = np.random.default_rng(run * 1000 + 42)

            run_regime_scores = []
            run_baseline_scores = []

            for seed in test_seeds:
                grid = seed["initial_grid"]
                gt = seed["ground_truth"]

                # Baseline: no regime detection
                baseline_pred = predict_feature_lookup(grid, baseline_lookup, baseline_terrain)
                baseline_score = weighted_kl_score(gt, baseline_pred)
                run_baseline_scores.append(baseline_score)

                # Regime pipeline: detect from simulated queries
                viewports = select_regime_detection_viewports(grid, n_viewports=n_detection_queries)
                observations = []
                for vx, vy, vw, vh in viewports:
                    obs_grid = simulate_query_from_gt(gt, grid, vx, vy, vw, vh, rng)
                    observations.append({"vx": vx, "vy": vy, "vw": vw, "vh": vh, "grid": obs_grid})

                regime, confidence, stats = detect_regime_from_observations(observations, grid)
                regime_pred = predictor.predict(grid, regime, confidence)
                regime_score = weighted_kl_score(gt, regime_pred)
                run_regime_scores.append(regime_score)

                if run == 0:
                    detected_regimes.append((regime, confidence, stats.get("survival_rate", "?")))

            regime_scores.append(np.mean(run_regime_scores))
            baseline_scores.append(np.mean(run_baseline_scores))

        regime_mean = np.mean(regime_scores)
        regime_std = np.std(regime_scores)
        baseline_mean = np.mean(baseline_scores)
        improvement = regime_mean - baseline_mean

        print(f"  Held out: {held_out[:8]}")
        print(f"    Baseline (mixed):     {baseline_mean:.2f}")
        print(f"    Regime-specific:      {regime_mean:.2f} ± {regime_std:.2f}")
        print(f"    Improvement:          {improvement:+.2f}")
        print(f"    Detection (run 0):    {[(r, f'conf={c:.2f}', f'surv={sr}') for r, c, sr in detected_regimes]}")
        print()


if __name__ == "__main__":
    cache = load_cache()
    print("=" * 60)
    print("REGIME-SPECIFIC PREDICTOR EVALUATION")
    print("=" * 60)
    print()
    evaluate_full_pipeline(cache, n_detection_queries=3, n_replay_runs=30)

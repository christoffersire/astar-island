# replay_scenarios.py
"""Replay-derived scenario library for v7 pipeline.

Builds per-round context→distribution transition tables from GCS replay data.
Each past round becomes an anchor scenario applied to any new grid.
Also wraps v3 feature lookups and Markov predictor as additional scenarios.
"""
import json
import os
from collections import defaultdict

import numpy as np

from shared_types import (
    Scenario, NUM_CLASSES, H, W,
    OCEAN, MOUNTAIN, SETTLEMENT, PORT, RUIN, FOREST, PLAINS, EMPTY,
    TERRAIN_TO_CLASS, extract_context, is_dynamic,
)


# ── Transition table extraction ──────────────────────────────────────────────

def build_replay_transition_table(replay_dir, round_id, n_seeds=5):
    """Build context → year-50 distribution from replay files for one round.

    Returns dict mapping CellContext tuples to np.ndarray of shape (NUM_CLASSES,).
    """
    counts = defaultdict(lambda: np.zeros(NUM_CLASSES, dtype=np.float64))

    for seed_idx in range(n_seeds):
        seed_dir = os.path.join(replay_dir, round_id, f"seed_{seed_idx}")
        if not os.path.isdir(seed_dir):
            continue

        for fname in sorted(os.listdir(seed_dir)):
            if not fname.endswith(".json"):
                continue
            with open(os.path.join(seed_dir, fname)) as f:
                replay = json.load(f)

            frames = replay.get("frames", [])
            if len(frames) < 2:
                continue

            initial_grid = np.asarray(frames[0]["grid"])
            final_grid = np.asarray(frames[-1]["grid"])
            h, w = initial_grid.shape

            for y in range(h):
                for x in range(w):
                    terrain = int(initial_grid[y, x])
                    if not is_dynamic(terrain):
                        continue
                    ctx = extract_context(initial_grid, x, y)
                    outcome = TERRAIN_TO_CLASS.get(int(final_grid[y, x]), 0)
                    counts[ctx][outcome] += 1

    # Normalize to probabilities
    table = {}
    for ctx, c in counts.items():
        total = c.sum()
        if total > 0:
            table[ctx] = c / total

    return table


def build_replay_scenario_library(replay_dir="data/replays"):
    """Build per-round transition tables from all available replay data.

    Returns dict: round_id → {"transition_table": dict, "fingerprint": dict}
    """
    library = {}

    if not os.path.isdir(replay_dir):
        return library

    for round_id in sorted(os.listdir(replay_dir)):
        round_path = os.path.join(replay_dir, round_id)
        if not os.path.isdir(round_path):
            continue

        table = build_replay_transition_table(replay_dir, round_id)
        if table:
            library[round_id] = {
                "transition_table": table,
                "fingerprint": compute_scenario_fingerprint(table),
            }

    return library


# ── Fingerprint extraction ───────────────────────────────────────────────────

def compute_scenario_fingerprint(transition_table):
    """Extract regime summary stats from a transition table.

    Returns dict with survival_rate, expansion_rate, ruin_rate, forest_stability.
    """
    survival_outcomes = []
    expansion_outcomes = []
    ruin_outcomes = []
    forest_stability = []

    for (tc, n_settl, n_forest, coastal), dist in transition_table.items():
        if tc == 1 or tc == 2:  # settlement or port initial
            survival_outcomes.append(dist[1] + dist[2])  # settl + port
            ruin_outcomes.append(dist[3])
        elif tc == 0:  # empty/plains initial
            expansion_outcomes.append(dist[1] + dist[2])
        elif tc == 4:  # forest initial
            forest_stability.append(dist[4])

    fp = {}
    if survival_outcomes:
        fp["survival_rate"] = float(np.mean(survival_outcomes))
    if expansion_outcomes:
        fp["expansion_rate"] = float(np.mean(expansion_outcomes))
    if ruin_outcomes:
        fp["ruin_rate"] = float(np.mean(ruin_outcomes))
    if forest_stability:
        fp["forest_stability"] = float(np.mean(forest_stability))

    return fp


# ── Scenario prediction ─────────────────────────────────────────────────────

def predict_from_round_scenario(initial_grid, transition_table,
                                 terrain_baseline=None):
    """Apply one round's transition table to a new grid.

    Returns np.ndarray of shape (h, w, NUM_CLASSES).
    """
    grid = np.asarray(initial_grid)
    h, w = grid.shape
    pred = np.zeros((h, w, NUM_CLASSES), dtype=np.float64)

    for y in range(h):
        for x in range(w):
            terrain = int(grid[y, x])
            tc = TERRAIN_TO_CLASS.get(terrain, 0)

            if not is_dynamic(terrain):
                pred[y, x, tc] = 1.0
                continue

            ctx = extract_context(grid, x, y)
            if ctx in transition_table:
                pred[y, x] = transition_table[ctx]
            elif terrain_baseline is not None and tc in terrain_baseline:
                pred[y, x] = terrain_baseline[tc]
            else:
                # Uniform fallback for unseen contexts
                pred[y, x] = 1.0 / NUM_CLASSES

    # Floor + normalize
    pred = np.maximum(pred, 0.001)
    pred /= pred.sum(axis=-1, keepdims=True)
    return pred


def _compute_cell_entropy(pred):
    """Per-cell Shannon entropy. Shape (h, w)."""
    p = np.clip(pred, 1e-10, 1.0)
    return -np.sum(p * np.log(p), axis=-1)


# ── Scenario generation ─────────────────────────────────────────────────────

def generate_all_scenarios(initial_grid, replay_library,
                            include_v3=True, include_markov=True,
                            train_seeds=None):
    """Generate all scenarios for a given initial grid.

    Args:
        initial_grid: 2D list or array of terrain codes
        replay_library: output of build_replay_scenario_library()
        include_v3: include v3 feature lookup scenarios (survival/collapse/mixed)
        include_markov: include Markov transition matrix scenario
        train_seeds: list of training seed dicts (for v3 scenarios, avoids data leak)

    Returns: list of Scenario objects
    """
    grid = np.asarray(initial_grid)
    scenarios = []

    # 1. Replay-derived anchor scenarios (one per past round)
    for round_id, data in replay_library.items():
        pred = predict_from_round_scenario(grid, data["transition_table"])
        scenarios.append(Scenario(
            name=f"replay_{round_id[:8]}",
            source="replay",
            prediction=pred,
            uncertainty=_compute_cell_entropy(pred),
            fingerprint=data["fingerprint"],
            prior_weight=1.0,
        ))

    # 2. v3 feature lookup scenarios (from feature_predictor.py)
    if include_v3:
        scenarios.extend(_build_v3_scenarios(grid, train_seeds=train_seeds))

    # 3. Markov transition matrix scenario
    if include_markov:
        markov_scenario = _build_markov_scenario(grid)
        if markov_scenario is not None:
            scenarios.append(markov_scenario)

    return scenarios


def _build_v3_scenarios(grid, train_seeds=None):
    """Build v3 regime-specific feature lookup scenarios.

    Args:
        grid: initial grid array
        train_seeds: if provided, use only these seeds (no data leak).
                     If None, falls back to loading all data from cache.
    """
    try:
        from feature_predictor import (
            load_cache, extract_seeds, build_feature_lookup,
            build_terrain_baseline, predict_feature_lookup,
        )
        from regime_predictor import classify_round_regime
    except ImportError:
        return []

    if train_seeds is not None:
        seeds = train_seeds
    else:
        try:
            cache = load_cache()
        except FileNotFoundError:
            return []
        seeds = extract_seeds(cache)

    if not seeds:
        return []

    from collections import defaultdict
    rounds = defaultdict(list)
    for s in seeds:
        rounds[s["round_id"]].append(s)

    regime_seeds = defaultdict(list)
    for rid, rs in rounds.items():
        regime, _ = classify_round_regime(rs)
        regime_seeds[regime].extend(rs)

    v3_scenarios = []

    for regime_name in ["survival", "collapse"]:
        if regime_name not in regime_seeds:
            continue
        lookup = build_feature_lookup(regime_seeds[regime_name])
        baseline = build_terrain_baseline(regime_seeds[regime_name])
        pred = predict_feature_lookup(grid, lookup, baseline)
        pred = np.maximum(pred, 0.001)
        pred /= pred.sum(axis=-1, keepdims=True)
        fp = compute_scenario_fingerprint(
            {})  # fingerprint from prediction directly
        v3_scenarios.append(Scenario(
            name=f"v3_{regime_name}",
            source="v3_lookup",
            prediction=pred,
            uncertainty=_compute_cell_entropy(pred),
            fingerprint={"regime": regime_name},
            prior_weight=2.0,  # v3 gets 2x prior weight
        ))

    # Mixed (all-data) lookup
    lookup = build_feature_lookup(seeds)
    baseline = build_terrain_baseline(seeds)
    pred = predict_feature_lookup(grid, lookup, baseline)
    pred = np.maximum(pred, 0.001)
    pred /= pred.sum(axis=-1, keepdims=True)
    v3_scenarios.append(Scenario(
        name="v3_mixed",
        source="v3_lookup",
        prediction=pred,
        uncertainty=_compute_cell_entropy(pred),
        fingerprint={"regime": "mixed"},
        prior_weight=1.0,
    ))

    return v3_scenarios


def _build_markov_scenario(grid):
    """Build Markov transition matrix scenario."""
    try:
        from markov_predictor import MarkovPredictor
    except ImportError:
        return None

    try:
        mp = MarkovPredictor()
        mp.fit()
        pred = mp.predict(grid)
        pred = np.maximum(pred, 0.001)
        pred /= pred.sum(axis=-1, keepdims=True)
        return Scenario(
            name="markov",
            source="markov",
            prediction=pred,
            uncertainty=_compute_cell_entropy(pred),
            fingerprint={},
            prior_weight=1.0,
        )
    except Exception:
        return None

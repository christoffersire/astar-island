"""Unified leave-one-round-out backtest framework.

Supports map-matched backtesting (filter by similarity to a target map),
multiple stochastic runs for variance estimation, and composable API.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from collections import defaultdict
import numpy as np

from core.types import (
    H, W, NUM_CLASSES, OCEAN, MOUNTAIN, SETTLEMENT, PORT,
    TERRAIN_TO_CLASS, MapAnalysis,
)
from core.scoring import weighted_kl_score
from core.grid import is_dynamic, analyze_map
from components.feature_lookup import load_cache, extract_seeds
from components.regime_detection import classify_round_regime
from strategies.base import Strategy


@dataclass
class BacktestResult:
    strategy_name: str
    per_round: dict            # round_id -> mean score
    per_regime: dict           # regime -> mean score
    overall_mean: float
    worst_fold: float
    per_round_std: dict = field(default_factory=dict)  # round_id -> std (if n_runs > 1)
    n_runs: int = 1
    similar_to: str | None = None  # description of filter used


def make_mock_query_fn(ground_truths: list[np.ndarray],
                       initial_grids: list,
                       seed: int = 42):
    """Create mock query_fn that simulates API queries from per-seed ground truth.

    Args:
        ground_truths: List of (H, W, NUM_CLASSES) arrays, one per seed.
        initial_grids: List of initial grids, one per seed.
        seed: RNG seed.
    """
    rng = np.random.default_rng(seed)
    class_to_terrain = {0: 11, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}
    grids = [np.asarray(g) for g in initial_grids]

    def query_fn(round_id, seed_index, vx, vy, vw, vh):
        gt = ground_truths[seed_index]
        grid = grids[seed_index]
        observed = []
        for dy in range(vh):
            row = []
            y = vy + dy
            for dx in range(vw):
                x = vx + dx
                if y >= H or x >= W:
                    row.append(0)
                    continue
                init = int(grid[y, x])
                if init == OCEAN:
                    row.append(OCEAN)
                elif init == MOUNTAIN:
                    row.append(MOUNTAIN)
                else:
                    cls = rng.choice(NUM_CLASSES, p=gt[y, x])
                    row.append(class_to_terrain[cls])
            observed.append(row)
        return {"grid": observed}

    return query_fn


def make_realistic_query_fn(ground_truths: list[np.ndarray],
                             initial_grids: list,
                             seed: int = 42):
    """Create a competition-realistic mock query_fn.

    Unlike make_mock_query_fn which samples a new random class per cell per
    query, this pre-samples ONE fixed year-50 realization per seed. All
    viewport queries for the same seed return consistent observations from
    this single realization — exactly like the real competition API.

    This is harder than the standard mock because:
    - No noise averaging from repeated queries at the same cell
    - Strategy must work with a single stochastic realization
    """
    rng = np.random.default_rng(seed)
    class_to_terrain = {0: 11, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}
    grids = [np.asarray(g) for g in initial_grids]

    # Pre-sample one fixed year-50 realization per seed
    realizations = []
    for si, gt in enumerate(ground_truths):
        grid = grids[si]
        realization = np.zeros((H, W), dtype=int)
        for y in range(H):
            for x in range(W):
                init = int(grid[y, x])
                if init == OCEAN:
                    realization[y, x] = OCEAN
                elif init == MOUNTAIN:
                    realization[y, x] = MOUNTAIN
                else:
                    cls = rng.choice(NUM_CLASSES, p=gt[y, x])
                    realization[y, x] = class_to_terrain[cls]
        realizations.append(realization)

    def query_fn(round_id, seed_index, vx, vy, vw, vh):
        real = realizations[seed_index]
        observed = []
        for dy in range(vh):
            row = []
            y = vy + dy
            for dx in range(vw):
                x = vx + dx
                if y >= H or x >= W:
                    row.append(0)
                else:
                    row.append(int(real[y, x]))
            observed.append(row)
        return {"grid": observed}

    return query_fn


def backtest_strategy_realistic(
    strategy_cls: type[Strategy],
    cache_path: str = "data/ground_truth/cache.json",
    replay_dir: str = "data/replays",
    n_realizations: int = 10,
    budget: int = 50,
    **strategy_kwargs,
) -> BacktestResult:
    """Realistic LOO backtest with fixed year-50 realizations.

    For each held-out round, runs n_realizations independent trials where
    each trial samples a fresh year-50 state per seed. All queries within
    a trial observe the same fixed state (like the real competition).

    Returns averaged scores across realizations for stability.
    """
    cache = load_cache(cache_path)
    all_seeds = extract_seeds(cache)
    all_round_ids = sorted(set(s["round_id"] for s in all_seeds))

    per_round = {}
    per_round_std = {}
    per_regime = defaultdict(list)

    for held_out_id in all_round_ids:
        train_ids = [rid for rid in all_round_ids if rid != held_out_id]
        test_seeds = [s for s in all_seeds if s["round_id"] == held_out_id]

        run_scores = []
        for run in range(n_realizations):
            strategy = strategy_cls(
                cache_path=cache_path,
                replay_dir=replay_dir,
                train_round_ids=train_ids,
                **strategy_kwargs,
            )

            initial_states = [{"grid": s["initial_grid"]} for s in test_seeds]
            ground_truths = [s["ground_truth"] for s in test_seeds]
            initial_grids = [s["initial_grid"] for s in test_seeds]

            mock_fn = make_realistic_query_fn(
                ground_truths, initial_grids, seed=run * 1000 + 42
            )

            result = strategy.predict(held_out_id, initial_states, mock_fn, budget)

            seed_scores = []
            for i, seed in enumerate(test_seeds):
                gt = seed["ground_truth"]
                pred = result.predictions[i]
                score = weighted_kl_score(gt, pred)
                seed_scores.append(score)
            run_scores.append(float(np.mean(seed_scores)))

        per_round[held_out_id] = float(np.mean(run_scores))
        per_round_std[held_out_id] = float(np.std(run_scores))
        per_regime_key, _ = classify_round_regime(test_seeds)
        per_regime[per_regime_key].append(per_round[held_out_id])

    per_regime_mean = {r: float(np.mean(scores)) for r, scores in per_regime.items()}
    overall_mean = float(np.mean(list(per_round.values()))) if per_round else 0.0
    worst_fold = float(min(per_round.values())) if per_round else 0.0

    return BacktestResult(
        strategy_name=strategy_cls.name if hasattr(strategy_cls, 'name') else strategy_cls.__name__,
        per_round=per_round,
        per_regime=per_regime_mean,
        overall_mean=overall_mean,
        worst_fold=worst_fold,
        per_round_std=per_round_std,
        n_runs=n_realizations,
    )


def compute_round_map_features(seeds_for_round: list) -> dict:
    """Compute map features for a round (from its first seed's initial grid).

    Returns dict with: n_settlements, n_ports, n_coastal, all_isolated.
    """
    grid = np.asarray(seeds_for_round[0]["initial_grid"])
    analysis = analyze_map(grid)
    return {
        "n_settlements": analysis.n_settlements,
        "n_ports": analysis.n_ports,
        "n_coastal": analysis.coastal_settlements,
        "all_isolated": analysis.all_isolated,
    }


def map_similarity(features_a: dict, features_b: dict) -> float:
    """Compute similarity distance between two round map profiles.

    Lower = more similar. Ports are weighted 3x because they strongly
    correlate with regime type.
    """
    return (
        abs(features_a["n_settlements"] - features_b["n_settlements"])
        + 3 * abs(features_a["n_ports"] - features_b["n_ports"])
    )


def filter_similar_rounds(
    all_seeds: list,
    target_features: dict,
    max_distance: float = 15.0,
) -> list[str]:
    """Return round IDs whose map is similar to the target features.

    Args:
        all_seeds: All seeds from ground truth cache.
        target_features: dict with n_settlements, n_ports (at minimum).
        max_distance: Maximum map_similarity distance to include.

    Returns:
        List of round IDs sorted by similarity (most similar first).
    """
    rounds = defaultdict(list)
    for s in all_seeds:
        rounds[s["round_id"]].append(s)

    scored = []
    for rid, rs in rounds.items():
        features = compute_round_map_features(rs)
        dist = map_similarity(target_features, features)
        if dist <= max_distance:
            scored.append((rid, dist))

    scored.sort(key=lambda x: x[1])
    return [rid for rid, _ in scored]


def backtest_strategy(
    strategy_cls: type[Strategy],
    cache_path: str = "data/ground_truth/cache.json",
    replay_dir: str = "data/replays",
    n_folds: int | None = None,
    n_runs: int = 1,
    similar_to: dict | None = None,
    held_out_rounds: list[str] | None = None,
    max_distance: float = 15.0,
    budget: int = 50,
    **strategy_kwargs,
) -> BacktestResult:
    """Leave-one-round-out backtest with optional map-matching.

    Args:
        strategy_cls: Strategy class (not instance) to evaluate.
        cache_path: Path to ground truth cache JSON.
        replay_dir: Path to replay data directory.
        n_folds: Limit to first N rounds (for quick tests).
        n_runs: Stochastic runs per fold for variance estimation.
        similar_to: Map features dict (n_settlements, n_ports, ...) to filter
            rounds by similarity. Only rounds within max_distance are tested.
        held_out_rounds: Explicit list of round IDs to test on.
        max_distance: Max similarity distance when using similar_to.
        budget: Query budget per strategy.predict() call.
        **strategy_kwargs: Extra kwargs passed to strategy constructor.

    Returns:
        BacktestResult with per-round scores and aggregate stats.
    """
    cache = load_cache(cache_path)
    all_seeds = extract_seeds(cache)
    all_round_ids = sorted(set(s["round_id"] for s in all_seeds))

    # Determine which rounds to test on
    if held_out_rounds is not None:
        round_ids = [r for r in all_round_ids if r in held_out_rounds]
    elif similar_to is not None:
        round_ids = filter_similar_rounds(all_seeds, similar_to, max_distance)
    else:
        round_ids = all_round_ids

    if n_folds is not None:
        round_ids = round_ids[:n_folds]

    similar_desc = None
    if similar_to is not None:
        similar_desc = (
            f"n_settl={similar_to.get('n_settlements', '?')}, "
            f"n_ports={similar_to.get('n_ports', '?')}, "
            f"max_dist={max_distance}"
        )

    per_round = {}
    per_round_std = {}
    per_regime = defaultdict(list)

    for held_out_id in round_ids:
        train_ids = [rid for rid in all_round_ids if rid != held_out_id]
        test_seeds = [s for s in all_seeds if s["round_id"] == held_out_id]

        run_scores = []
        for run in range(n_runs):
            strategy = strategy_cls(
                cache_path=cache_path,
                replay_dir=replay_dir,
                train_round_ids=train_ids,
                **strategy_kwargs,
            )

            initial_states = [{"grid": s["initial_grid"]} for s in test_seeds]
            ground_truths = [s["ground_truth"] for s in test_seeds]
            initial_grids = [s["initial_grid"] for s in test_seeds]
            mock_fn = make_mock_query_fn(
                ground_truths, initial_grids, seed=run * 1000 + 42
            )

            result = strategy.predict(held_out_id, initial_states, mock_fn, budget)

            seed_scores = []
            for i, seed in enumerate(test_seeds):
                gt = seed["ground_truth"]
                pred = result.predictions[i]
                score = weighted_kl_score(gt, pred)
                seed_scores.append(score)
            run_scores.append(float(np.mean(seed_scores)))

        per_round[held_out_id] = float(np.mean(run_scores))
        if n_runs > 1:
            per_round_std[held_out_id] = float(np.std(run_scores))

        regime, _ = classify_round_regime(test_seeds)
        per_regime[regime].append(per_round[held_out_id])

    per_regime_mean = {r: float(np.mean(scores)) for r, scores in per_regime.items()}
    overall_mean = float(np.mean(list(per_round.values()))) if per_round else 0.0
    worst_fold = float(min(per_round.values())) if per_round else 0.0

    return BacktestResult(
        strategy_name=strategy_cls.name if hasattr(strategy_cls, 'name') else strategy_cls.__name__,
        per_round=per_round,
        per_regime=per_regime_mean,
        overall_mean=overall_mean,
        worst_fold=worst_fold,
        per_round_std=per_round_std,
        n_runs=n_runs,
        similar_to=similar_desc,
    )

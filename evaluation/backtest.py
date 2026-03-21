"""Unified leave-one-round-out backtest framework."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from core.types import H, W, NUM_CLASSES, OCEAN, MOUNTAIN, TERRAIN_TO_CLASS
from core.scoring import weighted_kl_score
from core.grid import is_dynamic
from components.feature_lookup import load_cache, extract_seeds
from components.regime_detection import classify_round_regime
from strategies.base import Strategy


@dataclass
class BacktestResult:
    strategy_name: str
    per_round: dict
    per_regime: dict
    overall_mean: float
    worst_fold: float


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


def backtest_strategy(strategy_cls: type[Strategy],
                      cache_path: str = "data/ground_truth/cache.json",
                      replay_dir: str = "data/replays",
                      n_folds: int | None = None,
                      **strategy_kwargs) -> BacktestResult:
    """Leave-one-round-out backtest. Accepts strategy CLASS, not instance."""
    cache = load_cache(cache_path)
    all_seeds = extract_seeds(cache)
    round_ids = sorted(set(s["round_id"] for s in all_seeds))

    if n_folds is not None:
        round_ids = round_ids[:n_folds]

    per_round = {}
    per_regime = {}

    for held_out_id in round_ids:
        train_ids = [rid for rid in round_ids if rid != held_out_id]
        test_seeds = [s for s in all_seeds if s["round_id"] == held_out_id]

        strategy = strategy_cls(
            cache_path=cache_path,
            replay_dir=replay_dir,
            train_round_ids=train_ids,
            **strategy_kwargs,
        )

        initial_states = [{"grid": s["initial_grid"]} for s in test_seeds]
        ground_truths = [s["ground_truth"] for s in test_seeds]
        initial_grids = [s["initial_grid"] for s in test_seeds]
        mock_fn = make_mock_query_fn(ground_truths, initial_grids, seed=42)

        result = strategy.predict(held_out_id, initial_states, mock_fn, 50)

        seed_scores = []
        for i, seed in enumerate(test_seeds):
            gt = seed["ground_truth"]
            pred = result.predictions[i]
            score = weighted_kl_score(gt, pred)
            seed_scores.append(score)

        round_score = float(np.mean(seed_scores))
        per_round[held_out_id] = round_score

        regime, _ = classify_round_regime(test_seeds)
        if regime not in per_regime:
            per_regime[regime] = []
        per_regime[regime].append(round_score)

    per_regime_mean = {r: float(np.mean(scores)) for r, scores in per_regime.items()}
    overall_mean = float(np.mean(list(per_round.values()))) if per_round else 0.0
    worst_fold = float(min(per_round.values())) if per_round else 0.0

    return BacktestResult(
        strategy_name=strategy_cls.name if hasattr(strategy_cls, 'name') else strategy_cls.__name__,
        per_round=per_round,
        per_regime=per_regime_mean,
        overall_mean=overall_mean,
        worst_fold=worst_fold,
    )

"""Collect per-strategy prediction tensors from leave-one-round-out backtest."""
from __future__ import annotations

import os
import json
import numpy as np
from collections import defaultdict

from core.types import H, W, NUM_CLASSES
from components.feature_lookup import load_cache, extract_seeds
from components.regime_detection import classify_round_regime
from evaluation.backtest import make_mock_query_fn
from strategies.base import Strategy


def collect_strategy_predictions(
    strategy_cls: type[Strategy],
    cache_path: str = "data/ground_truth/cache.json",
    replay_dir: str = "data/replays",
    output_dir: str = "data/results/backtest/predictions",
    n_folds: int | None = None,
    n_runs: int = 1,
    budget: int = 50,
) -> dict:
    """Run leave-one-round-out backtest, save prediction tensors as .npy.

    Returns metadata dict: round_id -> seed_index -> {prediction_path, ...}
    """
    cache = load_cache(cache_path)
    all_seeds = extract_seeds(cache)
    all_round_ids = sorted(set(s["round_id"] for s in all_seeds))

    if n_folds is not None:
        all_round_ids = all_round_ids[:n_folds]

    strategy_name = strategy_cls.name if hasattr(strategy_cls, "name") else strategy_cls.__name__
    strategy_dir = os.path.join(output_dir, strategy_name)
    os.makedirs(strategy_dir, exist_ok=True)

    meta = {}

    for held_out_id in all_round_ids:
        train_ids = [r for r in sorted(set(s["round_id"] for s in all_seeds)) if r != held_out_id]
        test_seeds = [s for s in all_seeds if s["round_id"] == held_out_id]

        initial_states = [{"grid": s["initial_grid"]} for s in test_seeds]
        ground_truths = [np.array(s["ground_truth"]) for s in test_seeds]
        initial_grids = [s["initial_grid"] for s in test_seeds]

        avg_preds = [np.zeros((H, W, NUM_CLASSES)) for _ in test_seeds]

        for run in range(n_runs):
            mock_fn = make_mock_query_fn(ground_truths, initial_grids, seed=run * 1000 + 42)
            strategy = strategy_cls(
                cache_path=cache_path,
                replay_dir=replay_dir,
                train_round_ids=train_ids,
            )
            result = strategy.predict(held_out_id, initial_states, mock_fn, budget)
            for i, pred in enumerate(result.predictions):
                avg_preds[i] += np.array(pred)

        round_meta = {}
        for i in range(len(test_seeds)):
            avg_preds[i] /= n_runs
            avg_preds[i] = np.maximum(avg_preds[i], 1e-10)
            avg_preds[i] /= avg_preds[i].sum(axis=-1, keepdims=True)

            pred_path = os.path.join(strategy_dir, f"{held_out_id}_seed_{i}.npy")
            np.save(pred_path, avg_preds[i])

            gt_dir = os.path.join(output_dir, "_ground_truth")
            os.makedirs(gt_dir, exist_ok=True)
            gt_path = os.path.join(gt_dir, f"{held_out_id}_seed_{i}.npy")
            if not os.path.exists(gt_path):
                np.save(gt_path, ground_truths[i])

            round_meta[i] = {
                "prediction_path": pred_path,
                "ground_truth_path": gt_path,
            }

        meta[held_out_id] = round_meta

    meta_path = os.path.join(strategy_dir, "metadata.json")
    serializable = {
        rid: {str(k): v for k, v in seeds.items()}
        for rid, seeds in meta.items()
    }
    with open(meta_path, "w") as f:
        json.dump(serializable, f, indent=2)

    return meta


def load_collected_predictions(
    predictions_dir: str,
    cache_path: str = "data/ground_truth/cache.json",
) -> dict:
    """Load all collected prediction tensors and ground truths.

    Returns:
        data[round_id] = {
            "ground_truths": [np.ndarray per seed],
            "initial_grids": [list per seed],
            "predictions": {strategy_name: [np.ndarray per seed]},
            "survival_rate": float,
        }
    """
    cache = load_cache(cache_path)
    all_seeds = extract_seeds(cache)

    rounds = defaultdict(list)
    for s in all_seeds:
        rounds[s["round_id"]].append(s)

    strategy_dirs = [
        d for d in os.listdir(predictions_dir)
        if os.path.isdir(os.path.join(predictions_dir, d)) and d != "_ground_truth"
    ]

    data = {}
    for round_id, round_seeds in rounds.items():
        _, survival_rate = classify_round_regime(round_seeds)
        ground_truths = [np.array(s["ground_truth"]) for s in round_seeds]
        initial_grids = [s["initial_grid"] for s in round_seeds]

        predictions = {}
        for strat_name in strategy_dirs:
            strat_preds = []
            all_found = True
            for i in range(len(round_seeds)):
                path = os.path.join(predictions_dir, strat_name, f"{round_id}_seed_{i}.npy")
                if os.path.exists(path):
                    strat_preds.append(np.load(path))
                else:
                    all_found = False
                    break
            if all_found and strat_preds:
                predictions[strat_name] = strat_preds

        if predictions:
            data[round_id] = {
                "ground_truths": ground_truths,
                "initial_grids": initial_grids,
                "predictions": predictions,
                "survival_rate": survival_rate,
            }

    return data

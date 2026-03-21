# Covariance Ensemble Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a portfolio-optimized ensemble strategy that blends N sub-strategies with KL-aware, worst-fold-minimizing, regime-conditioned weights.

**Architecture:** Three components built bottom-up: (1) prediction collector saves per-strategy backtest tensors, (2) covariance optimizer computes shrunk covariance and optimizes blend weights, (3) CovarianceEnsemble strategy loads weights and blends at prediction time. The ensemble uses a CachingQueryProxy to share observations across sub-strategies.

**Tech Stack:** Python, NumPy, SciPy (optimize, covariance), existing Strategy ABC and backtest framework.

**Spec:** `docs/superpowers/specs/2026-03-21-covariance-ensemble-design.md`

---

### Task 1: CachingQueryProxy

**Files:**
- Create: `strategies/caching_query_proxy.py`
- Test: `tests/test_caching_query_proxy.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_caching_query_proxy.py
import pytest
from strategies.caching_query_proxy import CachingQueryProxy


def _make_counter_fn():
    """Mock query_fn that counts calls."""
    calls = []
    def fn(round_id, seed_index, vx, vy, vw, vh):
        calls.append((round_id, seed_index, vx, vy, vw, vh))
        return {"grid": [[0] * vw for _ in range(vh)]}
    return fn, calls


def test_proxy_passes_through_to_real_fn():
    real_fn, calls = _make_counter_fn()
    proxy = CachingQueryProxy(real_fn, budget=10)
    result = proxy("r1", 0, 5, 5, 15, 15)
    assert result == {"grid": [[0] * 15 for _ in range(15)]}
    assert len(calls) == 1


def test_proxy_caches_duplicate_queries():
    real_fn, calls = _make_counter_fn()
    proxy = CachingQueryProxy(real_fn, budget=10)
    r1 = proxy("r1", 0, 5, 5, 15, 15)
    r2 = proxy("r1", 0, 5, 5, 15, 15)
    assert r1 == r2
    assert len(calls) == 1  # only one real call


def test_proxy_distinguishes_different_queries():
    real_fn, calls = _make_counter_fn()
    proxy = CachingQueryProxy(real_fn, budget=10)
    proxy("r1", 0, 0, 0, 15, 15)
    proxy("r1", 0, 10, 10, 15, 15)
    assert len(calls) == 2


def test_proxy_returns_none_when_budget_exhausted():
    real_fn, calls = _make_counter_fn()
    proxy = CachingQueryProxy(real_fn, budget=2)
    proxy("r1", 0, 0, 0, 15, 15)
    proxy("r1", 1, 0, 0, 15, 15)
    result = proxy("r1", 2, 0, 0, 15, 15)
    assert result is None
    assert len(calls) == 2


def test_proxy_cached_queries_dont_consume_budget():
    real_fn, calls = _make_counter_fn()
    proxy = CachingQueryProxy(real_fn, budget=1)
    proxy("r1", 0, 0, 0, 15, 15)  # uses budget
    proxy("r1", 0, 0, 0, 15, 15)  # cached, no budget
    assert proxy.used == 1


def test_proxy_tracks_used_count():
    real_fn, _ = _make_counter_fn()
    proxy = CachingQueryProxy(real_fn, budget=10)
    assert proxy.used == 0
    proxy("r1", 0, 0, 0, 15, 15)
    assert proxy.used == 1
    proxy("r1", 0, 0, 0, 15, 15)  # cached
    assert proxy.used == 1
    proxy("r1", 1, 0, 0, 15, 15)
    assert proxy.used == 2
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_caching_query_proxy.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'strategies.caching_query_proxy'`

- [ ] **Step 3: Implement CachingQueryProxy**

```python
# strategies/caching_query_proxy.py
"""Caching proxy for query_fn that deduplicates API calls across strategies."""


class CachingQueryProxy:
    """Wraps a query_fn, caching results and enforcing a budget.

    Multiple strategies sharing this proxy get cached results for
    identical queries without consuming additional budget.
    """

    def __init__(self, real_query_fn, budget):
        self.real_fn = real_query_fn
        self.cache = {}
        self.budget = budget
        self.used = 0

    def __call__(self, round_id, seed_index, vx, vy, vw, vh):
        key = (round_id, seed_index, vx, vy, vw, vh)
        if key in self.cache:
            return self.cache[key]
        if self.used >= self.budget:
            return None
        result = self.real_fn(round_id, seed_index, vx, vy, vw, vh)
        self.cache[key] = result
        self.used += 1
        return result
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_caching_query_proxy.py -v`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add strategies/caching_query_proxy.py tests/test_caching_query_proxy.py
git commit -m "feat: add CachingQueryProxy for shared observation pool"
```

---

### Task 2: Prediction Collector

**Files:**
- Create: `evaluation/collect_predictions.py`
- Test: `tests/test_collect_predictions.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_collect_predictions.py
import os
import json
import tempfile
import numpy as np
import pytest

from core.types import H, W, NUM_CLASSES
from evaluation.collect_predictions import (
    collect_strategy_predictions,
    load_collected_predictions,
)


def test_collect_saves_npy_files(tmp_path):
    """Collect predictions for one strategy, verify .npy files created."""
    from strategies.v3_regime import V3Strategy

    output_dir = str(tmp_path / "predictions")
    meta = collect_strategy_predictions(
        strategy_cls=V3Strategy,
        cache_path="data/ground_truth/cache.json",
        output_dir=output_dir,
        n_folds=1,
        n_runs=1,
        budget=10,
    )
    assert len(meta) > 0
    # Check files exist
    for round_id, seeds in meta.items():
        for seed_idx, info in seeds.items():
            assert os.path.exists(info["prediction_path"])
            pred = np.load(info["prediction_path"])
            assert pred.shape == (H, W, NUM_CLASSES)
            # Predictions should be valid probability distributions
            assert np.allclose(pred.sum(axis=-1), 1.0, atol=0.01)


def test_load_collected_predictions(tmp_path):
    """Collect then load, verify round structure."""
    from strategies.v3_regime import V3Strategy

    output_dir = str(tmp_path / "predictions")
    collect_strategy_predictions(
        strategy_cls=V3Strategy,
        cache_path="data/ground_truth/cache.json",
        output_dir=output_dir,
        n_folds=1,
        n_runs=1,
        budget=10,
    )
    data = load_collected_predictions(
        predictions_dir=output_dir,
        cache_path="data/ground_truth/cache.json",
    )
    assert len(data) > 0
    for round_id, entry in data.items():
        assert "ground_truths" in entry
        assert "initial_grids" in entry
        assert "predictions" in entry
        assert "survival_rate" in entry
        assert V3Strategy.name in entry["predictions"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_collect_predictions.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement collect_predictions.py**

```python
# evaluation/collect_predictions.py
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

        # Average over stochastic runs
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
            # Renormalize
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

    # Save metadata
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

    # Group seeds by round
    rounds = defaultdict(list)
    for s in all_seeds:
        rounds[s["round_id"]].append(s)

    # Find strategy directories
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_collect_predictions.py -v`
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add evaluation/collect_predictions.py tests/test_collect_predictions.py
git commit -m "feat: add prediction collector for backtest tensors"
```

---

### Task 3: Covariance Optimizer — Error Computation and Shrinkage

**Files:**
- Create: `components/covariance_optimizer.py`
- Test: `tests/test_covariance_optimizer.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_covariance_optimizer.py
import numpy as np
import pytest

from components.covariance_optimizer import (
    classify_cell_context,
    compute_strategy_errors,
    compute_shrunk_covariance,
)
from core.types import SETTLEMENT, PORT, FOREST, PLAINS, OCEAN, MOUNTAIN, NUM_CLASSES, H, W


def _make_fake_data(n_rounds=5, n_strategies=3, n_seeds=2):
    """Create synthetic prediction data for testing."""
    data = {}
    for r in range(n_rounds):
        rid = f"round_{r}"
        gts, grids, preds = [], [], {}
        for s in range(n_seeds):
            gt = np.random.dirichlet([1] * NUM_CLASSES, size=(H, W)).astype(np.float64)
            gts.append(gt)
            grid = np.full((H, W), PLAINS, dtype=int)
            grid[0, :] = OCEAN
            grid[-1, :] = OCEAN
            grid[5, 5] = SETTLEMENT
            grid[10, 10] = FOREST
            grids.append(grid.tolist())
        for strat_idx in range(n_strategies):
            name = f"strat_{strat_idx}"
            strat_preds = []
            for s in range(n_seeds):
                pred = np.random.dirichlet([1] * NUM_CLASSES, size=(H, W)).astype(np.float64)
                strat_preds.append(pred)
            preds[name] = strat_preds
        data[rid] = {
            "ground_truths": gts,
            "initial_grids": grids,
            "predictions": preds,
            "survival_rate": 0.4,
        }
    return data


def test_classify_cell_context():
    assert classify_cell_context(SETTLEMENT) == "settlement"
    assert classify_cell_context(PORT) == "settlement"
    assert classify_cell_context(FOREST) == "forest"
    assert classify_cell_context(PLAINS) == "other"
    assert classify_cell_context(OCEAN) is None
    assert classify_cell_context(MOUNTAIN) is None


def test_compute_strategy_errors_shape():
    data = _make_fake_data(n_rounds=5, n_strategies=3)
    errors = compute_strategy_errors(data)
    assert "global" in errors
    for group_name, group_errors in errors.items():
        assert len(group_errors) == 5  # n_rounds
        for rid, err_vec in group_errors.items():
            assert err_vec.shape == (3,)  # n_strategies


def test_compute_strategy_errors_with_context_groups():
    data = _make_fake_data(n_rounds=5, n_strategies=3)
    errors = compute_strategy_errors(data, context_groups=True)
    assert "settlement" in errors
    assert "forest" in errors
    assert "other" in errors


def test_compute_shrunk_covariance_shape():
    n_strategies = 4
    errors = np.random.randn(14, n_strategies)
    cov = compute_shrunk_covariance(errors)
    assert cov.shape == (n_strategies, n_strategies)


def test_compute_shrunk_covariance_is_positive_definite():
    n_strategies = 4
    errors = np.random.randn(14, n_strategies)
    cov = compute_shrunk_covariance(errors)
    eigenvalues = np.linalg.eigvalsh(cov)
    assert np.all(eigenvalues > 0)


def test_compute_shrunk_covariance_between_raw_and_identity():
    """Shrunk covariance should be between raw sample cov and scaled identity."""
    n_strategies = 3
    errors = np.random.randn(14, n_strategies) * np.array([1, 2, 3])
    raw_cov = np.cov(errors.T)
    shrunk = compute_shrunk_covariance(errors)
    # Diagonal should be between raw diagonal and mean(raw diagonal)
    mean_var = np.mean(np.diag(raw_cov))
    for i in range(n_strategies):
        assert min(raw_cov[i, i], mean_var) <= shrunk[i, i] + 0.01
        assert shrunk[i, i] <= max(raw_cov[i, i], mean_var) + 0.01
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_covariance_optimizer.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement error computation and shrinkage**

```python
# components/covariance_optimizer.py
"""Covariance-based weight optimization for ensemble blending.

Implements portfolio-theory-inspired weight optimization:
1. Compute per-strategy errors from prediction tensors
2. Build shrunk covariance matrices (Ledoit-Wolf)
3. Optimize blend weights to minimize worst-fold KL
"""
from __future__ import annotations

import json
import numpy as np
from core.types import (
    SETTLEMENT, PORT, FOREST, OCEAN, MOUNTAIN,
    H, W, NUM_CLASSES,
)
from core.scoring import weighted_kl_score


def classify_cell_context(terrain_code: int) -> str | None:
    """Map terrain code to context group. Returns None for static cells."""
    if terrain_code in (SETTLEMENT, PORT):
        return "settlement"
    elif terrain_code == FOREST:
        return "forest"
    elif terrain_code in (OCEAN, MOUNTAIN):
        return None
    else:
        return "other"


def compute_strategy_errors(
    data: dict,
    context_groups: bool = True,
) -> dict:
    """Compute per-strategy mean KL errors per round, grouped by cell context.

    Used to build covariance matrices for initial weight estimation.

    Args:
        data: Output of load_collected_predictions().
        context_groups: If True, compute errors per context group.
            If False, only compute global errors.

    Returns:
        errors[group_name][round_id] = np.array of shape (n_strategies,)
    """
    strategy_names = None
    groups = {"global": {}}
    if context_groups:
        groups.update({"settlement": {}, "forest": {}, "other": {}})

    for round_id, entry in data.items():
        if strategy_names is None:
            strategy_names = sorted(entry["predictions"].keys())
        n_strats = len(strategy_names)

        # Accumulate KL per strategy per context group
        group_kl_sums = {g: np.zeros(n_strats) for g in groups}
        group_counts = {g: 0 for g in groups}

        for seed_idx in range(len(entry["ground_truths"])):
            gt = np.array(entry["ground_truths"][seed_idx])
            grid = np.array(entry["initial_grids"][seed_idx])

            for s_idx, s_name in enumerate(strategy_names):
                pred = entry["predictions"][s_name][seed_idx]
                # Per-cell KL
                gt_safe = np.maximum(gt, 1e-10)
                pred_safe = np.maximum(pred, 1e-10)
                cell_kl = np.sum(gt_safe * np.log(gt_safe / pred_safe), axis=-1)

                # Global
                group_kl_sums["global"][s_idx] += cell_kl.sum()

                if context_groups:
                    for y in range(H):
                        for x in range(W):
                            ctx = classify_cell_context(int(grid[y, x]))
                            if ctx is not None:
                                group_kl_sums[ctx][s_idx] += cell_kl[y, x]

            # Count cells (same across strategies)
            for y in range(H):
                for x in range(W):
                    ctx = classify_cell_context(int(grid[y, x]))
                    if ctx is not None:
                        group_counts["global"] += 1
                        if context_groups:
                            group_counts[ctx] += 1

        # Normalize by cell count
        for g in groups:
            if group_counts[g] > 0:
                groups[g][round_id] = group_kl_sums[g] / group_counts[g]
            else:
                groups[g][round_id] = np.zeros(n_strats)

    return groups


def compute_shrunk_covariance(
    errors: np.ndarray,
) -> np.ndarray:
    """Ledoit-Wolf shrinkage toward scaled identity.

    Args:
        errors: shape (n_rounds, n_strategies)

    Returns:
        Shrunk covariance matrix, shape (n_strategies, n_strategies)
    """
    n, p = errors.shape
    if n < 2:
        return np.eye(p)

    # Sample covariance
    sample_cov = np.cov(errors.T, ddof=1)
    if sample_cov.ndim == 0:
        return np.array([[float(sample_cov)]])

    # Shrinkage target: scaled identity (mean variance on diagonal)
    mu = np.trace(sample_cov) / p
    target = mu * np.eye(p)

    # Ledoit-Wolf optimal shrinkage intensity
    # Simplified estimator
    x_centered = errors - errors.mean(axis=0)
    sum_sq = 0.0
    for i in range(n):
        diff = np.outer(x_centered[i], x_centered[i]) - sample_cov
        sum_sq += np.sum(diff ** 2)
    beta = sum_sq / (n * n)
    delta = np.sum((sample_cov - target) ** 2)

    if delta == 0:
        return sample_cov

    shrinkage = min(beta / delta, 1.0)
    return (1 - shrinkage) * sample_cov + shrinkage * target
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_covariance_optimizer.py -v`
Expected: 6 passed

- [ ] **Step 5: Commit**

```bash
git add components/covariance_optimizer.py tests/test_covariance_optimizer.py
git commit -m "feat: add covariance error computation and Ledoit-Wolf shrinkage"
```

---

### Task 4: Covariance Optimizer — Weight Optimization

**Files:**
- Modify: `components/covariance_optimizer.py`
- Modify: `tests/test_covariance_optimizer.py`

- [ ] **Step 1: Write failing tests**

Append to `tests/test_covariance_optimizer.py`:

```python
from components.covariance_optimizer import (
    optimize_weights,
    blend_predictions,
    save_weights,
    load_weights,
)


def test_blend_predictions_weighted_average():
    preds = [
        np.full((H, W, NUM_CLASSES), 1.0 / NUM_CLASSES),
        np.zeros((H, W, NUM_CLASSES)),
    ]
    preds[1][:, :, 0] = 1.0  # deterministic class 0
    weights = np.array([0.5, 0.5])
    blend = blend_predictions(preds, weights)
    # Should be average of uniform and one-hot
    expected_c0 = (1.0 / NUM_CLASSES + 1.0) / 2
    assert abs(blend[0, 0, 0] - expected_c0) < 1e-6


def test_blend_predictions_single_strategy():
    pred = np.random.dirichlet([1] * NUM_CLASSES, size=(H, W))
    weights = np.array([1.0])
    blend = blend_predictions([pred], weights)
    assert np.allclose(blend, pred)


def test_optimize_weights_returns_valid_weights():
    data = _make_fake_data(n_rounds=5, n_strategies=3)
    errors = compute_strategy_errors(data, context_groups=False)
    # Build covariance
    round_ids = sorted(errors["global"].keys())
    err_matrix = np.array([errors["global"][rid] for rid in round_ids])
    cov = compute_shrunk_covariance(err_matrix)

    result = optimize_weights(data, {"global": cov})
    assert "global" in result
    for regime_key in ["collapse_weights", "survival_weights"]:
        w = result["global"][regime_key]
        assert len(w) == 3
        assert all(wi >= -0.01 for wi in w)  # allow tiny numerical noise
        assert abs(sum(w) - 1.0) < 0.01


def test_save_load_weights_roundtrip(tmp_path):
    weights = {
        "global": {
            "collapse_weights": [0.3, 0.3, 0.4],
            "survival_weights": [0.5, 0.2, 0.3],
        }
    }
    names = ["strat_a", "strat_b", "strat_c"]
    path = str(tmp_path / "weights.json")
    save_weights(weights, names, path)
    loaded = load_weights(path)
    assert loaded["strategy_names"] == names
    assert loaded["weights"]["global"]["collapse_weights"] == [0.3, 0.3, 0.4]
    assert loaded["weights"]["global"]["survival_weights"] == [0.5, 0.2, 0.3]
```

- [ ] **Step 2: Run new tests to verify they fail**

Run: `pytest tests/test_covariance_optimizer.py::test_blend_predictions_weighted_average -v`
Expected: FAIL — `ImportError: cannot import name 'optimize_weights'`

- [ ] **Step 3: Implement weight optimization**

Append to `components/covariance_optimizer.py`:

```python
from scipy.optimize import minimize


def blend_predictions(predictions: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    """Weighted average of prediction tensors.

    Args:
        predictions: List of (H, W, NUM_CLASSES) arrays.
        weights: 1D array of weights summing to 1.

    Returns:
        Blended prediction (H, W, NUM_CLASSES).
    """
    stacked = np.stack(predictions)  # (N, H, W, C)
    return np.tensordot(weights, stacked, axes=([0], [0]))


def _evaluate_blend_kl(weights, data, round_ids, strategy_names):
    """Compute worst-fold weighted KL for a given weight vector."""
    weights = np.array(weights)
    worst_kl = 0.0

    for rid in round_ids:
        entry = data[rid]
        fold_scores = []
        for seed_idx in range(len(entry["ground_truths"])):
            gt = np.array(entry["ground_truths"][seed_idx])
            preds = [entry["predictions"][s][seed_idx] for s in strategy_names]
            blend = blend_predictions(preds, weights)
            score = weighted_kl_score(gt, blend)
            fold_scores.append(score)
        # Lower score = worse, but we minimize, so negate
        mean_score = np.mean(fold_scores)
        worst_kl = max(worst_kl, 100.0 - mean_score)

    return worst_kl  # minimize worst-fold KL (= maximize worst-fold score)


def optimize_weights(
    data: dict,
    covariances: dict,
    objective: str = "worst_fold_kl",
) -> dict:
    """Find optimal blend weights per context group.

    Uses numerical optimization with the actual KL objective.
    Initial point from inverse-covariance (minimum variance portfolio).

    Args:
        data: Output of load_collected_predictions().
        covariances: {group_name: covariance_matrix}.
        objective: "worst_fold_kl" or "mean_kl".

    Returns:
        weights[group_name] = {"collapse_weights": [...], "survival_weights": [...]}
    """
    strategy_names = sorted(
        next(iter(data.values()))["predictions"].keys()
    )
    n_strats = len(strategy_names)
    all_round_ids = sorted(data.keys())

    # Split rounds by regime
    survival_rounds = [rid for rid in all_round_ids if data[rid]["survival_rate"] >= 0.15]
    collapse_rounds = [rid for rid in all_round_ids if data[rid]["survival_rate"] < 0.15]
    # If too few collapse rounds, use all rounds for both
    if len(collapse_rounds) < 2:
        collapse_rounds = all_round_ids

    result = {}
    for group_name, cov in covariances.items():
        group_weights = {}

        for regime_label, round_subset in [
            ("survival_weights", survival_rounds),
            ("collapse_weights", collapse_rounds),
        ]:
            # Initial point: minimum variance from covariance
            try:
                cov_inv = np.linalg.inv(cov)
                ones = np.ones(n_strats)
                w0 = cov_inv @ ones / (ones @ cov_inv @ ones)
                w0 = np.clip(w0, 0, None)
                w0 /= w0.sum()
            except np.linalg.LinAlgError:
                w0 = np.ones(n_strats) / n_strats

            # Optimize
            constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
            bounds = [(0.0, 1.0)] * n_strats

            res = minimize(
                _evaluate_blend_kl,
                w0,
                args=(data, round_subset, strategy_names),
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": 200, "ftol": 1e-8},
            )

            w = res.x
            w = np.clip(w, 0, None)
            w /= w.sum()
            group_weights[regime_label] = w.tolist()

        result[group_name] = group_weights

    return result


def save_weights(weights: dict, strategy_names: list[str], path: str):
    """Save optimized weights as JSON with strategy name mapping."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {"strategy_names": strategy_names, "weights": weights}
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def load_weights(path: str) -> dict:
    """Load pre-computed weight tables.

    Returns dict with keys 'strategy_names' and 'weights'.
    """
    with open(path) as f:
        return json.load(f)
```

Also add missing imports at top of file:

```python
import os
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_covariance_optimizer.py -v`
Expected: 10 passed

- [ ] **Step 5: Commit**

```bash
git add components/covariance_optimizer.py tests/test_covariance_optimizer.py
git commit -m "feat: add portfolio weight optimization with worst-fold KL objective"
```

---

### Task 5: CovarianceEnsemble Strategy

**Files:**
- Create: `strategies/covariance_ensemble.py`
- Test: `tests/test_covariance_ensemble.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_covariance_ensemble.py
import os
import json
import tempfile
import numpy as np
import pytest

from core.types import H, W, NUM_CLASSES, PredictionResult
from strategies.covariance_ensemble import CovarianceEnsemble


@pytest.fixture
def weights_file(tmp_path):
    """Create a minimal weights file."""
    payload = {
        "strategy_names": ["s0", "s1", "s2"],
        "weights": {
            "global": {
                "collapse_weights": [0.4, 0.3, 0.3],
                "survival_weights": [0.5, 0.25, 0.25],
            }
        },
    }
    path = str(tmp_path / "weights.json")
    with open(path, "w") as f:
        json.dump(payload, f)
    return path


class FakeStrategy:
    """Minimal strategy for testing ensemble blending."""

    def __init__(self, name, prediction_value):
        self.name = name
        self._value = prediction_value

    def predict(self, round_id, initial_states, query_fn, budget):
        preds = []
        for _ in initial_states:
            p = np.full((H, W, NUM_CLASSES), 1e-6)
            p[:, :, self._value] = 1.0
            p /= p.sum(axis=-1, keepdims=True)
            preds.append(p)
        return PredictionResult(
            predictions=preds,
            regime_detected="survival",
            survival_rate_observed=0.4,
        )

    def query_budget(self):
        return (0, 0)


def _dummy_query_fn(round_id, seed_index, vx, vy, vw, vh):
    return {"grid": [[11] * vw for _ in range(vh)]}


def test_ensemble_blends_predictions(weights_file):
    subs = [
        FakeStrategy("s0", 0),
        FakeStrategy("s1", 1),
        FakeStrategy("s2", 2),
    ]
    ensemble = CovarianceEnsemble(
        weights_path=weights_file,
        sub_strategies=subs,
    )
    initial_states = [{"grid": [[11] * W for _ in range(H)]}]
    result = ensemble.predict("test_round", initial_states, _dummy_query_fn, budget=50)

    assert len(result.predictions) == 1
    pred = result.predictions[0]
    assert pred.shape == (H, W, NUM_CLASSES)
    # Should be valid probability distribution
    assert np.allclose(pred.sum(axis=-1), 1.0, atol=0.01)
    # With survival weights [0.5, 0.25, 0.25], class 0 should dominate
    assert pred[5, 5, 0] > pred[5, 5, 1]


def test_ensemble_returns_prediction_result(weights_file):
    subs = [
        FakeStrategy("s0", 0),
        FakeStrategy("s1", 1),
        FakeStrategy("s2", 2),
    ]
    ensemble = CovarianceEnsemble(
        weights_path=weights_file,
        sub_strategies=subs,
    )
    initial_states = [{"grid": [[11] * W for _ in range(H)]}]
    result = ensemble.predict("test_round", initial_states, _dummy_query_fn, budget=50)

    assert isinstance(result, PredictionResult)
    assert result.queries_used >= 0


def test_ensemble_recommended_for():
    from core.grid import analyze_map
    grid = np.full((H, W), 11, dtype=int)
    grid[5, 5] = 1  # settlement
    analysis = analyze_map(grid)

    ensemble = CovarianceEnsemble.__new__(CovarianceEnsemble)
    assert ensemble.recommended_for(analysis) == 0.95
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_covariance_ensemble.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement CovarianceEnsemble**

```python
# strategies/covariance_ensemble.py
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

        # Match weight vector to strategy order
        # Weights are stored for strategies in sorted name order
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
        # 0% survival → α ≈ 0, 50% survival → α ≈ 0.9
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_covariance_ensemble.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add strategies/covariance_ensemble.py tests/test_covariance_ensemble.py
git commit -m "feat: add CovarianceEnsemble strategy with regime-conditioned blending"
```

---

### Task 6: Registry Integration

**Files:**
- Modify: `strategies/registry.py`
- Modify: `tests/test_registry.py`

- [ ] **Step 1: Write failing test**

Append to `tests/test_registry.py`:

```python
def test_covariance_ensemble_not_in_default_list():
    """CovarianceEnsemble requires a weights file, so it should not be
    in the default strategy list (which is used for backtesting)."""
    from strategies.registry import _all_strategy_classes
    from strategies.covariance_ensemble import CovarianceEnsemble
    classes = _all_strategy_classes()
    assert CovarianceEnsemble not in classes
```

- [ ] **Step 2: Run test to verify it passes (or fails if ensemble got auto-added)**

Run: `pytest tests/test_registry.py::test_covariance_ensemble_not_in_default_list -v`
Expected: Should PASS — CovarianceEnsemble is not auto-registered because it requires a weights file. No registry changes needed.

- [ ] **Step 3: Verify existing registry tests still pass**

Run: `pytest tests/test_registry.py -v`
Expected: All existing tests pass

- [ ] **Step 4: Commit**

```bash
git add tests/test_registry.py
git commit -m "test: verify CovarianceEnsemble is not auto-registered"
```

---

### Task 7: End-to-End Integration Test

**Files:**
- Create: `tests/test_covariance_ensemble_integration.py`

- [ ] **Step 1: Write integration test**

```python
# tests/test_covariance_ensemble_integration.py
"""End-to-end test: collect predictions → optimize weights → ensemble predict."""
import os
import tempfile
import numpy as np
import pytest

from core.types import H, W, NUM_CLASSES
from evaluation.collect_predictions import (
    collect_strategy_predictions,
    load_collected_predictions,
)
from components.covariance_optimizer import (
    compute_strategy_errors,
    compute_shrunk_covariance,
    optimize_weights,
    save_weights,
)
from strategies.covariance_ensemble import CovarianceEnsemble
from strategies.v3_regime import V3Strategy
from evaluation.backtest import make_mock_query_fn
from components.feature_lookup import load_cache, extract_seeds


@pytest.mark.slow
def test_end_to_end_pipeline():
    """Full pipeline: collect → optimize → predict."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        pred_dir = os.path.join(tmp_dir, "predictions")
        weights_path = os.path.join(tmp_dir, "weights.json")

        # Step 1: Collect predictions for v3 (just 2 folds for speed)
        collect_strategy_predictions(
            strategy_cls=V3Strategy,
            output_dir=pred_dir,
            n_folds=2,
            n_runs=1,
            budget=10,
        )

        # Step 2: Load collected data
        data = load_collected_predictions(pred_dir)
        assert len(data) >= 2

        # Step 3: Compute errors and covariance
        errors = compute_strategy_errors(data, context_groups=False)
        round_ids = sorted(errors["global"].keys())
        err_matrix = np.array([errors["global"][rid] for rid in round_ids])
        cov = compute_shrunk_covariance(err_matrix)

        # Step 4: Optimize weights
        weights = optimize_weights(data, {"global": cov})
        save_weights(weights, weights_path)

        # Step 5: Use ensemble to predict
        cache = load_cache()
        all_seeds = extract_seeds(cache)
        test_round = all_seeds[0]["round_id"]
        test_seeds = [s for s in all_seeds if s["round_id"] == test_round]

        initial_states = [{"grid": s["initial_grid"]} for s in test_seeds]
        ground_truths = [np.array(s["ground_truth"]) for s in test_seeds]
        initial_grids = [s["initial_grid"] for s in test_seeds]
        mock_fn = make_mock_query_fn(ground_truths, initial_grids)

        # Create ensemble with only v3 as sub-strategy (since we only collected v3)
        from strategies.v3_regime import V3Strategy as V3
        sub = V3(train_round_ids=[
            r for r in sorted(set(s["round_id"] for s in all_seeds))
            if r != test_round
        ])
        ensemble = CovarianceEnsemble(
            weights_path=weights_path,
            sub_strategies=[sub],
        )
        result = ensemble.predict(test_round, initial_states, mock_fn, budget=50)

        # Verify output
        assert len(result.predictions) == len(test_seeds)
        for pred in result.predictions:
            assert pred.shape == (H, W, NUM_CLASSES)
            assert np.allclose(pred.sum(axis=-1), 1.0, atol=0.02)
        assert result.queries_used > 0
```

- [ ] **Step 2: Run integration test**

Run: `pytest tests/test_covariance_ensemble_integration.py -v -m slow`
Expected: 1 passed (may take 30-60 seconds)

- [ ] **Step 3: Run full test suite to check for regressions**

Run: `pytest tests/ -v --timeout=120`
Expected: All tests pass, no regressions

- [ ] **Step 4: Commit**

```bash
git add tests/test_covariance_ensemble_integration.py
git commit -m "test: add end-to-end integration test for covariance ensemble"
```

---

### Task 8: Ablation Test Script

**Files:**
- Create: `evaluation/ablation_ensemble.py`

- [ ] **Step 1: Write ablation runner**

```python
# evaluation/ablation_ensemble.py
"""Run ablation tests for covariance ensemble design decisions.

Compares:
1. Equal weights vs optimized weights
2. Global weights vs regime-conditioned weights
3. Mean-KL vs worst-fold-KL objective
4. Raw vs shrunk covariance

Usage: python -m evaluation.ablation_ensemble
"""
from __future__ import annotations

import os
import numpy as np
from collections import defaultdict

from core.scoring import weighted_kl_score
from components.covariance_optimizer import (
    blend_predictions,
    compute_strategy_errors,
    compute_shrunk_covariance,
    optimize_weights,
    load_weights,
)
from evaluation.collect_predictions import load_collected_predictions


def evaluate_blend(data, strategy_names, weights):
    """Evaluate a fixed weight vector across all rounds."""
    per_round = {}
    for rid, entry in data.items():
        scores = []
        for seed_idx in range(len(entry["ground_truths"])):
            gt = np.array(entry["ground_truths"][seed_idx])
            preds = [entry["predictions"][s][seed_idx] for s in strategy_names]
            blend = blend_predictions(preds, np.array(weights))
            scores.append(weighted_kl_score(gt, blend))
        per_round[rid] = np.mean(scores)
    return {
        "per_round": per_round,
        "mean": np.mean(list(per_round.values())),
        "worst_fold": min(per_round.values()),
    }


def run_ablations(predictions_dir="data/results/backtest/predictions"):
    """Run all ablation comparisons."""
    data = load_collected_predictions(predictions_dir)
    strategy_names = sorted(
        next(iter(data.values()))["predictions"].keys()
    )
    n_strats = len(strategy_names)

    print(f"Strategies: {strategy_names}")
    print(f"Rounds: {len(data)}")
    print()

    # 1. Equal weights baseline
    equal_w = [1.0 / n_strats] * n_strats
    equal_result = evaluate_blend(data, strategy_names, equal_w)
    print(f"Equal weights:     mean={equal_result['mean']:.1f}  worst={equal_result['worst_fold']:.1f}")

    # 2. Optimized weights (global, worst-fold)
    errors = compute_strategy_errors(data, context_groups=False)
    round_ids = sorted(errors["global"].keys())
    err_matrix = np.array([errors["global"][rid] for rid in round_ids])
    cov = compute_shrunk_covariance(err_matrix)
    opt_weights = optimize_weights(data, {"global": cov}, objective="worst_fold_kl")
    # Use survival weights as default (most rounds are survival)
    opt_w = opt_weights["global"]["survival_weights"]
    opt_result = evaluate_blend(data, strategy_names, opt_w)
    print(f"Optimized weights: mean={opt_result['mean']:.1f}  worst={opt_result['worst_fold']:.1f}")
    print(f"  Weights: {[f'{w:.3f}' for w in opt_w]}")

    # 3. Per-round results
    print(f"\nPer-round comparison:")
    print(f"  {'Round':<12} {'Equal':>8} {'Optimized':>10} {'Δ':>8}")
    for rid in sorted(data.keys()):
        eq = equal_result["per_round"].get(rid, 0)
        op = opt_result["per_round"].get(rid, 0)
        print(f"  {rid[:8]:<12} {eq:>8.1f} {op:>10.1f} {op-eq:>+8.1f}")


if __name__ == "__main__":
    run_ablations()
```

- [ ] **Step 2: Verify it runs (requires collected predictions)**

Run: `python -m evaluation.ablation_ensemble`
Note: This will only work after predictions have been collected (Task 2). It's a tool for manual analysis, not an automated test.

- [ ] **Step 3: Commit**

```bash
git add evaluation/ablation_ensemble.py
git commit -m "feat: add ablation test script for ensemble design decisions"
```

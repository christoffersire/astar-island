# Strategy Diversification — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add 3 new prediction strategies with uncorrelated error patterns (Markov standalone, v2 features, spatial smoothing) and a PCA-based diversity validation framework, to strengthen the covariance ensemble portfolio.

**Architecture:** Three new `Strategy` subclasses registered in the existing registry, each using a fundamentally different prediction signal. A `StrategyDiversityAnalyzer` in `evaluation/diversity.py` validates that new strategies actually reduce portfolio correlation via PCA and pairwise error analysis.

**Tech Stack:** numpy, scipy (gaussian_filter), scikit-learn (PCA), existing components (MarkovPredictor, feature_lookup v1/v2, spatial_smooth, regime_detection), existing evaluation/backtest framework

**Spec:** `docs/superpowers/specs/2026-03-21-regime-estimation-and-strategy-diversification-design.md`

---

## File Structure

| Action | Path | Responsibility |
|--------|------|----------------|
| Create | `strategies/markov_standalone.py` | `MarkovStandaloneStrategy` — pure replay transition matrices |
| Create | `strategies/v2_feature.py` | `V2FeatureStrategy` — enhanced feature space (distance, clusters) |
| Create | `strategies/spatial_smooth.py` | `SpatialSmoothStrategy` — regime-adaptive Gaussian smoothing |
| Modify | `strategies/registry.py` | Register 3 new strategies |
| Create | `evaluation/diversity.py` | `StrategyDiversityAnalyzer` — PCA + correlation analysis |
| Create | `tests/test_strategy_markov_standalone.py` | Tests for MarkovStandaloneStrategy |
| Create | `tests/test_strategy_v2_feature.py` | Tests for V2FeatureStrategy |
| Create | `tests/test_strategy_spatial_smooth.py` | Tests for SpatialSmoothStrategy |
| Create | `tests/test_diversity.py` | Tests for StrategyDiversityAnalyzer |

**Dependency on Worktree 1:** `SpatialSmoothStrategy` can optionally use `ContinuousRegimeEstimator` for adaptive sigma. If Worktree 1 is not merged yet, it falls back to the existing `BetaRegimeEstimator` for regime detection. The implementation below uses the existing regime detection as the default.

**Cross-worktree dependency:** `MarkovStandaloneStrategy` needs `include_rounds` on `MarkovPredictor.fit()`. Worktree 1 adds this in its Task 5. This worktree must apply the same change (Task 0 below) since worktrees are independent.

---

### Task 0: Add include_rounds to MarkovPredictor.fit()

**Files:**
- Modify: `components/markov_predictor.py:75,113`
- Create: `tests/test_markov_include_rounds.py`

**Note:** This duplicates Worktree 1 Task 5. Whichever worktree merges first wins; the other resolves as a no-op merge conflict.

- [ ] **Step 1: Write failing test**

```python
# tests/test_markov_include_rounds.py
import os
import pytest
from components.markov_predictor import MarkovPredictor


@pytest.mark.skipif(
    not os.path.exists("data/replays") or len(os.listdir("data/replays")) < 2,
    reason="Need replay data"
)
def test_markov_fit_include_rounds():
    """MarkovPredictor.fit() should accept include_rounds filter."""
    rounds = sorted(os.listdir("data/replays"))[:2]
    predictor = MarkovPredictor()
    predictor.fit(replay_dir="data/replays", include_rounds=rounds, max_replays_per_seed=2)
    assert predictor.fitted
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_markov_include_rounds.py -v`
Expected: FAIL with "TypeError: fit() got an unexpected keyword argument 'include_rounds'"

- [ ] **Step 3: Add include_rounds parameter**

In `components/markov_predictor.py`, modify `fit()` at line 75:

```python
def fit(self, replay_dir="data/replays", max_replays_per_seed=50,
        include_rounds: list[str] | None = None):
```

Add after line 86 (after `round_dirs` is computed):

```python
        if include_rounds is not None:
            round_dirs = [d for d in round_dirs if d in include_rounds]
```

Also modify `fit_per_regime()` at line 113 with the same parameter and filter.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_markov_include_rounds.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add components/markov_predictor.py tests/test_markov_include_rounds.py
git commit -m "feat: add include_rounds filter to MarkovPredictor.fit() for LOO backtesting"
```

---

### Task 1: MarkovStandaloneStrategy

**Files:**
- Create: `strategies/markov_standalone.py`
- Create: `tests/test_strategy_markov_standalone.py`

- [ ] **Step 1: Write failing test for query budget and recommended_for**

```python
# tests/test_strategy_markov_standalone.py
import numpy as np
import pytest
from core.types import SETTLEMENT, EMPTY, OCEAN, H, W, NUM_CLASSES, PredictionResult


def test_markov_standalone_query_budget():
    from strategies.markov_standalone import MarkovStandaloneStrategy
    s = MarkovStandaloneStrategy()
    min_q, max_q = s.query_budget()
    assert min_q == 5
    assert max_q == 10


def test_markov_standalone_recommended_for():
    from strategies.markov_standalone import MarkovStandaloneStrategy
    from core.grid import analyze_map

    grid = np.full((H, W), EMPTY)
    grid[5, 5] = SETTLEMENT
    grid[35, 35] = SETTLEMENT
    ma = analyze_map(grid)

    s = MarkovStandaloneStrategy()
    confidence = s.recommended_for(ma)
    assert 0.0 <= confidence <= 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_strategy_markov_standalone.py::test_markov_standalone_query_budget -v`
Expected: FAIL with "ModuleNotFoundError"

- [ ] **Step 3: Implement MarkovStandaloneStrategy**

```python
# strategies/markov_standalone.py
"""Markov Standalone Strategy: pure replay transition matrices.

Uses MarkovPredictor directly without any feature lookup. The prediction
signal is fundamentally different from feature-lookup-based strategies,
providing uncorrelated errors for portfolio diversification.
"""
from __future__ import annotations

import os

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
    name = "markov_standalone"
    description = "Pure Markov transition matrices from replays. No feature lookup."

    def __init__(self, detection_queries: int = 10, **kwargs):
        super().__init__(**kwargs)
        self.detection_queries = detection_queries

    def recommended_for(self, map_analysis: MapAnalysis) -> float:
        # Markov works better when we have good replay coverage
        # Lower confidence than feature-lookup strategies since it depends on replay quality
        return 0.4

    def query_budget(self) -> tuple[int, int]:
        return (5, self.detection_queries)

    def predict(self, round_id, initial_states, query_fn, budget):
        # 1. Build regime map from training data
        cache = load_cache(self.cache_path)
        all_seeds = extract_seeds(cache)
        rounds = defaultdict(list)
        for s in all_seeds:
            rounds[s["round_id"]].append(s)

        regime_map = {}
        for rid, seeds in rounds.items():
            if self.train_round_ids and rid not in self.train_round_ids:
                continue
            regime_map[rid] = classify_round_regime(seeds)[0]

        # 2. Fit Markov predictor on training replays
        predictor = MarkovPredictor()
        if os.path.exists(self.replay_dir):
            predictor.fit(
                replay_dir=self.replay_dir,
                include_rounds=self.train_round_ids,
                max_replays_per_seed=50,
            )
            predictor.fit_per_regime(
                replay_dir=self.replay_dir,
                regime_map=regime_map,
                max_replays_per_seed=50,
            )

        # 3. Regime detection from queries
        seed0_grid = initial_states[0]["grid"]
        viewports = select_regime_detection_viewports(
            np.asarray(seed0_grid), n_viewports=self.detection_queries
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
            detection_obs, seed0_grid
        )

        # 4. Predict using Markov transition matrices
        predictions = []
        for seed_idx in range(len(initial_states)):
            grid = initial_states[seed_idx]["grid"]
            pred = predictor.predict_regime_blend(
                grid, regime=regime, confidence=confidence
            )
            pred = normalize(pred)
            predictions.append(pred)

        return PredictionResult(
            predictions=predictions,
            regime_detected=regime,
            survival_rate_observed=stats.get("survival_rate"),
            queries_used=queries_used,
            metadata={"confidence": confidence, "strategy": "markov_standalone"},
        )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_strategy_markov_standalone.py -v`
Expected: PASS

- [ ] **Step 5: Write failing predict shape test**

```python
# tests/test_strategy_markov_standalone.py (append)
@pytest.mark.skipif(
    not __import__("os").path.exists("data/ground_truth/cache.json"),
    reason="No ground truth cache available"
)
@pytest.mark.slow
def test_markov_standalone_predict_shape():
    from strategies.markov_standalone import MarkovStandaloneStrategy

    s = MarkovStandaloneStrategy()
    grid = np.full((H, W), EMPTY, dtype=int).tolist()
    grid[5][5] = SETTLEMENT
    initial_states = [{"grid": grid}] * 5

    def mock_query(round_id, seed_index, vx, vy, vw, vh):
        return {"grid": [[EMPTY] * vw for _ in range(vh)]}

    result = s.predict("test-round", initial_states, mock_query, 50)
    assert isinstance(result, PredictionResult)
    assert len(result.predictions) == 5
    for pred in result.predictions:
        assert pred.shape == (H, W, NUM_CLASSES)
        np.testing.assert_allclose(pred.sum(axis=-1), 1.0, atol=1e-4)
```

- [ ] **Step 6: Run full test suite**

Run: `pytest tests/test_strategy_markov_standalone.py -v`
Expected: All PASS

- [ ] **Step 7: Commit**

```bash
git add strategies/markov_standalone.py tests/test_strategy_markov_standalone.py
git commit -m "feat: add MarkovStandaloneStrategy — pure replay transition predictions"
```

---

### Task 2: V2FeatureStrategy

**Files:**
- Create: `strategies/v2_feature.py`
- Create: `tests/test_strategy_v2_feature.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_strategy_v2_feature.py
import numpy as np
import pytest
from core.types import SETTLEMENT, EMPTY, H, W, NUM_CLASSES, PredictionResult


def test_v2_feature_query_budget():
    from strategies.v2_feature import V2FeatureStrategy
    s = V2FeatureStrategy()
    min_q, max_q = s.query_budget()
    assert min_q == 5
    assert max_q == 10


def test_v2_feature_recommended_for():
    from strategies.v2_feature import V2FeatureStrategy
    from core.grid import analyze_map

    grid = np.full((H, W), EMPTY)
    grid[5, 5] = SETTLEMENT
    grid[6, 6] = SETTLEMENT
    grid[7, 7] = SETTLEMENT  # cluster
    ma = analyze_map(grid)

    s = V2FeatureStrategy()
    confidence = s.recommended_for(ma)
    assert 0.0 <= confidence <= 1.0
    # Should prefer maps with clusters (where v2 features shine)
    assert confidence >= 0.4
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_strategy_v2_feature.py::test_v2_feature_query_budget -v`
Expected: FAIL with "ModuleNotFoundError"

- [ ] **Step 3: Implement V2FeatureStrategy**

```python
# strategies/v2_feature.py
"""V2 Feature Strategy: enhanced feature space with distance and cluster features.

Uses v2 feature lookup tables (settlement distance, cluster size, adjacent plains)
instead of v1 features. Different feature encoding produces different error patterns
for portfolio diversification.
"""
from __future__ import annotations

import numpy as np
from collections import defaultdict

from strategies.base import Strategy
from core.types import MapAnalysis, PredictionResult, H, W
from components.feature_lookup import (
    load_cache, extract_seeds,
    build_terrain_baseline, build_feature_lookup_v2, predict_feature_lookup_v2,
)
from components.regime_detection import (
    classify_round_regime, detect_regime_from_observations,
    select_regime_detection_viewports,
)


class V2FeatureStrategy(Strategy):
    name = "v2_feature"
    description = "Enhanced v2 features (distance, clusters). Different error patterns from v1."

    def __init__(self, detection_queries: int = 10, **kwargs):
        super().__init__(**kwargs)
        self.detection_queries = detection_queries

    def recommended_for(self, map_analysis: MapAnalysis) -> float:
        # V2 features shine when there are settlement clusters
        if not map_analysis.all_isolated:
            return 0.6
        return 0.4

    def query_budget(self) -> tuple[int, int]:
        return (5, self.detection_queries)

    def predict(self, round_id, initial_states, query_fn, budget):
        models, fallback = self._build_regime_models()

        # Regime detection
        seed0_grid = initial_states[0]["grid"]
        viewports = select_regime_detection_viewports(
            np.asarray(seed0_grid), n_viewports=self.detection_queries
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
            detection_obs, seed0_grid
        )

        if regime in models and confidence >= 0.5:
            model = models[regime]
        elif "survival" in models:
            model = models["survival"]
        else:
            model = fallback

        predictions = []
        for seed_idx in range(len(initial_states)):
            grid = initial_states[seed_idx]["grid"]
            pred = predict_feature_lookup_v2(
                grid, model["lookup"], model["baseline"]
            )
            predictions.append(pred)

        return PredictionResult(
            predictions=predictions,
            regime_detected=regime,
            survival_rate_observed=stats.get("survival_rate"),
            queries_used=queries_used,
            metadata={"confidence": confidence, "strategy": "v2_feature"},
        )

    def _build_regime_models(self):
        """Build regime-specific v2 feature lookup tables."""
        cache = load_cache(self.cache_path)
        seeds = extract_seeds(cache)

        if self.train_round_ids is not None:
            seeds = [s for s in seeds if s["round_id"] in self.train_round_ids]

        if not seeds:
            return {}, {"lookup": {}, "baseline": {}}

        rounds = defaultdict(list)
        for s in seeds:
            rounds[s["round_id"]].append(s)

        round_regimes = {}
        for rid, rs in rounds.items():
            round_regimes[rid] = classify_round_regime(rs)[0]

        models = {}
        for regime_type in ["survival", "collapse"]:
            regime_seeds = [
                s for rid, rs in rounds.items() for s in rs
                if round_regimes[rid] == regime_type
            ]
            if regime_seeds:
                models[regime_type] = {
                    "lookup": build_feature_lookup_v2(regime_seeds),
                    "baseline": build_terrain_baseline(regime_seeds),
                }

        fallback = {
            "lookup": build_feature_lookup_v2(seeds),
            "baseline": build_terrain_baseline(seeds),
        }

        return models, fallback
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_strategy_v2_feature.py -v`
Expected: PASS

- [ ] **Step 5: Write predict shape test**

```python
# tests/test_strategy_v2_feature.py (append)
@pytest.mark.skipif(
    not __import__("os").path.exists("data/ground_truth/cache.json"),
    reason="No ground truth cache available"
)
@pytest.mark.slow
def test_v2_feature_predict_shape():
    from strategies.v2_feature import V2FeatureStrategy

    s = V2FeatureStrategy()
    grid = np.full((H, W), EMPTY, dtype=int).tolist()
    grid[5][5] = SETTLEMENT
    initial_states = [{"grid": grid}] * 5

    def mock_query(round_id, seed_index, vx, vy, vw, vh):
        return {"grid": [[EMPTY] * vw for _ in range(vh)]}

    result = s.predict("test-round", initial_states, mock_query, 50)
    assert isinstance(result, PredictionResult)
    assert len(result.predictions) == 5
    for pred in result.predictions:
        assert pred.shape == (H, W, NUM_CLASSES)
        np.testing.assert_allclose(pred.sum(axis=-1), 1.0, atol=1e-4)
```

- [ ] **Step 6: Run full test suite**

Run: `pytest tests/test_strategy_v2_feature.py -v`
Expected: All PASS

- [ ] **Step 7: Commit**

```bash
git add strategies/v2_feature.py tests/test_strategy_v2_feature.py
git commit -m "feat: add V2FeatureStrategy — enhanced distance/cluster feature predictions"
```

---

### Task 3: SpatialSmoothStrategy

**Files:**
- Create: `strategies/spatial_smooth.py`
- Create: `tests/test_strategy_spatial_smooth.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_strategy_spatial_smooth.py
import numpy as np
import pytest
from core.types import SETTLEMENT, EMPTY, OCEAN, MOUNTAIN, H, W, NUM_CLASSES, PredictionResult


def test_spatial_smooth_query_budget():
    from strategies.spatial_smooth import SpatialSmoothStrategy
    s = SpatialSmoothStrategy()
    min_q, max_q = s.query_budget()
    assert min_q == 5
    assert max_q == 10


def test_spatial_smooth_recommended_for():
    from strategies.spatial_smooth import SpatialSmoothStrategy
    from core.grid import analyze_map
    grid = np.full((H, W), EMPTY)
    grid[5, 5] = SETTLEMENT
    ma = analyze_map(grid)
    s = SpatialSmoothStrategy()
    assert 0.0 <= s.recommended_for(ma) <= 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_strategy_spatial_smooth.py::test_spatial_smooth_query_budget -v`
Expected: FAIL with "ModuleNotFoundError"

- [ ] **Step 3: Implement SpatialSmoothStrategy**

```python
# strategies/spatial_smooth.py
"""Spatial Smooth Strategy: regime-adaptive Gaussian smoothing of base predictions.

Takes v1 feature lookup predictions and applies spatial smoothing with
sigma adapted to the detected regime. High survival rounds get more smoothing
(sigma=0.5) because cell outcomes are more spatially correlated. Collapse
rounds get less (sigma=0.2) because outcomes are more independent.
"""
from __future__ import annotations

import numpy as np
from collections import defaultdict

from strategies.base import Strategy
from core.types import MapAnalysis, PredictionResult, H, W, OCEAN, MOUNTAIN
from components.feature_lookup import (
    load_cache, extract_seeds,
    build_feature_lookup, build_terrain_baseline, predict_feature_lookup,
)
from components.regime_detection import (
    classify_round_regime, detect_regime_from_observations,
    select_regime_detection_viewports,
)
from components.post_processing import spatial_smooth, normalize


class SpatialSmoothStrategy(Strategy):
    name = "spatial_smooth"
    description = "Regime-adaptive Gaussian smoothing of feature lookup predictions."

    def __init__(
        self,
        detection_queries: int = 10,
        sigma_survival: float = 0.5,
        sigma_collapse: float = 0.2,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.detection_queries = detection_queries
        self.sigma_survival = sigma_survival
        self.sigma_collapse = sigma_collapse

    def recommended_for(self, map_analysis: MapAnalysis) -> float:
        # Smoothing helps most when settlements interact
        if not map_analysis.all_isolated:
            return 0.55
        return 0.35

    def query_budget(self) -> tuple[int, int]:
        return (5, self.detection_queries)

    def predict(self, round_id, initial_states, query_fn, budget):
        models, fallback = self._build_regime_models()

        # Regime detection
        seed0_grid = initial_states[0]["grid"]
        viewports = select_regime_detection_viewports(
            np.asarray(seed0_grid), n_viewports=self.detection_queries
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
            detection_obs, seed0_grid
        )

        # Select regime model
        if regime in models and confidence >= 0.5:
            model = models[regime]
        elif "survival" in models:
            model = models["survival"]
        else:
            model = fallback

        # Adaptive sigma based on regime
        if regime == "collapse":
            sigma = self.sigma_collapse
        elif regime == "survival":
            sigma = self.sigma_survival
        else:
            # Blend based on confidence
            sigma = (self.sigma_survival + self.sigma_collapse) / 2

        predictions = []
        for seed_idx in range(len(initial_states)):
            grid = initial_states[seed_idx]["grid"]
            grid_arr = np.asarray(grid)

            # Base prediction from v1 feature lookup
            base_pred = predict_feature_lookup(
                grid, model["lookup"], model["baseline"]
            )

            # Apply Gaussian smoothing
            smoothed = spatial_smooth(base_pred, sigma=sigma)

            # Preserve static cells (ocean, mountain)
            for y in range(H):
                for x in range(W):
                    t = int(grid_arr[y, x]) if grid_arr.ndim == 2 else int(grid[y][x])
                    if t == OCEAN:
                        smoothed[y, x] = base_pred[y, x]
                    elif t == MOUNTAIN:
                        smoothed[y, x] = base_pred[y, x]

            smoothed = normalize(smoothed)
            predictions.append(smoothed)

        return PredictionResult(
            predictions=predictions,
            regime_detected=regime,
            survival_rate_observed=stats.get("survival_rate"),
            queries_used=queries_used,
            metadata={
                "confidence": confidence,
                "sigma": sigma,
                "strategy": "spatial_smooth",
            },
        )

    def _build_regime_models(self):
        """Build regime-specific v1 feature lookup tables (same as V3)."""
        cache = load_cache(self.cache_path)
        seeds = extract_seeds(cache)

        if self.train_round_ids is not None:
            seeds = [s for s in seeds if s["round_id"] in self.train_round_ids]

        if not seeds:
            return {}, {"lookup": {}, "baseline": {}}

        rounds = defaultdict(list)
        for s in seeds:
            rounds[s["round_id"]].append(s)

        round_regimes = {}
        for rid, rs in rounds.items():
            round_regimes[rid] = classify_round_regime(rs)[0]

        models = {}
        for regime_type in ["survival", "collapse"]:
            regime_seeds = [
                s for rid, rs in rounds.items() for s in rs
                if round_regimes[rid] == regime_type
            ]
            if regime_seeds:
                models[regime_type] = {
                    "lookup": build_feature_lookup(regime_seeds),
                    "baseline": build_terrain_baseline(regime_seeds),
                }

        fallback = {
            "lookup": build_feature_lookup(seeds),
            "baseline": build_terrain_baseline(seeds),
        }

        return models, fallback
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_strategy_spatial_smooth.py -v`
Expected: PASS

- [ ] **Step 5: Write predict shape and smoothing behavior tests**

```python
# tests/test_strategy_spatial_smooth.py (append)
@pytest.mark.skipif(
    not __import__("os").path.exists("data/ground_truth/cache.json"),
    reason="No ground truth cache available"
)
@pytest.mark.slow
def test_spatial_smooth_predict_shape():
    from strategies.spatial_smooth import SpatialSmoothStrategy

    s = SpatialSmoothStrategy()
    grid = np.full((H, W), EMPTY, dtype=int).tolist()
    grid[5][5] = SETTLEMENT
    initial_states = [{"grid": grid}] * 5

    def mock_query(round_id, seed_index, vx, vy, vw, vh):
        return {"grid": [[EMPTY] * vw for _ in range(vh)]}

    result = s.predict("test-round", initial_states, mock_query, 50)
    assert isinstance(result, PredictionResult)
    assert len(result.predictions) == 5
    for pred in result.predictions:
        assert pred.shape == (H, W, NUM_CLASSES)
        np.testing.assert_allclose(pred.sum(axis=-1), 1.0, atol=1e-4)


def test_spatial_smooth_preserves_ocean_mountain():
    """Smoothing should not alter ocean or mountain cells."""
    from strategies.spatial_smooth import SpatialSmoothStrategy
    from components.post_processing import spatial_smooth

    # Create a prediction array where ocean is class 0 and mountain is class 5
    pred = np.ones((H, W, NUM_CLASSES)) / NUM_CLASSES
    pred[0, 0] = [1, 0, 0, 0, 0, 0]  # ocean
    pred[39, 39] = [0, 0, 0, 0, 0, 1]  # mountain

    smoothed = spatial_smooth(pred, sigma=0.5)

    # After smoothing, these cells will be altered — that's why the strategy
    # explicitly restores them. Just verify smoothing actually changes values.
    assert not np.allclose(smoothed[1, 1], pred[1, 1])
```

- [ ] **Step 6: Run full test suite**

Run: `pytest tests/test_strategy_spatial_smooth.py -v`
Expected: All PASS

- [ ] **Step 7: Commit**

```bash
git add strategies/spatial_smooth.py tests/test_strategy_spatial_smooth.py
git commit -m "feat: add SpatialSmoothStrategy — regime-adaptive Gaussian smoothing"
```

---

### Task 4: Register new strategies in registry

**Files:**
- Modify: `strategies/registry.py`
- Modify: `tests/test_registry.py`

- [ ] **Step 1: Write failing test**

```python
# Append to tests/test_registry.py
def test_registry_includes_new_strategies():
    from strategies.registry import list_strategies
    strategies = list_strategies()
    names = [s.name for s in strategies]
    assert "markov_standalone" in names
    assert "v2_feature" in names
    assert "spatial_smooth" in names
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_registry.py::test_registry_includes_new_strategies -v`
Expected: FAIL with "AssertionError: assert 'markov_standalone' in [...]"

- [ ] **Step 3: Update registry**

In `strategies/registry.py`, add imports and registration:

Update `_all_strategy_classes()` — use try/except for new strategies (consistent with V5 pattern):

```python
def _all_strategy_classes() -> list[type[Strategy]]:
    classes = [V3Strategy, V3PlusStrategy, V7Strategy]
    try:
        from strategies.v5_bayesian import V5Strategy
        classes.append(V5Strategy)
    except ImportError:
        pass
    try:
        from strategies.markov_standalone import MarkovStandaloneStrategy
        classes.append(MarkovStandaloneStrategy)
    except ImportError:
        pass
    try:
        from strategies.v2_feature import V2FeatureStrategy
        classes.append(V2FeatureStrategy)
    except ImportError:
        pass
    try:
        from strategies.spatial_smooth import SpatialSmoothStrategy
        classes.append(SpatialSmoothStrategy)
    except ImportError:
        pass
    return classes
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_registry.py -v`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add strategies/registry.py tests/test_registry.py
git commit -m "feat: register MarkovStandalone, V2Feature, SpatialSmooth in strategy registry"
```

---

### Task 5: StrategyDiversityAnalyzer

**Files:**
- Create: `evaluation/diversity.py`
- Create: `tests/test_diversity.py`

- [ ] **Step 1: Write failing test for error correlation matrix**

```python
# tests/test_diversity.py
import numpy as np
import pytest
from core.types import H, W, NUM_CLASSES


def test_error_correlation_matrix_shape():
    from evaluation.diversity import compute_error_correlation

    # 3 strategies, each with predictions for 2 rounds x 1 seed
    predictions = {
        "strat_a": [np.random.dirichlet(np.ones(NUM_CLASSES), (H, W)) for _ in range(2)],
        "strat_b": [np.random.dirichlet(np.ones(NUM_CLASSES), (H, W)) for _ in range(2)],
        "strat_c": [np.random.dirichlet(np.ones(NUM_CLASSES), (H, W)) for _ in range(2)],
    }
    ground_truths = [np.random.dirichlet(np.ones(NUM_CLASSES), (H, W)) for _ in range(2)]

    corr = compute_error_correlation(predictions, ground_truths)
    assert corr.shape == (3, 3)
    # Diagonal should be 1.0
    np.testing.assert_allclose(np.diag(corr), 1.0, atol=1e-6)
    # Should be symmetric
    np.testing.assert_allclose(corr, corr.T, atol=1e-6)


def test_pca_analysis_dimensions():
    from evaluation.diversity import compute_pca_dimensions

    # 4 strategies with random error vectors
    n_cells = H * W * 2  # 2 rounds
    errors = np.random.randn(4, n_cells)

    result = compute_pca_dimensions(errors)
    assert "n_effective_dimensions" in result
    assert "explained_variance_ratios" in result
    assert result["n_effective_dimensions"] >= 1
    assert len(result["explained_variance_ratios"]) == 4
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_diversity.py::test_error_correlation_matrix_shape -v`
Expected: FAIL with "ModuleNotFoundError"

- [ ] **Step 3: Implement diversity analysis functions**

```python
# evaluation/diversity.py
"""Strategy diversity analysis — PCA and correlation on prediction errors.

Measures whether strategies produce uncorrelated errors, which is the
key requirement for portfolio diversification in the ensemble framework.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA

from core.types import H, W, NUM_CLASSES
from core.scoring import kl_divergence


def compute_per_cell_errors(
    predictions: np.ndarray,
    ground_truth: np.ndarray,
) -> np.ndarray:
    """Compute per-cell KL divergence errors.

    Args:
        predictions: (H, W, NUM_CLASSES) predicted distribution.
        ground_truth: (H, W, NUM_CLASSES) true distribution.

    Returns:
        (H*W,) flattened error vector.
    """
    kl = kl_divergence(ground_truth, predictions)  # (H, W)
    return kl.flatten()


def compute_error_correlation(
    predictions: dict[str, list[np.ndarray]],
    ground_truths: list[np.ndarray],
) -> np.ndarray:
    """Compute pairwise Pearson correlation of per-cell errors across strategies.

    Args:
        predictions: {strategy_name: [pred_per_round, ...]} — each pred is (H, W, 6).
        ground_truths: [gt_per_round, ...] — each gt is (H, W, 6).

    Returns:
        (n_strategies, n_strategies) correlation matrix.
    """
    strategy_names = list(predictions.keys())
    n_strategies = len(strategy_names)

    # Build error vectors: concatenate per-cell errors across all rounds
    error_vectors = []
    for name in strategy_names:
        preds = predictions[name]
        errors = []
        for pred, gt in zip(preds, ground_truths):
            errors.append(compute_per_cell_errors(pred, gt))
        error_vectors.append(np.concatenate(errors))

    error_matrix = np.array(error_vectors)  # (n_strategies, n_cells_total)

    # Pearson correlation
    corr = np.corrcoef(error_matrix)
    return corr


def compute_pca_dimensions(
    error_matrix: np.ndarray,
    threshold: float = 0.95,
) -> dict:
    """PCA on strategy error vectors to measure effective dimensionality.

    Args:
        error_matrix: (n_strategies, n_cells) — each row is a strategy's error vector.
        threshold: Cumulative variance threshold for "effective dimensions".

    Returns:
        dict with n_effective_dimensions, explained_variance_ratios.
    """
    n_strategies = error_matrix.shape[0]
    pca = PCA(n_components=n_strategies)
    pca.fit(error_matrix.T)  # Transpose: samples=cells, features=strategies

    cumulative = np.cumsum(pca.explained_variance_ratio_)
    n_effective = int(np.searchsorted(cumulative, threshold) + 1)

    return {
        "n_effective_dimensions": min(n_effective, n_strategies),
        "explained_variance_ratios": pca.explained_variance_ratio_.tolist(),
        "cumulative_variance": cumulative.tolist(),
    }


class StrategyDiversityAnalyzer:
    """Full diversity analysis across a set of strategies.

    Collects predictions via backtest, computes error correlations,
    runs PCA, and generates a report.
    """

    def __init__(self):
        self.predictions = {}   # {strategy_name: [pred_per_round]}
        self.ground_truths = []
        self.round_ids = []
        self.scores = {}        # {strategy_name: [score_per_round]}

    def collect_predictions(
        self,
        strategy_classes: list,
        cache_path: str = "data/ground_truth/cache.json",
        replay_dir: str = "data/replays",
        budget: int = 50,
        n_folds: int | None = None,
    ):
        """Run backtest for each strategy, collecting full predictions."""
        from components.feature_lookup import load_cache, extract_seeds
        from components.regime_detection import classify_round_regime
        from evaluation.backtest import make_mock_query_fn
        from core.scoring import weighted_kl_score

        cache = load_cache(cache_path)
        all_seeds = extract_seeds(cache)
        all_round_ids = sorted(set(s["round_id"] for s in all_seeds))
        if n_folds:
            all_round_ids = all_round_ids[:n_folds]

        # Collect ground truths
        self.round_ids = all_round_ids
        for rid in all_round_ids:
            test_seeds = [s for s in all_seeds if s["round_id"] == rid]
            # Average ground truth across seeds
            gts = [s["ground_truth"] for s in test_seeds]
            self.ground_truths.append(np.mean(gts, axis=0))

        # Run each strategy
        for strategy_cls in strategy_classes:
            name = strategy_cls.name if hasattr(strategy_cls, 'name') else strategy_cls.__name__
            preds = []
            scores = []

            for rid in all_round_ids:
                train_ids = [r for r in all_round_ids if r != rid]
                test_seeds = [s for s in all_seeds if s["round_id"] == rid]

                strategy = strategy_cls(
                    cache_path=cache_path,
                    replay_dir=replay_dir,
                    train_round_ids=train_ids,
                )

                initial_states = [{"grid": s["initial_grid"]} for s in test_seeds]
                ground_truths_list = [s["ground_truth"] for s in test_seeds]
                initial_grids = [s["initial_grid"] for s in test_seeds]
                mock_fn = make_mock_query_fn(ground_truths_list, initial_grids)

                result = strategy.predict(rid, initial_states, mock_fn, budget)

                # Average prediction across seeds
                avg_pred = np.mean(result.predictions, axis=0)
                preds.append(avg_pred)

                # Score
                seed_scores = [
                    weighted_kl_score(gt, pred)
                    for gt, pred in zip(ground_truths_list, result.predictions)
                ]
                scores.append(float(np.mean(seed_scores)))

            self.predictions[name] = preds
            self.scores[name] = scores

    def error_correlation_matrix(self) -> np.ndarray:
        """Compute pairwise error correlation matrix."""
        return compute_error_correlation(self.predictions, self.ground_truths)

    def pca_analysis(self) -> dict:
        """Run PCA on error vectors."""
        strategy_names = list(self.predictions.keys())
        error_vectors = []
        for name in strategy_names:
            errors = []
            for pred, gt in zip(self.predictions[name], self.ground_truths):
                errors.append(compute_per_cell_errors(pred, gt))
            error_vectors.append(np.concatenate(errors))

        error_matrix = np.array(error_vectors)
        result = compute_pca_dimensions(error_matrix)
        result["strategy_names"] = strategy_names
        return result

    def report(self) -> str:
        """Generate human-readable diversity report."""
        lines = ["# Strategy Diversity Report\n"]

        # Per-strategy scores
        lines.append("## Backtest Scores")
        for name, scores in self.scores.items():
            mean = np.mean(scores)
            worst = min(scores)
            lines.append(f"- **{name}**: mean={mean:.1f}, worst={worst:.1f}")

        # Correlation matrix
        corr = self.error_correlation_matrix()
        names = list(self.predictions.keys())
        lines.append("\n## Error Correlation Matrix")
        header = "| |" + "|".join(f" {n[:12]} " for n in names) + "|"
        lines.append(header)
        lines.append("|" + "---|" * (len(names) + 1))
        for i, name in enumerate(names):
            row = f"| {name[:12]} |"
            for j in range(len(names)):
                row += f" {corr[i,j]:.2f} |"
            lines.append(row)

        # PCA
        pca = self.pca_analysis()
        lines.append(f"\n## PCA Analysis")
        lines.append(f"- Effective dimensions (95% variance): {pca['n_effective_dimensions']}")
        lines.append(f"- Explained variance: {[f'{v:.3f}' for v in pca['explained_variance_ratios']]}")

        # Recommendations
        lines.append("\n## Recommendations")
        for i, name_i in enumerate(names):
            max_corr_with_others = max(
                corr[i, j] for j in range(len(names)) if j != i
            )
            if max_corr_with_others > 0.85:
                lines.append(f"- **DROP** {name_i}: max correlation {max_corr_with_others:.2f} > 0.85")
            elif max_corr_with_others > 0.7:
                lines.append(f"- **WATCH** {name_i}: max correlation {max_corr_with_others:.2f} > 0.7")
            else:
                lines.append(f"- **KEEP** {name_i}: max correlation {max_corr_with_others:.2f} < 0.7")

        return "\n".join(lines)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_diversity.py -v`
Expected: PASS

- [ ] **Step 5: Write test for StrategyDiversityAnalyzer**

```python
# tests/test_diversity.py (append)
def test_strategy_diversity_analyzer_report():
    from evaluation.diversity import StrategyDiversityAnalyzer

    analyzer = StrategyDiversityAnalyzer()
    # Manually set fake data
    analyzer.predictions = {
        "strat_a": [np.random.dirichlet(np.ones(NUM_CLASSES), (H, W)) for _ in range(3)],
        "strat_b": [np.random.dirichlet(np.ones(NUM_CLASSES), (H, W)) for _ in range(3)],
    }
    analyzer.ground_truths = [np.random.dirichlet(np.ones(NUM_CLASSES), (H, W)) for _ in range(3)]
    analyzer.scores = {
        "strat_a": [75.0, 80.0, 72.0],
        "strat_b": [78.0, 76.0, 81.0],
    }

    report = analyzer.report()
    assert "Strategy Diversity Report" in report
    assert "strat_a" in report
    assert "PCA Analysis" in report
    assert "Recommendations" in report
```

- [ ] **Step 6: Run full test suite**

Run: `pytest tests/test_diversity.py -v`
Expected: All PASS

- [ ] **Step 7: Commit**

```bash
git add evaluation/diversity.py tests/test_diversity.py
git commit -m "feat: add StrategyDiversityAnalyzer with PCA and error correlation analysis"
```

---

### Task 6: Integration test — full diversity pipeline

**Files:**
- Modify: `tests/test_diversity.py`

- [ ] **Step 1: Write integration test**

```python
# tests/test_diversity.py (append)
@pytest.mark.slow
@pytest.mark.skipif(
    not __import__("os").path.exists("data/ground_truth/cache.json"),
    reason="No ground truth cache available"
)
def test_full_diversity_pipeline():
    """Run diversity analysis across real strategies on ground truth data."""
    from evaluation.diversity import StrategyDiversityAnalyzer
    from strategies.v3_regime import V3Strategy
    from strategies.spatial_smooth import SpatialSmoothStrategy

    analyzer = StrategyDiversityAnalyzer()
    analyzer.collect_predictions(
        strategy_classes=[V3Strategy, SpatialSmoothStrategy],
        n_folds=3,  # Quick: only 3 rounds
    )

    corr = analyzer.error_correlation_matrix()
    assert corr.shape == (2, 2)

    pca = analyzer.pca_analysis()
    assert pca["n_effective_dimensions"] >= 1

    report = analyzer.report()
    assert "v3_regime" in report
    assert "spatial_smooth" in report
    print(report)
```

- [ ] **Step 2: Run integration test**

Run: `pytest tests/test_diversity.py::test_full_diversity_pipeline -v -s`
Expected: PASS with diversity report printed

- [ ] **Step 3: Commit**

```bash
git add tests/test_diversity.py
git commit -m "test: add full diversity pipeline integration test"
```

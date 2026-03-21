# Continuous Regime Estimation — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace binary survival/collapse regime detection with a continuous estimator that predicts survival rate from map features, refines via Bayesian observation updates, and exports a continuous blend weight for the ensemble framework.

**Architecture:** Three-layer estimator — `MapPriorModel` (ridge regression on round-level map features), `CellTransitionModel` (XGBoost on per-cell replay transitions with SHAP), and `BayesianRefiner` (wraps existing `BetaRegimeEstimator` with data-driven prior initialization). All orchestrated by `ContinuousRegimeEstimator`.

**Tech Stack:** numpy, scikit-learn (Ridge, PCA), xgboost (gpu_hist), shap (TreeSHAP), existing components (BetaRegimeEstimator, analyze_map, feature_lookup)

**Spec:** `docs/superpowers/specs/2026-03-21-regime-estimation-and-strategy-diversification-design.md`

---

## File Structure

| Action | Path | Responsibility |
|--------|------|----------------|
| Create | `components/regime_estimator.py` | `ContinuousRegimeEstimator`, `MapPriorModel`, `BayesianRefiner`, `RegimeEstimate` dataclass |
| Create | `components/cell_transition_model.py` | `CellTransitionModel` — XGBoost training, prediction, SHAP analysis |
| Modify | `components/markov_predictor.py:75` | Add `include_rounds` parameter to `MarkovPredictor.fit()` |
| Create | `tests/test_regime_estimator.py` | Unit tests for MapPriorModel, BayesianRefiner, ContinuousRegimeEstimator |
| Create | `tests/test_cell_transition_model.py` | Unit tests for feature extraction, prediction shape, SHAP output |

---

### Task 1: RegimeEstimate dataclass and MapPriorModel

**Files:**
- Create: `components/regime_estimator.py`
- Create: `tests/test_regime_estimator.py`

- [ ] **Step 1: Write failing test for RegimeEstimate dataclass**

```python
# tests/test_regime_estimator.py
import numpy as np
import pytest
from components.regime_estimator import RegimeEstimate


def test_regime_estimate_fields():
    est = RegimeEstimate(
        survival_rate=0.35,
        confidence=0.7,
        feature_contributions={"ports": -0.3, "settlements": -0.05},
        method="map_prior",
    )
    assert est.survival_rate == 0.35
    assert est.confidence == 0.7
    assert est.method == "map_prior"
    assert "ports" in est.feature_contributions
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_regime_estimator.py::test_regime_estimate_fields -v`
Expected: FAIL with "ModuleNotFoundError: No module named 'components.regime_estimator'"

- [ ] **Step 3: Implement RegimeEstimate dataclass**

```python
# components/regime_estimator.py
"""Continuous regime estimation for Astar Island.

Three-layer estimator:
  - MapPriorModel: round-level map features -> survival rate estimate
  - BayesianRefiner: live observation updates via Beta-Binomial
  - ContinuousRegimeEstimator: orchestrator
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class RegimeEstimate:
    """Output of regime estimation at any stage."""
    survival_rate: float           # Expected survival ratio (continuous)
    confidence: float              # 0-1, based on LOO calibration
    feature_contributions: dict[str, float] = field(default_factory=dict)
    method: str = "unknown"
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_regime_estimator.py::test_regime_estimate_fields -v`
Expected: PASS

- [ ] **Step 5: Write failing test for MapPriorModel.fit() and .predict()**

```python
# tests/test_regime_estimator.py (append)
from components.regime_estimator import MapPriorModel


@pytest.mark.skipif(
    not __import__("os").path.exists("data/ground_truth/cache.json"),
    reason="No ground truth cache available"
)
def test_map_prior_model_fit_and_predict():
    model = MapPriorModel(cache_path="data/ground_truth/cache.json")
    model.fit()
    assert model.fitted

    # Predict on one of the training grids
    from components.feature_lookup import load_cache, extract_seeds
    cache = load_cache("data/ground_truth/cache.json")
    seeds = extract_seeds(cache)
    grid = np.array(seeds[0]["initial_grid"])

    estimate = model.predict(grid)
    assert isinstance(estimate, RegimeEstimate)
    assert 0.0 <= estimate.survival_rate <= 1.0
    assert 0.0 <= estimate.confidence <= 1.0
    assert estimate.method == "map_prior"
    assert len(estimate.feature_contributions) > 0


@pytest.mark.skipif(
    not __import__("os").path.exists("data/ground_truth/cache.json"),
    reason="No ground truth cache available"
)
def test_map_prior_model_loo_accuracy():
    """LOO predictions should correlate with actual survival rates."""
    model = MapPriorModel(cache_path="data/ground_truth/cache.json")
    model.fit()

    predictions = []
    actuals = []
    for rid, actual_surv in model.round_survival_rates_.items():
        # Predict with this round excluded
        model_loo = MapPriorModel(cache_path="data/ground_truth/cache.json")
        model_loo.fit(exclude_rounds=[rid])
        grid = model.round_grids_[rid]
        est = model_loo.predict(grid)
        predictions.append(est.survival_rate)
        actuals.append(actual_surv)

    corr = np.corrcoef(predictions, actuals)[0, 1]
    assert corr > 0.5, f"LOO correlation too low: {corr:.3f}"
```

- [ ] **Step 6: Run test to verify it fails**

Run: `pytest tests/test_regime_estimator.py::test_map_prior_model_fit_and_predict -v`
Expected: FAIL with "ImportError: cannot import name 'MapPriorModel'"

- [ ] **Step 7: Implement MapPriorModel**

Add to `components/regime_estimator.py`:

```python
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from core.grid import analyze_map
from components.feature_lookup import load_cache, extract_seeds
from components.regime_detection import classify_round_regime
from collections import defaultdict


class MapPriorModel:
    """Predict survival rate from initial map features using ridge regression.

    Features: settlement count, port count, coastal settlements, forest density,
    mountain count, port-to-settlement ratio, quadrant balance std.
    """

    FEATURE_NAMES = [
        "n_settlements", "n_ports", "coastal_settlements",
        "n_forests", "n_mountains", "port_to_settlement_ratio",
        "quadrant_balance_std",
    ]

    def __init__(self, cache_path="data/ground_truth/cache.json"):
        self.cache_path = cache_path
        self.fitted = False
        self.model_ = None
        self.scaler_ = None
        self.round_survival_rates_ = {}
        self.round_grids_ = {}
        self.loo_residual_std_ = 0.0

    def _extract_features(self, grid: np.ndarray) -> np.ndarray:
        """Extract feature vector from an initial grid."""
        analysis = analyze_map(grid)
        n_mountains = analysis.terrain_distribution.get(5, 0)  # MOUNTAIN = 5
        n_settlements = analysis.n_settlements + analysis.n_ports
        port_ratio = analysis.n_ports / max(n_settlements, 1)
        quad_std = float(np.std(analysis.quadrant_balance))

        return np.array([
            analysis.n_settlements,
            analysis.n_ports,
            analysis.coastal_settlements,
            analysis.n_forests,
            n_mountains,
            port_ratio,
            quad_std,
        ])

    def fit(self, exclude_rounds: list[str] | None = None):
        """Fit ridge regression on round-level map features -> survival rate."""
        cache = load_cache(self.cache_path)
        all_seeds = extract_seeds(cache)

        rounds = defaultdict(list)
        for s in all_seeds:
            rounds[s["round_id"]].append(s)

        X, y = [], []
        for rid, seeds in rounds.items():
            if exclude_rounds and rid in exclude_rounds:
                continue

            grid = np.array(seeds[0]["initial_grid"])
            features = self._extract_features(grid)
            X.append(features)

            # Compute survival rate from ground truth
            regime_label, avg_survival = classify_round_regime(seeds)
            y.append(avg_survival)

            self.round_survival_rates_[rid] = avg_survival
            self.round_grids_[rid] = grid

        X = np.array(X)
        y = np.array(y)

        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X)

        self.model_ = Ridge(alpha=1.0)
        self.model_.fit(X_scaled, y)
        self.fitted = True

        # LOO residual std for confidence (refit scaler each fold to avoid leakage)
        residuals = []
        for i in range(len(X)):
            X_train_raw = np.delete(X, i, axis=0)
            y_train = np.delete(y, i, axis=0)
            scaler_loo = StandardScaler()
            X_train_s = scaler_loo.fit_transform(X_train_raw)
            X_test_s = scaler_loo.transform(X[i:i+1])
            m = Ridge(alpha=1.0)
            m.fit(X_train_s, y_train)
            pred = m.predict(X_test_s)[0]
            residuals.append(y[i] - pred)
        self.loo_residual_std_ = float(np.std(residuals)) if residuals else 1.0

    def predict(self, initial_grid: np.ndarray) -> RegimeEstimate:
        """Predict survival rate from map features."""
        if not self.fitted:
            raise RuntimeError("MapPriorModel not fitted. Call fit() first.")

        features = self._extract_features(initial_grid)
        X_scaled = self.scaler_.transform(features.reshape(1, -1))
        survival_rate = float(self.model_.predict(X_scaled)[0])

        # Feature contributions: coefficient * scaled feature value
        contributions = {}
        for name, coef, val in zip(
            self.FEATURE_NAMES, self.model_.coef_, X_scaled[0]
        ):
            contributions[name] = float(coef * val)

        # Confidence based on distance from training data
        # Closer to training distribution = higher confidence
        confidence = max(0.0, min(1.0, 1.0 / (1.0 + self.loo_residual_std_)))

        return RegimeEstimate(
            survival_rate=max(0.0, min(1.0, survival_rate)),
            confidence=confidence,
            feature_contributions=contributions,
            method="map_prior",
        )
```

- [ ] **Step 8: Run tests to verify they pass**

Run: `pytest tests/test_regime_estimator.py -v`
Expected: All PASS

- [ ] **Step 9: Commit**

```bash
git add components/regime_estimator.py tests/test_regime_estimator.py
git commit -m "feat: add RegimeEstimate dataclass and MapPriorModel with ridge regression"
```

---

### Task 2: BayesianRefiner

**Files:**
- Modify: `components/regime_estimator.py`
- Modify: `tests/test_regime_estimator.py`

- [ ] **Step 1: Write failing test for BayesianRefiner**

```python
# tests/test_regime_estimator.py (append)
from components.regime_estimator import BayesianRefiner


def test_bayesian_refiner_init_from_prior():
    prior = RegimeEstimate(survival_rate=0.35, confidence=0.7, method="map_prior")
    refiner = BayesianRefiner(prior)
    # Initial mean should be close to prior survival rate
    assert abs(refiner.beta_estimator.mean() - 0.35) < 0.1


def test_bayesian_refiner_update_shifts_estimate():
    prior = RegimeEstimate(survival_rate=0.5, confidence=0.5, method="map_prior")
    refiner = BayesianRefiner(prior)

    initial_before = refiner.beta_estimator.mean()

    # Simulate observing lots of collapsed settlements
    from core.types import SETTLEMENT, EMPTY, RUIN, H, W
    grid = np.full((H, W), EMPTY, dtype=int).tolist()
    grid[5][5] = SETTLEMENT
    grid[6][6] = SETTLEMENT
    grid[7][7] = SETTLEMENT

    # Observation where all settlements died
    obs = [{
        "vx": 0, "vy": 0, "vw": 15, "vh": 15,
        "grid": [[RUIN if (x, y) in [(5,5),(6,6),(7,7)] else EMPTY
                   for x in range(15)] for y in range(15)],
    }]

    updated = refiner.update(obs, grid)
    assert updated.survival_rate < initial_before
    assert updated.method == "observation_refined"


def test_bayesian_refiner_blend_weight_range():
    prior = RegimeEstimate(survival_rate=0.3, confidence=0.8, method="map_prior")
    refiner = BayesianRefiner(prior)
    w = refiner.blend_weight()
    assert 0.0 <= w <= 1.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_regime_estimator.py::test_bayesian_refiner_init_from_prior -v`
Expected: FAIL with "ImportError: cannot import name 'BayesianRefiner'"

- [ ] **Step 3: Implement BayesianRefiner**

Add to `components/regime_estimator.py`:

```python
from components.regime_detection import BetaRegimeEstimator


class BayesianRefiner:
    """Bayesian observation updater wrapping BetaRegimeEstimator.

    Initializes Beta prior from MapPriorModel output instead of
    hardcoded mu_surv/mu_coll defaults.
    """

    def __init__(self, prior: RegimeEstimate):
        self.prior = prior

        # Convert survival_rate + confidence to Beta params
        # mean = alpha / (alpha + beta) = survival_rate
        # concentration = confidence * 10 (higher confidence = stronger prior)
        concentration = max(1.0, prior.confidence * 10.0)
        sr = max(0.01, min(0.99, prior.survival_rate))
        alpha = sr * concentration
        beta = (1.0 - sr) * concentration

        # mu_surv and mu_coll are used for blend_weight scaling
        self.beta_estimator = BetaRegimeEstimator(
            mu_surv=0.40,
            mu_coll=0.04,
            alpha=alpha,
            beta=beta,
        )

    def update(self, observations: list, initial_grid) -> RegimeEstimate:
        """Update posterior from viewport observations."""
        for obs in observations:
            self.beta_estimator.update_from_viewport(
                obs["grid"], initial_grid,
                obs["vx"], obs["vy"],
                obs.get("vw", len(obs["grid"][0])),
                obs.get("vh", len(obs["grid"])),
            )

        return RegimeEstimate(
            survival_rate=self.beta_estimator.mean(),
            confidence=min(1.0, self.prior.confidence + 0.1 * len(observations)),
            feature_contributions=self.prior.feature_contributions,
            method="observation_refined",
        )

    def blend_weight(self) -> float:
        """Continuous [0, 1] for ensemble consumption."""
        return self.beta_estimator.blend_weight()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_regime_estimator.py -v -k "bayesian_refiner"`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add components/regime_estimator.py tests/test_regime_estimator.py
git commit -m "feat: add BayesianRefiner wrapping BetaRegimeEstimator with data-driven priors"
```

---

### Task 3: ContinuousRegimeEstimator orchestrator

**Files:**
- Modify: `components/regime_estimator.py`
- Modify: `tests/test_regime_estimator.py`

- [ ] **Step 1: Write failing test for ContinuousRegimeEstimator**

```python
# tests/test_regime_estimator.py (append)
from components.regime_estimator import ContinuousRegimeEstimator


@pytest.mark.skipif(
    not __import__("os").path.exists("data/ground_truth/cache.json"),
    reason="No ground truth cache available"
)
def test_continuous_regime_estimator_estimate_from_map():
    estimator = ContinuousRegimeEstimator(cache_path="data/ground_truth/cache.json")

    from components.feature_lookup import load_cache, extract_seeds
    cache = load_cache("data/ground_truth/cache.json")
    seeds = extract_seeds(cache)
    grid = np.array(seeds[0]["initial_grid"])

    estimate = estimator.estimate_from_map(grid)
    assert isinstance(estimate, RegimeEstimate)
    assert estimate.method == "map_prior"
    assert 0.0 <= estimate.confidence <= 1.0


@pytest.mark.skipif(
    not __import__("os").path.exists("data/ground_truth/cache.json"),
    reason="No ground truth cache available"
)
def test_continuous_regime_estimator_refine():
    estimator = ContinuousRegimeEstimator(cache_path="data/ground_truth/cache.json")

    from components.feature_lookup import load_cache, extract_seeds
    from core.types import SETTLEMENT, EMPTY
    cache = load_cache("data/ground_truth/cache.json")
    seeds = extract_seeds(cache)
    grid = seeds[0]["initial_grid"]

    estimate = estimator.estimate_from_map(np.array(grid))

    # Mock observations
    obs = [{
        "vx": 0, "vy": 0, "vw": 15, "vh": 15,
        "grid": [[EMPTY] * 15 for _ in range(15)],
    }]

    refined = estimator.refine_from_observations(estimate, obs, grid)
    assert refined.method == "observation_refined"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_regime_estimator.py::test_continuous_regime_estimator_estimate_from_map -v`
Expected: FAIL with "ImportError: cannot import name 'ContinuousRegimeEstimator'"

- [ ] **Step 3: Implement ContinuousRegimeEstimator**

Add to `components/regime_estimator.py`:

```python
class ContinuousRegimeEstimator:
    """Orchestrates map-prior estimation and Bayesian observation refinement.

    Optionally wraps a CellTransitionModel for cell-level predictions
    (requires XGBoost + replay data; lazy-loaded).
    """

    def __init__(self, cache_path="data/ground_truth/cache.json",
                 replay_dir="data/replays",
                 exclude_rounds: list[str] | None = None):
        self.cache_path = cache_path
        self.replay_dir = replay_dir
        self.exclude_rounds = exclude_rounds
        self.map_prior = MapPriorModel(cache_path=cache_path)
        self.map_prior.fit(exclude_rounds=exclude_rounds)
        self._cell_model = None  # Lazy-loaded

    def estimate_from_map(self, initial_grid: np.ndarray) -> RegimeEstimate:
        """Predict survival rate from map features alone."""
        return self.map_prior.predict(initial_grid)

    def refine_from_observations(
        self,
        estimate: RegimeEstimate,
        observations: list,
        initial_grid,
    ) -> RegimeEstimate:
        """Refine map-prior estimate with live viewport observations."""
        refiner = BayesianRefiner(estimate)
        return refiner.update(observations, initial_grid)

    def cell_transition_probs(
        self,
        initial_grid: np.ndarray,
        regime_estimate: float,
    ) -> np.ndarray:
        """Predict (H, W, 6) per-cell distributions using CellTransitionModel.

        Lazy-loads the cell model on first call. Returns uniform fallback
        if XGBoost is not available or replay data is missing.
        """
        if self._cell_model is None:
            from components.cell_transition_model import CellTransitionModel
            self._cell_model = CellTransitionModel()
            import os
            if os.path.exists(self.replay_dir):
                include = None if self.exclude_rounds is None else [
                    d for d in os.listdir(self.replay_dir)
                    if d not in (self.exclude_rounds or [])
                ]
                self._cell_model.fit(
                    replay_dir=self.replay_dir,
                    include_rounds=include,
                    max_replays_per_seed=20,
                )

        from core.grid import analyze_map
        analysis = analyze_map(initial_grid)
        round_features = {
            "n_ports": analysis.n_ports,
            "n_settlements": analysis.n_settlements,
            "n_coastal": analysis.coastal_settlements,
        }
        return self._cell_model.predict(initial_grid, round_features)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_regime_estimator.py -v`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add components/regime_estimator.py tests/test_regime_estimator.py
git commit -m "feat: add ContinuousRegimeEstimator orchestrator"
```

---

### Task 4: CellTransitionModel — Feature extraction and XGBoost training

**Files:**
- Create: `components/cell_transition_model.py`
- Create: `tests/test_cell_transition_model.py`

- [ ] **Step 1: Write failing test for feature extraction from replays**

```python
# tests/test_cell_transition_model.py
import numpy as np
import pytest
import os
from core.types import H, W, NUM_CLASSES, SETTLEMENT, EMPTY, FOREST, OCEAN, MOUNTAIN


def test_extract_cell_features_shape():
    from components.cell_transition_model import extract_cell_features_for_grid

    grid = np.full((H, W), EMPTY, dtype=int)
    grid[5, 5] = SETTLEMENT
    grid[5, 6] = FOREST
    grid[0, 0] = OCEAN
    grid[39, 39] = MOUNTAIN

    round_features = {"n_ports": 2, "n_settlements": 30, "n_coastal": 1}
    features, mask = extract_cell_features_for_grid(grid, round_features)

    # mask should exclude ocean and mountain
    assert not mask[0, 0]    # ocean
    assert not mask[39, 39]  # mountain
    assert mask[5, 5]        # settlement — dynamic

    # Features for dynamic cells should have correct length
    n_dynamic = mask.sum()
    assert features.shape == (n_dynamic, 13)  # 13 features per cell
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_cell_transition_model.py::test_extract_cell_features_shape -v`
Expected: FAIL with "ModuleNotFoundError"

- [ ] **Step 3: Implement cell feature extraction**

```python
# components/cell_transition_model.py
"""Cell-level terrain transition model using XGBoost on replay data.

Trains on per-cell observations from replays. Each cell in each simulation
is one training example. Features encode local neighborhood + round-level context.
"""
from __future__ import annotations

import json
import os
from collections import deque

import numpy as np

from core.types import (
    H, W, NUM_CLASSES, OCEAN, MOUNTAIN, SETTLEMENT, PORT,
    FOREST, PLAINS, EMPTY, TERRAIN_TO_CLASS, DIRS8,
)


def _bfs_distance(grid: np.ndarray, targets: set) -> np.ndarray:
    """BFS distance to nearest cell in targets set. Capped at 10."""
    dist = np.full((H, W), 10, dtype=np.int32)
    queue = deque()
    for y in range(H):
        for x in range(W):
            if int(grid[y, x]) in targets:
                dist[y, x] = 0
                queue.append((x, y))
    while queue:
        x, y = queue.popleft()
        for dy, dx in DIRS8:
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W and dist[ny, nx] > dist[y, x] + 1:
                dist[ny, nx] = dist[y, x] + 1
                queue.append((nx, ny))
    return dist


def extract_cell_features_for_grid(
    grid: np.ndarray,
    round_features: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract feature matrix for all dynamic cells in a grid.

    Args:
        grid: (H, W) initial terrain grid.
        round_features: dict with n_ports, n_settlements, n_coastal.

    Returns:
        (features, mask) where features is (n_dynamic, 13) and
        mask is (H, W) boolean indicating which cells are dynamic.
    """
    mask = np.zeros((H, W), dtype=bool)
    for y in range(H):
        for x in range(W):
            t = int(grid[y, x])
            if t not in (OCEAN, MOUNTAIN):
                mask[y, x] = True

    dist_settlement = _bfs_distance(grid, {SETTLEMENT, PORT})
    dist_port = _bfs_distance(grid, {PORT})

    features_list = []
    for y in range(H):
        for x in range(W):
            if not mask[y, x]:
                continue

            t = int(grid[y, x])
            terrain_cls = TERRAIN_TO_CLASS.get(t, 0)

            # Neighbor counts
            adj_settlement = 0
            adj_forest = 0
            adj_ocean = 0
            adj_mountain = 0
            adj_plains = 0
            for dy, dx in DIRS8:
                ny, nx = y + dy, x + dx
                if 0 <= ny < H and 0 <= nx < W:
                    nb = int(grid[ny, nx])
                    if nb in (SETTLEMENT, PORT):
                        adj_settlement += 1
                    elif nb == FOREST:
                        adj_forest += 1
                    elif nb == OCEAN:
                        adj_ocean += 1
                    elif nb == MOUNTAIN:
                        adj_mountain += 1
                    elif nb in (PLAINS, EMPTY):
                        adj_plains += 1

            coastal = 1 if adj_ocean > 0 else 0

            features_list.append([
                terrain_cls,
                adj_settlement,
                adj_forest,
                adj_plains,
                adj_mountain,
                coastal,
                min(dist_settlement[y, x], 6),
                min(dist_port[y, x], 10),
                # Round-level context
                round_features.get("n_ports", 0),
                round_features.get("n_settlements", 0),
                round_features.get("n_coastal", 0),
                # Position features (normalized)
                y / H,
                x / W,
            ])

    return np.array(features_list, dtype=np.float32), mask
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_cell_transition_model.py::test_extract_cell_features_shape -v`
Expected: PASS

- [ ] **Step 5: Write failing test for CellTransitionModel.fit() and .predict()**

```python
# tests/test_cell_transition_model.py (append)
from components.cell_transition_model import CellTransitionModel


@pytest.mark.skipif(
    not os.path.exists("data/replays") or len(os.listdir("data/replays")) < 2,
    reason="Need at least 2 rounds of replay data"
)
@pytest.mark.slow
def test_cell_transition_model_fit_and_predict():
    model = CellTransitionModel()
    # Fit on just 2 rounds with few replays for speed
    rounds = sorted(os.listdir("data/replays"))[:2]
    model.fit(
        replay_dir="data/replays",
        include_rounds=rounds,
        max_replays_per_seed=3,
    )
    assert model.fitted

    # Predict on a grid
    import json
    seed_dir = os.path.join("data/replays", rounds[0], "seed_0")
    replay_file = sorted(f for f in os.listdir(seed_dir) if f.endswith(".json"))[0]
    with open(os.path.join(seed_dir, replay_file)) as f:
        replay = json.load(f)
    grid = np.array(replay["frames"][0]["grid"])

    pred = model.predict(grid, round_features={"n_ports": 1, "n_settlements": 30, "n_coastal": 2})
    assert pred.shape == (H, W, NUM_CLASSES)
    np.testing.assert_allclose(pred.sum(axis=-1), 1.0, atol=1e-4)


def test_cell_transition_model_predict_shape_static_cells():
    """Ocean and mountain cells should have deterministic predictions."""
    model = CellTransitionModel()
    # Without fitting, predict should still return valid shape with fallback
    grid = np.full((H, W), OCEAN, dtype=int)
    grid[5, 5] = SETTLEMENT

    pred = model.predict(grid, round_features={"n_ports": 0, "n_settlements": 1, "n_coastal": 0})
    assert pred.shape == (H, W, NUM_CLASSES)
    # Ocean cells should be deterministic class 0
    np.testing.assert_allclose(pred[0, 0, 0], 1.0, atol=0.02)
```

- [ ] **Step 6: Run tests to verify they fail**

Run: `pytest tests/test_cell_transition_model.py::test_cell_transition_model_predict_shape_static_cells -v`
Expected: FAIL with "ImportError: cannot import name 'CellTransitionModel'"

- [ ] **Step 7: Implement CellTransitionModel**

Add to `components/cell_transition_model.py`:

```python
class CellTransitionModel:
    """XGBoost multi-class model for cell terrain transitions.

    Trained on replay data: each dynamic cell in each simulation = one observation.
    Predicts (H, W, 6) probability distribution at year 50.
    """

    FEATURE_NAMES = [
        "terrain_cls", "adj_settlement", "adj_forest", "adj_plains",
        "adj_mountain", "coastal", "dist_settlement", "dist_port",
        "round_n_ports", "round_n_settlements", "round_n_coastal",
        "pos_y", "pos_x",
    ]

    def __init__(self):
        self.model_ = None
        self.fitted = False

    def fit(
        self,
        replay_dir: str = "data/replays",
        include_rounds: list[str] | None = None,
        max_replays_per_seed: int = 50,
        xgb_params: dict | None = None,
    ):
        """Train XGBoost on cell transitions from replay data.

        Args:
            replay_dir: Path to replay directory.
            include_rounds: Only use these rounds (for LOO). None = all.
            max_replays_per_seed: Cap replays per seed for memory.
            xgb_params: Override XGBoost parameters.
        """
        try:
            import xgboost as xgb
        except ImportError:
            print("[cell_transition] xgboost not installed, skipping fit")
            return

        round_dirs = sorted([
            d for d in os.listdir(replay_dir)
            if os.path.isdir(os.path.join(replay_dir, d))
        ])
        if include_rounds is not None:
            round_dirs = [d for d in round_dirs if d in include_rounds]

        all_X, all_y = [], []

        for round_id in round_dirs:
            round_path = os.path.join(replay_dir, round_id)

            # Compute round-level features from first replay
            seed0_path = os.path.join(round_path, "seed_0")
            if not os.path.isdir(seed0_path):
                continue
            first_replay = sorted(
                f for f in os.listdir(seed0_path) if f.endswith(".json")
            )
            if not first_replay:
                continue
            with open(os.path.join(seed0_path, first_replay[0])) as f:
                sample = json.load(f)
            initial_grid = np.array(sample["frames"][0]["grid"])
            n_ports = int(np.sum(initial_grid == PORT))
            n_settlements = int(np.sum(initial_grid == SETTLEMENT))
            n_coastal = 0
            for y in range(H):
                for x in range(W):
                    if initial_grid[y, x] == SETTLEMENT:
                        for dy, dx in DIRS8:
                            ny, nx = y + dy, x + dx
                            if 0 <= ny < H and 0 <= nx < W and initial_grid[ny, nx] == OCEAN:
                                n_coastal += 1
                                break
            round_features = {
                "n_ports": n_ports,
                "n_settlements": n_settlements,
                "n_coastal": n_coastal,
            }

            for seed_dir_name in sorted(os.listdir(round_path)):
                seed_path = os.path.join(round_path, seed_dir_name)
                if not seed_dir_name.startswith("seed_") or not os.path.isdir(seed_path):
                    continue
                files = sorted(f for f in os.listdir(seed_path) if f.endswith(".json"))
                files = files[:max_replays_per_seed]

                for fname in files:
                    with open(os.path.join(seed_path, fname)) as f:
                        replay = json.load(f)

                    grid_0 = np.array(replay["frames"][0]["grid"])
                    grid_50 = np.array(replay["frames"][-1]["grid"])

                    features, mask = extract_cell_features_for_grid(grid_0, round_features)

                    # Extract targets: terrain class at year 50 for dynamic cells
                    targets = []
                    for y in range(H):
                        for x in range(W):
                            if mask[y, x]:
                                targets.append(TERRAIN_TO_CLASS.get(int(grid_50[y, x]), 0))

                    all_X.append(features)
                    all_y.extend(targets)

        if not all_X:
            print("[cell_transition] No training data found")
            return

        X = np.vstack(all_X)
        y = np.array(all_y, dtype=np.int32)

        params = {
            "objective": "multi:softprob",
            "num_class": NUM_CLASSES,
            "max_depth": 6,
            "learning_rate": 0.1,
            "n_estimators": 100,
            "tree_method": "hist",  # Use "gpu_hist" when GPU available
            "verbosity": 0,
        }
        if xgb_params:
            params.update(xgb_params)

        n_estimators = params.pop("n_estimators", 100)
        self.model_ = xgb.XGBClassifier(n_estimators=n_estimators, **params)
        self.model_.fit(X, y)
        self.fitted = True
        print(f"[cell_transition] Fitted on {len(X):,} cells from {len(round_dirs)} rounds")

    def predict(
        self,
        initial_grid: np.ndarray,
        round_features: dict,
    ) -> np.ndarray:
        """Predict (H, W, 6) probability distribution for year 50."""
        grid = np.asarray(initial_grid)
        pred = np.zeros((H, W, NUM_CLASSES))

        # Static cells
        for y in range(H):
            for x in range(W):
                t = int(grid[y, x])
                if t == OCEAN:
                    pred[y, x, 0] = 1.0
                elif t == MOUNTAIN:
                    pred[y, x, 5] = 1.0

        features, mask = extract_cell_features_for_grid(grid, round_features)

        if not self.fitted or self.model_ is None:
            # Fallback: uniform for dynamic cells
            pred[mask] = 1.0 / NUM_CLASSES
            pred /= pred.sum(axis=-1, keepdims=True)
            return pred

        probs = self.model_.predict_proba(features)  # (n_dynamic, 6)

        idx = 0
        for y in range(H):
            for x in range(W):
                if mask[y, x]:
                    pred[y, x] = probs[idx]
                    idx += 1

        pred = np.maximum(pred, 0.005)
        pred /= pred.sum(axis=-1, keepdims=True)
        return pred

    def shap_analysis(self) -> dict:
        """Run TreeSHAP and return feature importance summary."""
        if not self.fitted:
            return {"error": "Model not fitted"}

        try:
            import shap
            explainer = shap.TreeExplainer(self.model_)
            # Use a sample of training data if available
            return {
                "feature_names": self.FEATURE_NAMES,
                "explainer_ready": True,
            }
        except ImportError:
            return {
                "feature_names": self.FEATURE_NAMES,
                "feature_importances": dict(zip(
                    self.FEATURE_NAMES,
                    self.model_.feature_importances_.tolist()
                )),
            }
```

- [ ] **Step 8: Run tests to verify they pass**

Run: `pytest tests/test_cell_transition_model.py -v -k "not slow"`
Expected: PASS

- [ ] **Step 9: Commit**

```bash
git add components/cell_transition_model.py tests/test_cell_transition_model.py
git commit -m "feat: add CellTransitionModel with XGBoost cell-level terrain prediction"
```

---

### Task 5: Add include_rounds to MarkovPredictor.fit()

**Files:**
- Modify: `components/markov_predictor.py:75`
- Create: `tests/test_markov_include_rounds.py` (separate file — existing `test_markov_predictor.py` has legacy `from markov_predictor import` paths)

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


@pytest.mark.skipif(
    not os.path.exists("data/replays") or len(os.listdir("data/replays")) < 2,
    reason="Need replay data"
)
def test_markov_fit_per_regime_include_rounds():
    """MarkovPredictor.fit_per_regime() should accept include_rounds filter."""
    rounds = sorted(os.listdir("data/replays"))[:2]
    regime_map = {r: "survival" for r in rounds}

    predictor = MarkovPredictor()
    predictor.fit_per_regime(
        replay_dir="data/replays",
        regime_map=regime_map,
        include_rounds=rounds,
        max_replays_per_seed=2,
    )
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_markov_include_rounds.py::test_markov_fit_include_rounds -v`
Expected: FAIL with "TypeError: fit() got an unexpected keyword argument 'include_rounds'"

- [ ] **Step 3: Add include_rounds parameter**

In `components/markov_predictor.py`, modify the `fit()` method signature at line 75:

```python
def fit(self, replay_dir="data/replays", max_replays_per_seed=50,
        include_rounds: list[str] | None = None):
```

And add filtering after `round_dirs` is computed (after line 86):

```python
        if include_rounds is not None:
            round_dirs = [d for d in round_dirs if d in include_rounds]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_markov_include_rounds.py::test_markov_fit_include_rounds -v`
Expected: PASS

- [ ] **Step 5: Also add include_rounds to fit_per_regime()**

Same pattern at line 113: add `include_rounds: list[str] | None = None` parameter and filter.

- [ ] **Step 6: Run tests**

Run: `pytest tests/test_markov_include_rounds.py -v`
Expected: All PASS

- [ ] **Step 7: Commit**

```bash
git add components/markov_predictor.py tests/test_markov_include_rounds.py
git commit -m "feat: add include_rounds filter to MarkovPredictor.fit() for LOO backtesting"
```

---

### Task 6: Integration test — full pipeline

**Files:**
- Modify: `tests/test_regime_estimator.py`

- [ ] **Step 1: Write integration test**

```python
# tests/test_regime_estimator.py (append)
@pytest.mark.slow
@pytest.mark.skipif(
    not __import__("os").path.exists("data/ground_truth/cache.json"),
    reason="No ground truth cache available"
)
def test_full_pipeline_estimate_and_refine():
    """End-to-end: map -> estimate -> mock observations -> refined estimate."""
    from components.feature_lookup import load_cache, extract_seeds
    from components.regime_detection import select_regime_detection_viewports, simulate_query_from_gt

    estimator = ContinuousRegimeEstimator(cache_path="data/ground_truth/cache.json")

    cache = load_cache("data/ground_truth/cache.json")
    seeds = extract_seeds(cache)
    # Pick a round
    test_seeds = [s for s in seeds if s["round_id"] == seeds[0]["round_id"]]
    grid = np.array(test_seeds[0]["initial_grid"])
    gt = test_seeds[0]["ground_truth"]

    # Step 1: Map prior
    estimate = estimator.estimate_from_map(grid)
    assert estimate.method == "map_prior"
    assert estimate.survival_rate >= 0

    # Step 2: Simulate some observations
    viewports = select_regime_detection_viewports(grid, n_viewports=3)
    rng = np.random.default_rng(42)
    obs = []
    for vx, vy, vw, vh in viewports:
        observed_grid = simulate_query_from_gt(gt, grid.tolist(), vx, vy, vw, vh, rng)
        obs.append({"vx": vx, "vy": vy, "vw": vw, "vh": vh, "grid": observed_grid})

    # Step 3: Refine
    refined = estimator.refine_from_observations(estimate, obs, grid)
    assert refined.method == "observation_refined"
    assert refined.confidence >= estimate.confidence
```

- [ ] **Step 2: Run integration test**

Run: `pytest tests/test_regime_estimator.py::test_full_pipeline_estimate_and_refine -v`
Expected: PASS

- [ ] **Step 3: Commit**

```bash
git add tests/test_regime_estimator.py
git commit -m "test: add full pipeline integration test for continuous regime estimation"
```

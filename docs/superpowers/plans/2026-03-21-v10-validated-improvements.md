# V10 Validated Improvements Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build V10Strategy incorporating class-aware floors (+3.57 pts), augmented cross-seed pooling (+0.96 pts), 2D regime kernel, and confidence-dependent Markov blending — as a clean strategy alongside V9.

**Architecture:** V10 is a clean rewrite following V9's pipeline structure with 5 phases: parameter-based regime estimation → regime detection queries → 2D-kernel-weighted feature lookup + Markov blend → observation queries with augmented cross-seed pooling → class-aware floor + normalize.

**Tech Stack:** Python 3.13, numpy, scipy, sklearn (Ridge), existing components (feature_lookup, regime_estimator, markov_predictor, post_processing).

**Spec:** `docs/superpowers/specs/2026-03-21-v10-validated-improvements-design.md`

---

## File Structure

### New files
- `components/class_aware_floor.py` — `enforce_class_aware_floor()` function
- `components/parameter_extractor.py` — `ParameterExtractor` class
- `strategies/v10_validated.py` — `V10Strategy` class
- `tests/test_class_aware_floor.py` — floor tests
- `tests/test_parameter_extractor.py` — parameter extraction tests
- `tests/test_strategy_v10.py` — V10 integration tests

### Modified files
- `components/markov_predictor.py` — add `fit_per_round()` and `predict_weighted()` methods
- `strategies/registry.py` — register V10Strategy

---

## Phase 1: Validated Quick Wins (class-aware floors)

### Task 1: Class-aware floor function

**Files:**
- Create: `components/class_aware_floor.py`
- Test: `tests/test_class_aware_floor.py`

- [ ] **Step 1: Write failing tests for class-aware floor**

```python
# tests/test_class_aware_floor.py
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.types import H, W, NUM_CLASSES, OCEAN, MOUNTAIN, SETTLEMENT, FOREST, PLAINS


def test_mountain_floor_is_zero_on_non_mountain():
    """Mountains should never appear where they weren't initially."""
    from components.class_aware_floor import enforce_class_aware_floor

    pred = np.full((H, W, NUM_CLASSES), 1.0 / NUM_CLASSES)
    grid = np.full((H, W), PLAINS, dtype=int)
    grid[0, 0] = MOUNTAIN  # one mountain cell

    result = enforce_class_aware_floor(pred, grid)

    # Non-mountain cells should have 0 probability for mountain class (5)
    assert result[5, 5, 5] == 0.0, f"Mountain prob should be 0, got {result[5, 5, 5]}"
    # The actual mountain cell can keep its mountain probability
    assert result[0, 0, 5] > 0.0


def test_port_floor_zero_on_non_coastal():
    """Ports should have zero floor on cells not adjacent to ocean."""
    from components.class_aware_floor import enforce_class_aware_floor

    pred = np.full((H, W, NUM_CLASSES), 1.0 / NUM_CLASSES)
    grid = np.full((H, W), PLAINS, dtype=int)
    # No ocean anywhere -> no cell is coastal
    grid[0, :] = OCEAN  # top row is ocean -> row 1 is coastal

    result = enforce_class_aware_floor(pred, grid)

    # Interior cell (20,20) has no ocean neighbors -> port floor should be 0
    assert result[20, 20, 2] == 0.0, f"Port prob should be 0 inland, got {result[20, 20, 2]}"
    # Coastal cell (1,5) is adjacent to ocean row -> port floor should be > 0
    assert result[1, 5, 2] > 0.0


def test_distributions_sum_to_one():
    """After floor enforcement, distributions must still sum to 1."""
    from components.class_aware_floor import enforce_class_aware_floor

    pred = np.random.dirichlet([1] * NUM_CLASSES, size=(H, W))
    grid = np.full((H, W), SETTLEMENT, dtype=int)
    grid[0, :] = OCEAN
    grid[1, :] = MOUNTAIN

    result = enforce_class_aware_floor(pred, grid)
    sums = result.sum(axis=-1)
    np.testing.assert_allclose(sums, 1.0, atol=1e-6)


def test_settlement_and_ruin_floors_applied():
    """Settlement, ruin, forest classes should have small positive floors on dynamic cells."""
    from components.class_aware_floor import enforce_class_aware_floor

    # Start with all prob on class 0
    pred = np.zeros((H, W, NUM_CLASSES))
    pred[:, :, 0] = 1.0
    grid = np.full((H, W), SETTLEMENT, dtype=int)

    result = enforce_class_aware_floor(pred, grid)

    # Settlement (1), ruin (3), forest (4) should have floor > 0
    assert result[5, 5, 1] >= 0.005
    assert result[5, 5, 3] >= 0.005
    assert result[5, 5, 4] >= 0.005
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_class_aware_floor.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'components.class_aware_floor'`

- [ ] **Step 3: Implement class-aware floor**

```python
# components/class_aware_floor.py
"""Class-aware probability floor enforcement.

Validated improvement: +3.57 pts in LOO backtest (all 14 rounds positive).
Key insight: mountains never appear where they weren't initially (floor=0 for class 5),
and ports only appear on ocean-adjacent cells (floor=0 for class 2 inland).
"""
import numpy as np

from core.types import H, W, NUM_CLASSES, OCEAN, MOUNTAIN, DIRS8

# Per-class floors derived from empirical analysis of ground truth
CLASS_FLOORS = np.array([0.01, 0.005, 0.005, 0.005, 0.005, 0.0])


def enforce_class_aware_floor(
    pred: np.ndarray,
    initial_grid: np.ndarray | list,
) -> np.ndarray:
    """Apply per-class floors with context awareness.

    Args:
        pred: (H, W, 6) prediction array.
        initial_grid: (H, W) initial terrain grid (ndarray or list-of-lists).

    Returns:
        (H, W, 6) array with floors applied and renormalized.
    """
    grid = np.asarray(initial_grid)
    result = pred.copy()

    # Precompute coastal mask (has ocean in 8-directional neighbors)
    coastal = np.zeros((H, W), dtype=bool)
    for y in range(H):
        for x in range(W):
            for dy, dx in DIRS8:
                ny, nx = y + dy, x + dx
                if 0 <= ny < H and 0 <= nx < W and grid[ny, nx] == OCEAN:
                    coastal[y, x] = True
                    break

    for y in range(H):
        for x in range(W):
            floors = CLASS_FLOORS.copy()

            # Mountain (class 5): floor=0 unless cell is initially mountain
            if grid[y, x] != MOUNTAIN:
                floors[5] = 0.0

            # Port (class 2): floor=0 unless cell is ocean-adjacent
            if not coastal[y, x]:
                floors[2] = 0.0

            result[y, x] = np.maximum(result[y, x], floors)

    # Renormalize
    row_sums = result.sum(axis=-1, keepdims=True)
    row_sums = np.maximum(row_sums, 1e-10)
    result /= row_sums

    return result
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_class_aware_floor.py -v`
Expected: All 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add components/class_aware_floor.py tests/test_class_aware_floor.py
git commit -m "feat: add class-aware probability floor (+3.57 pts validated)"
```

---

## Phase 1.5: Sync Full Replay Data from GCS (run in parallel with Phase 1)

### Task 1.5: Pull missing replays and extract parameters on GCP

Local replay data has 14 rounds with 40-90 replays/seed. GCS has 16 rounds with 80-200+ replays/seed (11K+ files total at `gs://astar-island-data/replays/`). The 2D regime kernel needs robust per-round parameter estimates from the full dataset.

- [ ] **Step 1: Sync missing rounds locally (or verify GCS access)**

```bash
python gcs_data.py pull replays
```

Or if running on a GCP VM with bucket access:
```bash
gsutil -m rsync -r gs://astar-island-data/replays/ data/replays/
```

This pulls all 16 rounds. Verify with:
```bash
ls data/replays/ | wc -l  # should be 16
for d in data/replays/*/; do echo "$(basename $d): $(find $d -name '*.json' | wc -l) files"; done
```

- [ ] **Step 2: Run full parameter extraction on GCP (optional, for maximum robustness)**

If running on a GCP VM (recommended for the full 11K replays):

```bash
python -c "
import sys; sys.path.insert(0, '.')
from components.parameter_extractor import ParameterExtractor
import json

ext = ParameterExtractor(replay_dir='data/replays')
ext.fit(max_replays_per_seed=200)  # use ALL replays

# Save results as compact JSON for local use
results = {}
for rid, (surv, wealth) in ext.get_all_vectors().items():
    results[rid] = {'survival_rate': surv, 'wealth_port': wealth}

with open('data/regime_parameters.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f'Extracted parameters for {len(results)} rounds')
for rid, params in sorted(results.items()):
    print(f'  {rid[:8]}: surv={params[\"survival_rate\"]:.3f}, wealth={params[\"wealth_port\"]:.3f}')
"
```

Upload results to GCS for local access:
```bash
gsutil cp data/regime_parameters.json gs://astar-island-data/configs/regime_parameters.json
```

- [ ] **Step 3: Add `regime_parameters.json` loading to ParameterExtractor**

Add a class method to load pre-computed parameters instead of re-extracting from replays:

```python
@classmethod
def from_json(cls, path: str = "data/regime_parameters.json") -> "ParameterExtractor":
    """Load pre-computed parameters from JSON (avoids re-reading all replays)."""
    import json
    ext = cls()
    with open(path) as f:
        data = json.load(f)
    for rid, params in data.items():
        ext.round_params[rid] = (params["survival_rate"], params["wealth_port"])
    wealth_values = [w for _, w in ext.round_params.values() if w is not None]
    ext._default_wealth = float(np.mean(wealth_values)) if wealth_values else -0.27
    return ext
```

This means V10 can use pre-computed parameters (fast startup) or extract from replays on the fly (for GCP backtest runs).

- [ ] **Step 4: Commit**

```bash
git add components/parameter_extractor.py
git commit -m "feat: add JSON loading for pre-computed regime parameters"
```

---

## Phase 2: Parameter Extractor

### Task 2: Build ParameterExtractor

**Files:**
- Create: `components/parameter_extractor.py`
- Test: `tests/test_parameter_extractor.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_parameter_extractor.py
import numpy as np
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


def _make_replay(settlements, n_frames=51):
    """Create a minimal replay dict with settlement trajectories."""
    frames = []
    for t in range(n_frames):
        frame_settlements = []
        for s in settlements:
            alive = s.get("alive_at", lambda t: True)(t)
            frame_settlements.append({
                "x": s["x"], "y": s["y"], "owner_id": 0,
                "population": 100 if alive else 0,
                "food": 50 if alive else 0,
                "wealth": s.get("wealth_fn", lambda t: -0.3 * t)(t),
                "defense": 10 if alive else 0,
                "alive": alive,
                "has_port": s.get("has_port", False),
            })
        grid = [[10] * 5 for _ in range(5)]  # 5x5 ocean
        for s in frame_settlements:
            grid[s["y"]][s["x"]] = 1
        frames.append({"grid": grid, "settlements": frame_settlements})
    return {"frames": frames, "sim_seed": "test", "round_id": "test", "seed_index": 0}


def _setup_replay_dir(tmp_dir, round_id, replays):
    """Write replay files to disk."""
    for seed_idx in range(len(replays)):
        seed_dir = os.path.join(tmp_dir, round_id, f"seed_{seed_idx}")
        os.makedirs(seed_dir, exist_ok=True)
        for i, replay in enumerate(replays[seed_idx]):
            with open(os.path.join(seed_dir, f"replay_{i}.json"), "w") as f:
                json.dump(replay, f)


def test_extractor_computes_survival_rate():
    from components.parameter_extractor import ParameterExtractor

    # Round with 2 settlements: one survives, one dies at frame 25
    settlements = [
        {"x": 1, "y": 1, "has_port": False, "alive_at": lambda t: True},
        {"x": 2, "y": 2, "has_port": False, "alive_at": lambda t: t < 25},
    ]
    replay = _make_replay(settlements)

    with tempfile.TemporaryDirectory() as tmp:
        _setup_replay_dir(tmp, "round_a", [[replay]])
        ext = ParameterExtractor(replay_dir=tmp)
        ext.fit()

        surv, wealth = ext.get_regime_vector("round_a")
        assert 0.4 <= surv <= 0.6, f"Expected ~0.5 survival, got {surv}"


def test_extractor_computes_wealth_port():
    from components.parameter_extractor import ParameterExtractor

    # Port settlement with known wealth trajectory
    settlements = [
        {"x": 1, "y": 1, "has_port": True,
         "wealth_fn": lambda t: 100 - 2 * t,  # loses 2/year -> -2.0 rate
         "alive_at": lambda t: True},
    ]
    replay = _make_replay(settlements)

    with tempfile.TemporaryDirectory() as tmp:
        _setup_replay_dir(tmp, "round_b", [[replay]])
        ext = ParameterExtractor(replay_dir=tmp)
        ext.fit()

        _, wealth = ext.get_regime_vector("round_b")
        assert -2.5 <= wealth <= -1.5, f"Expected ~-2.0 wealth rate, got {wealth}"


def test_extractor_default_wealth_for_no_ports():
    from components.parameter_extractor import ParameterExtractor

    # Round with no ports
    settlements = [
        {"x": 1, "y": 1, "has_port": False, "alive_at": lambda t: True},
    ]
    replay = _make_replay(settlements)

    # Another round WITH ports
    port_settlements = [
        {"x": 1, "y": 1, "has_port": True,
         "wealth_fn": lambda t: 100 - t,
         "alive_at": lambda t: True},
    ]
    port_replay = _make_replay(port_settlements)

    with tempfile.TemporaryDirectory() as tmp:
        _setup_replay_dir(tmp, "no_ports", [[replay]])
        _setup_replay_dir(tmp, "has_ports", [[port_replay]])
        ext = ParameterExtractor(replay_dir=tmp)
        ext.fit()

        _, wealth = ext.get_regime_vector("no_ports")
        # Should use default (mean of other rounds)
        assert wealth == ext.default_wealth_port()


def test_extractor_excludes_rounds():
    from components.parameter_extractor import ParameterExtractor

    settlements = [{"x": 1, "y": 1, "has_port": False, "alive_at": lambda t: True}]
    replay = _make_replay(settlements)

    with tempfile.TemporaryDirectory() as tmp:
        _setup_replay_dir(tmp, "round_a", [[replay]])
        _setup_replay_dir(tmp, "round_b", [[replay]])
        ext = ParameterExtractor(replay_dir=tmp)
        ext.fit(exclude_rounds=["round_a"])

        assert "round_b" in ext.get_all_vectors()
        assert "round_a" not in ext.get_all_vectors()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_parameter_extractor.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'components.parameter_extractor'`

- [ ] **Step 3: Implement ParameterExtractor**

```python
# components/parameter_extractor.py
"""Extract hidden simulator parameters from replay settlement trajectories.

Uses replay data (51-frame simulations with settlement stats) to measure
per-round hidden parameters: survival_rate and wealth_port.

These form the 2D regime vector for kernel-weighted feature lookup in V10.
Validated by Workstream A: 3 independent hidden dimensions exist (PC1=48.9%,
PC2=18.3%), wealth_port is nearly uncorrelated with survival rate (r=-0.076).
"""
from __future__ import annotations

import json
import logging
import os

import numpy as np

logger = logging.getLogger(__name__)


def _extract_settlement_trajectories(replay: dict) -> list[dict]:
    """Extract per-settlement time series from replay frames.

    Inlined from fetch_replays.py to avoid import path issues.
    """
    frames = replay["frames"]
    initial_settlements = frames[0]["settlements"]

    trajectories = []
    for s in initial_settlements:
        traj = {
            "x": s["x"], "y": s["y"], "owner_id": s.get("owner_id", 0),
            "population": [], "food": [], "wealth": [],
            "defense": [], "alive": [], "has_port": [],
        }
        trajectories.append(traj)

    for frame in frames:
        frame_settl = {(s["x"], s["y"]): s for s in frame["settlements"]}
        for traj in trajectories:
            key = (traj["x"], traj["y"])
            if key in frame_settl:
                s = frame_settl[key]
                traj["population"].append(s["population"])
                traj["food"].append(s["food"])
                traj["wealth"].append(s["wealth"])
                traj["defense"].append(s["defense"])
                traj["alive"].append(s["alive"])
                traj["has_port"].append(s["has_port"])
            else:
                traj["population"].append(0)
                traj["food"].append(0)
                traj["wealth"].append(0)
                traj["defense"].append(0)
                traj["alive"].append(False)
                traj["has_port"].append(False)

    return trajectories


class ParameterExtractor:
    """Extract hidden simulator parameters from replay data.

    For each round, loads replay settlement trajectories and computes:
    - survival_rate: fraction of initial settlements alive at frame 50
    - wealth_port: mean per-year wealth change at port settlements
    """

    def __init__(self, replay_dir: str = "data/replays"):
        self.replay_dir = replay_dir
        self.round_params: dict[str, tuple[float, float]] = {}
        self._default_wealth: float | None = None

    def fit(self, exclude_rounds: list[str] | None = None, max_replays_per_seed: int = 20) -> None:
        """Extract parameters from all available replay rounds.

        Args:
            exclude_rounds: Round IDs to skip (for LOO evaluation).
            max_replays_per_seed: Max replays to load per seed (for speed).
        """
        exclude = set(exclude_rounds or [])
        self.round_params = {}

        if not os.path.isdir(self.replay_dir):
            logger.warning("Replay dir %s not found", self.replay_dir)
            return

        for round_id in sorted(os.listdir(self.replay_dir)):
            round_dir = os.path.join(self.replay_dir, round_id)
            if not os.path.isdir(round_dir) or round_id in exclude:
                continue

            surv_rates = []
            wealth_ports = []

            for seed_name in sorted(os.listdir(round_dir)):
                seed_dir = os.path.join(round_dir, seed_name)
                if not os.path.isdir(seed_dir):
                    continue

                replay_files = sorted(
                    f for f in os.listdir(seed_dir) if f.endswith(".json")
                )[:max_replays_per_seed]

                for fname in replay_files:
                    try:
                        with open(os.path.join(seed_dir, fname)) as f:
                            replay = json.load(f)
                    except (json.JSONDecodeError, OSError):
                        continue

                    if not replay.get("frames") or len(replay["frames"]) < 2:
                        continue

                    trajectories = _extract_settlement_trajectories(replay)
                    if not trajectories:
                        continue

                    # Survival rate: fraction alive at last frame
                    n_alive = sum(1 for t in trajectories if t["alive"][-1])
                    surv_rates.append(n_alive / len(trajectories))

                    # Wealth at port settlements
                    for t in trajectories:
                        if t["has_port"] and len(t["has_port"]) > 0 and t["has_port"][0]:
                            w0 = t["wealth"][0]
                            w_final = t["wealth"][-1]
                            n_years = len(t["wealth"]) - 1
                            if n_years > 0:
                                wealth_ports.append((w_final - w0) / n_years)

            if surv_rates:
                mean_surv = float(np.mean(surv_rates))
                mean_wealth = float(np.mean(wealth_ports)) if wealth_ports else None
                self.round_params[round_id] = (mean_surv, mean_wealth)

        # Compute default wealth_port (mean across rounds that have port data)
        wealth_values = [w for _, w in self.round_params.values() if w is not None]
        self._default_wealth = float(np.mean(wealth_values)) if wealth_values else -0.27

        # Fill in missing wealth_port with default
        for rid, (surv, wealth) in list(self.round_params.items()):
            if wealth is None:
                self.round_params[rid] = (surv, self._default_wealth)

    def get_regime_vector(self, round_id: str) -> tuple[float, float]:
        """Return (survival_rate, wealth_port) for a round."""
        if round_id not in self.round_params:
            raise KeyError(f"Round {round_id} not found. Available: {list(self.round_params.keys())}")
        return self.round_params[round_id]

    def get_all_vectors(self) -> dict[str, tuple[float, float]]:
        """Return all round parameter vectors."""
        return dict(self.round_params)

    def default_wealth_port(self) -> float:
        """Mean wealth_port across all rounds (fallback for rounds without replays)."""
        return self._default_wealth if self._default_wealth is not None else -0.27
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_parameter_extractor.py -v`
Expected: All 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add components/parameter_extractor.py tests/test_parameter_extractor.py
git commit -m "feat: add ParameterExtractor for 2D regime estimation from replays"
```

---

## Phase 3: MarkovPredictor Extensions

### Task 3: Add per-round weighted prediction to MarkovPredictor

**Files:**
- Modify: `components/markov_predictor.py`
- Test: existing `tests/` or inline test

- [ ] **Step 1: Write failing test for `fit_per_round` and `predict_weighted`**

```python
# tests/test_markov_weighted.py
import numpy as np
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.types import OCEAN, SETTLEMENT, PLAINS, FOREST, H, W


def _make_replay_file(grid, final_grid):
    """Create a minimal replay with 2 frames (initial + final)."""
    frames = [
        {"grid": grid.tolist(), "settlements": []},
        {"grid": final_grid.tolist(), "settlements": []},
    ]
    return {"frames": frames}


def test_fit_per_round_stores_round_transitions():
    from components.markov_predictor import MarkovPredictor

    # Use 40x40 grids to match _cell_context's hardcoded W=40, H=40
    grid = np.full((H, W), OCEAN, dtype=int)
    grid[20, 20] = SETTLEMENT
    final = grid.copy()
    final[20, 20] = PLAINS  # settlement died

    with tempfile.TemporaryDirectory() as tmp:
        rd = os.path.join(tmp, "round_a", "seed_0")
        os.makedirs(rd)
        with open(os.path.join(rd, "replay_0.json"), "w") as f:
            json.dump(_make_replay_file(grid, final), f)

        pred = MarkovPredictor()
        pred.fit_per_round(replay_dir=tmp)

        assert "round_a" in pred.round_transitions
        assert len(pred.round_transitions["round_a"]) > 0


def test_predict_weighted_returns_valid_distribution():
    from components.markov_predictor import MarkovPredictor

    # Use 40x40 grids to match _cell_context's hardcoded W=40, H=40
    grid = np.full((H, W), OCEAN, dtype=int)
    grid[20, 20] = SETTLEMENT
    grid[20, 21] = SETTLEMENT
    final = grid.copy()

    with tempfile.TemporaryDirectory() as tmp:
        rd = os.path.join(tmp, "round_a", "seed_0")
        os.makedirs(rd)
        with open(os.path.join(rd, "replay_0.json"), "w") as f:
            json.dump(_make_replay_file(grid, final), f)

        pred = MarkovPredictor()
        pred.fit_per_round(replay_dir=tmp)

        result = pred.predict_weighted(grid, {"round_a": 1.0})
        assert result is not None
        assert result.shape == (H, W, 6)
        sums = result.sum(axis=-1)
        np.testing.assert_allclose(sums, 1.0, atol=0.01)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_markov_weighted.py -v`
Expected: FAIL — `AttributeError: 'MarkovPredictor' object has no attribute 'fit_per_round'`

- [ ] **Step 3: Implement `fit_per_round` and `predict_weighted`**

Add to `components/markov_predictor.py` (after existing `fit` method):

```python
    def fit_per_round(self, replay_dir="data/replays", max_replays_per_seed=50,
                      include_rounds: list[str] | None = None):
        """Build per-round transition matrices for weighted prediction.

        Stores self.round_transitions[round_id][context_key] = (6, 6) count matrix.
        """
        self.round_transitions = {}

        if not os.path.isdir(replay_dir):
            return

        for round_id in sorted(os.listdir(replay_dir)):
            round_dir = os.path.join(replay_dir, round_id)
            if not os.path.isdir(round_dir):
                continue
            if include_rounds is not None and round_id not in include_rounds:
                continue

            counts = defaultdict(lambda: np.zeros((NUM_CLASSES, NUM_CLASSES)))

            for seed_name in sorted(os.listdir(round_dir)):
                seed_dir = os.path.join(round_dir, seed_name)
                if not os.path.isdir(seed_dir):
                    continue

                replay_files = sorted(
                    f for f in os.listdir(seed_dir) if f.endswith(".json")
                )[:max_replays_per_seed]

                for fname in replay_files:
                    try:
                        with open(os.path.join(seed_dir, fname)) as f:
                            data = json.load(f)
                    except (json.JSONDecodeError, OSError):
                        continue

                    frames = data.get("frames", [])
                    if len(frames) < 2:
                        continue

                    initial_grid = frames[0]["grid"]
                    for fi in range(len(frames) - 1):
                        grid_a = frames[fi]["grid"]
                        grid_b = frames[fi + 1]["grid"]
                        for y in range(len(grid_a)):
                            for x in range(len(grid_a[0])):
                                ctx = _cell_context(initial_grid, x, y)
                                if ctx is None:
                                    continue
                                cls_a = TERRAIN_TO_CLASS.get(grid_a[y][x], 0)
                                cls_b = TERRAIN_TO_CLASS.get(grid_b[y][x], 0)
                                counts[ctx][cls_a, cls_b] += 1

            if counts:
                # Normalize to transition probabilities
                matrices = {}
                for ctx, count_matrix in counts.items():
                    row_sums = count_matrix.sum(axis=1, keepdims=True)
                    row_sums = np.maximum(row_sums, 1e-10)
                    matrices[ctx] = count_matrix / row_sums
                self.round_transitions[round_id] = matrices

        self.fitted = True

    def predict_weighted(self, initial_grid, round_weights: dict[str, float],
                         n_steps: int = 50) -> np.ndarray | None:
        """Predict using weighted combination of per-round transition matrices.

        Args:
            initial_grid: 2D grid (list-of-lists or ndarray).
            round_weights: {round_id: weight} for blending per-round matrices.
            n_steps: Number of simulation steps (default 50).

        Returns:
            (H, W, 6) prediction array, or None if no data.
        """
        if not self.round_transitions:
            return None

        grid = initial_grid if isinstance(initial_grid, list) else initial_grid.tolist()
        h = len(grid)
        w = len(grid[0]) if h > 0 else 0

        result = np.zeros((h, w, NUM_CLASSES))

        for y in range(h):
            for x in range(w):
                ctx = _cell_context(grid, x, y)
                if ctx is None:
                    # Static cell
                    cls = TERRAIN_TO_CLASS.get(grid[y][x], 0)
                    result[y, x, cls] = 1.0
                    continue

                # Weighted average of per-round matrices for this context
                weighted_matrix = np.zeros((NUM_CLASSES, NUM_CLASSES))
                total_weight = 0.0
                for rid, w_r in round_weights.items():
                    if rid in self.round_transitions and ctx in self.round_transitions[rid]:
                        weighted_matrix += w_r * self.round_transitions[rid][ctx]
                        total_weight += w_r

                if total_weight < 1e-10:
                    result[y, x, 0] = 1.0
                    continue

                weighted_matrix /= total_weight

                # Raise to n_steps power
                P = np.linalg.matrix_power(
                    weighted_matrix.astype(np.float64), n_steps
                )

                initial_cls = TERRAIN_TO_CLASS.get(grid[y][x], 0)
                result[y, x] = P[initial_cls]

        return result
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_markov_weighted.py -v`
Expected: All 2 tests PASS

**Performance notes for implementer:**
- `fit_per_round` is expensive (~2 min for full dataset). Call it ONCE during V10 strategy init, NOT inside `predict()`. Per-round matrices are round-specific — the 2D kernel weights handle round exclusion per fold.
- `predict_weighted` should cache `matrix_power(P, 50)` per context key (~96 unique keys) to avoid redundant computation across the ~1600 dynamic cells.

- [ ] **Step 5: Run existing Markov tests for regression**

Run: `python -m pytest tests/ -k markov -v`
Expected: All existing tests still PASS

- [ ] **Step 6: Commit**

```bash
git add components/markov_predictor.py tests/test_markov_weighted.py
git commit -m "feat: add per-round weighted prediction to MarkovPredictor"
```

---

## Phase 4: V10Strategy

### Task 4: Build V10Strategy with all validated improvements

**Files:**
- Create: `strategies/v10_validated.py`
- Test: `tests/test_strategy_v10.py`

- [ ] **Step 1: Write failing integration tests**

```python
# tests/test_strategy_v10.py
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from core.types import H, W, NUM_CLASSES, PredictionResult, OCEAN, SETTLEMENT, MOUNTAIN


def _make_mock_query_fn():
    """Return a mock query function."""
    def query_fn(round_id, seed_index, vx, vy, vw, vh):
        grid = [[11] * vw for _ in range(vh)]  # plains
        if vh > 0 and vw > 0:
            grid[0][0] = 1  # one settlement
        return {"grid": grid}
    return query_fn


def test_v10_returns_prediction_result():
    """V10Strategy.predict() should return a valid PredictionResult."""
    from strategies.v10_validated import V10Strategy

    strategy = V10Strategy(regime_dims=1)  # 1D fallback for test without replays
    initial_states = [{"grid": [[OCEAN] * W for _ in range(H)]} for _ in range(5)]
    for state in initial_states:
        state["grid"][5][5] = SETTLEMENT
        state["grid"][6][6] = SETTLEMENT

    result = strategy.predict(
        round_id="test",
        initial_states=initial_states,
        query_fn=_make_mock_query_fn(),
        budget=50,
    )

    assert isinstance(result, PredictionResult)
    assert len(result.predictions) == 5
    for pred in result.predictions:
        assert pred.shape == (H, W, NUM_CLASSES)
        sums = pred.sum(axis=-1)
        np.testing.assert_allclose(sums, 1.0, atol=0.02)


def test_v10_has_zero_mountain_floor():
    """V10 should never predict mountain on non-mountain cells."""
    from strategies.v10_validated import V10Strategy

    strategy = V10Strategy(regime_dims=1)
    initial_states = [{"grid": [[11] * W for _ in range(H)]} for _ in range(5)]
    for state in initial_states:
        state["grid"][5][5] = SETTLEMENT

    result = strategy.predict(
        round_id="test",
        initial_states=initial_states,
        query_fn=_make_mock_query_fn(),
        budget=50,
    )

    for pred in result.predictions:
        # No cell should predict mountain (class 5) since no mountains in grid
        assert pred[:, :, 5].max() == 0.0, f"Mountain predicted where none exist: max={pred[:,:,5].max()}"


def test_v10_metadata_contains_markov_weight():
    """V10 should report the computed markov_weight in metadata."""
    from strategies.v10_validated import V10Strategy

    strategy = V10Strategy(regime_dims=1)
    initial_states = [{"grid": [[OCEAN] * W for _ in range(H)]} for _ in range(5)]
    for state in initial_states:
        state["grid"][5][5] = SETTLEMENT

    result = strategy.predict(
        round_id="test",
        initial_states=initial_states,
        query_fn=_make_mock_query_fn(),
        budget=50,
    )

    assert "markov_weight" in result.metadata
    assert isinstance(result.metadata["markov_weight"], float)


def test_v10_2d_kernel_weights():
    """The 2D kernel should produce different weights than 1D when wealth differs."""
    from strategies.v10_validated import V10Strategy

    # Two rounds: same survival but different wealth_port
    est = (0.30, -0.20)
    train = {
        "round_a": (0.30, -0.20),  # identical
        "round_b": (0.30, -0.35),  # same survival, different wealth
    }

    weight_a = V10Strategy._compute_2d_regime_weights(est, train, (0.10, 0.05))
    # round_a should have higher weight (closer in 2D space)
    assert weight_a["round_a"] > weight_a["round_b"]


def test_v10_markov_weight_varies_with_confidence():
    """Higher confidence should produce lower Markov weight."""
    from strategies.v10_validated import V10Strategy

    s = V10Strategy(markov_base=0.15, markov_uncertainty_bonus=0.20, regime_dims=1)
    w_high_conf = s._compute_markov_weight(confidence=0.9)
    w_low_conf = s._compute_markov_weight(confidence=0.3)
    assert w_low_conf > w_high_conf, f"Low conf ({w_low_conf}) should > high conf ({w_high_conf})"


def test_v10_backward_compat_with_v9_params():
    """V10 with V9-like params should still produce valid results."""
    from strategies.v10_validated import V10Strategy

    # V9-like params: 1D regime, fixed Markov weight, no pooling
    strategy = V10Strategy(
        regime_dims=1,
        markov_base=0.25,
        markov_uncertainty_bonus=0.0,
        cross_seed_weight=0.0,
    )
    initial_states = [{"grid": [[OCEAN] * W for _ in range(H)]} for _ in range(5)]
    for state in initial_states:
        state["grid"][5][5] = SETTLEMENT
        state["grid"][6][6] = SETTLEMENT

    result = strategy.predict(
        round_id="test",
        initial_states=initial_states,
        query_fn=_make_mock_query_fn(),
        budget=50,
    )

    assert isinstance(result, PredictionResult)
    for pred in result.predictions:
        assert pred.shape == (H, W, NUM_CLASSES)
        sums = pred.sum(axis=-1)
        np.testing.assert_allclose(sums, 1.0, atol=0.02)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_strategy_v10.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'strategies.v10_validated'`

- [ ] **Step 3a: Create V10Strategy skeleton**

Create `strategies/v10_validated.py`. Start with the class definition, constructor, and class attributes. Use V9 (`strategies/v9_continuous.py`) as the structural template.

```python
class V10Strategy(Strategy):
    """V10: Empirically validated improvements over V9.

    Changes from V9:
    - Class-aware floors (+3.57 pts validated)
    - Augmented cross-seed pooling (+0.96 pts validated)
    - 2D regime kernel using (survival_rate, wealth_port)
    - Confidence-dependent Markov blend weight
    - Regime detection observations reused in Dirichlet update
    """

    name = "v10_validated"
    description = (
        "V10: class-aware floors + cross-seed pooling + 2D regime kernel + "
        "confidence-dependent Markov. Empirically validated improvements."
    )

    def __init__(self, bandwidth=(0.10, 0.05), markov_base=0.15,
                 markov_uncertainty_bonus=0.20, regime_dims=2,
                 cross_seed_weight=0.5, tune_hyperparams=False, **kwargs):
        super().__init__(**kwargs)
        self.bandwidth = bandwidth
        self.markov_base = markov_base
        self.markov_uncertainty_bonus = markov_uncertainty_bonus
        self.regime_dims = regime_dims
        self.cross_seed_weight = cross_seed_weight
        self.tune_hyperparams = tune_hyperparams
```

- [ ] **Step 3b: Implement helper methods**

Add to `strategies/v10_validated.py`:

1. `_compute_markov_weight(self, confidence: float) -> float` — returns `self.markov_base + self.markov_uncertainty_bonus * (1 - confidence)`

2. `@staticmethod _compute_2d_regime_weights(est_vector, train_vectors, bandwidths)` — returns `dict[str, float]` with per-round Gaussian kernel weights. When `regime_dims=1`, set `bandwidths[1]` to `float('inf')` so the wealth dimension is ignored.

3. `_augmented_dirichlet_update(self, prior, obs_counts, observed, grid, confidence, lookup_counts, all_seed_obs_counts, all_seed_observed)` — same as V9's `_adaptive_dirichlet_update` but additionally:
   - Build cross-seed pool: `feature_key → total obs counts from all seeds`
   - For each directly observed cell, add `self.cross_seed_weight` × cross-seed counts from other seeds sharing the same key
   - Apply Dirichlet update with augmented counts

- [ ] **Step 3c: Implement predict() method**

Copy V9's `predict()` structure and apply these 5 specific modifications:

1. **Phase 1:** After `MapPriorModel` estimate, also instantiate `ParameterExtractor` for wealth_port. Wrap in try/except — if no replay data, fall back to `default_wealth_port()`. Build the 2D regime vector: `(est_surv, wealth_port)`.

2. **Phase 2:** Initialize `seed_obs_counts[0]` and `seed_observed[0]` BEFORE detection queries. After each detection query, call `_accumulate_observations()` on `seed_obs_counts[0]` and `seed_observed[0]` so these observations are available in Phase 4.

3. **Phase 3:** Replace V9's 1D kernel loop with `_compute_2d_regime_weights()`. Use the returned per-round weights for both `build_feature_lookup(seeds, weights=...)` and `predictor.predict_weighted(grid, round_weights)`. Compute `_compute_markov_weight(confidence)` instead of fixed `self.markov_weight`.

4. **Phase 4:** After all observation queries, call `_augmented_dirichlet_update()` passing `all_seed_obs_counts` and `all_seed_observed` lists instead of V9's `_adaptive_dirichlet_update()`.

5. **Phase 5:** Replace `enforce_floor()` + `normalize()` with `enforce_class_aware_floor()` from `components.class_aware_floor`.

The predict() return should include `metadata` with `markov_weight`, `wealth_port`, `bandwidths`, and `confidence`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_strategy_v10.py -v`
Expected: All 3 tests PASS

- [ ] **Step 5: Commit**

```bash
git add strategies/v10_validated.py tests/test_strategy_v10.py
git commit -m "feat: add V10Strategy with class-aware floors, cross-seed pooling, 2D kernel"
```

---

## Phase 5: Registration and Backtest

### Task 5: Register V10 and run backtest

**Files:**
- Modify: `strategies/registry.py`

- [ ] **Step 1: Register V10Strategy**

Add to `strategies/registry.py` inside `_all_strategy_classes()`, after the V9 block:

```python
    try:
        from strategies.v10_validated import V10Strategy
        classes.append(V10Strategy)
    except ImportError:
        pass
```

- [ ] **Step 2: Run all tests to check for regressions**

Run: `python -m pytest tests/ -v --timeout=60`
Expected: All tests PASS (existing + new)

- [ ] **Step 3: Commit**

```bash
git add strategies/registry.py
git commit -m "feat: register V10Strategy in strategy registry"
```

- [ ] **Step 4: Backtest V10 vs V9**

```python
python -c "
import sys; sys.path.insert(0, '.')
from evaluation.backtest import backtest_strategy
from strategies.v10_validated import V10Strategy
from strategies.v9_continuous import V9Strategy

print('=== V9 Baseline ===')
r9 = backtest_strategy(V9Strategy)
print(f'V9 overall: {r9.overall_mean:.2f}, worst: {r9.worst_fold:.2f}')

print('\n=== V10 (all improvements) ===')
r10 = backtest_strategy(V10Strategy)
print(f'V10 overall: {r10.overall_mean:.2f}, worst: {r10.worst_fold:.2f}')
print(f'Delta: {r10.overall_mean - r9.overall_mean:+.2f}')

print('\n=== V10 (floors only, V9-like params) ===')
r10_floors = backtest_strategy(V10Strategy, strategy_kwargs={
    'regime_dims': 1, 'markov_base': 0.25, 'markov_uncertainty_bonus': 0.0,
    'cross_seed_weight': 0.0,
})
print(f'V10-floors-only: {r10_floors.overall_mean:.2f}')
print(f'Floor delta: {r10_floors.overall_mean - r9.overall_mean:+.2f} (expect ~+3.57)')
"
```

Expected: V10 should score higher than V9. Note: the +3.57 floor improvement was measured on prior-only predictions (no observations). The end-to-end delta may be smaller because observations partially override the prior. The class-aware floor still helps for unobserved cells (~75% of the grid).

If V10 scores lower than V9 + 3.57:
- Check that class-aware floors are being applied (print CLASS_FLOORS in debug)
- Check that `regime_dims=1` fallback works (test V10 with 1D to isolate floor gain)
- Check cross-seed pooling isn't hurting (test with `cross_seed_weight=0.0`)

- [ ] **Step 5: Commit backtest results**

Record results in a comment or update the spec with actual scores.

---

**GATE: Review backtest results before proceeding.** If V10 scores lower than V9 on any component, debug using the flags: `regime_dims=1`, `cross_seed_weight=0.0`, `markov_base=0.25, markov_uncertainty_bonus=0.0` to isolate which component is causing the regression.

---

## Phase 6: Hyperparameter Optimization (post-backtest)

### Task 6: Optimize bandwidth and Markov parameters via LOO

This task runs after the initial backtest confirms V10 is working.

- [ ] **Step 1: Grid search over bandwidth and Markov parameters**

```bash
python -c "
import sys; sys.path.insert(0, '.')
from evaluation.backtest import backtest_strategy
from strategies.v10_validated import V10Strategy

best_score = 0
best_params = {}
for bw0 in [0.07, 0.10, 0.15, 0.20]:
    for bw1 in [0.03, 0.05, 0.08]:
        for mb in [0.10, 0.15, 0.20, 0.25]:
            for mub in [0.0, 0.10, 0.20, 0.30]:
                result = backtest_strategy(V10Strategy, strategy_kwargs={
                    'bandwidth': (bw0, bw1),
                    'markov_base': mb,
                    'markov_uncertainty_bonus': mub,
                })
                score = result.overall_mean
                if score > best_score:
                    best_score = score
                    best_params = {'bw': (bw0, bw1), 'mb': mb, 'mub': mub}
                    print(f'New best: {score:.2f} with {best_params}')
print(f'Final best: {best_score:.2f} with {best_params}')
"
```

This is 4 × 3 × 4 × 4 = 192 combinations. Each backtest takes ~5 seconds locally, so ~16 minutes total.

**GCP alternative (for faster iteration):** Deploy to a GCP VM and parallelize:

```bash
# On GCP VM with data synced:
# Split the grid into chunks and run in parallel
python gcp/train_xgboost.py  # or custom sweep script

# Or use the existing GCP backtest infrastructure:
python gcp/backtest_all.py --strategy v10_validated --sweep bandwidth,markov_base
```

The `gcp/` directory has deployment scripts (`deploy_backtest_all.sh`, etc.) for running compute-heavy workloads.

- [ ] **Step 2: Update V10 defaults with optimal parameters**

Update `V10Strategy.__init__` defaults with the best parameters found.

- [ ] **Step 3: Commit**

```bash
git add strategies/v10_validated.py
git commit -m "feat: optimize V10 hyperparameters via LOO grid search"
```

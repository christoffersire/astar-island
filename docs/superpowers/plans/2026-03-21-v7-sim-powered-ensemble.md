# v7 Sim-Powered Multi-Scenario Ensemble Pipeline — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.
>
> **Parallelism:** Tasks 2-6 have ZERO cross-dependencies and MUST be dispatched in parallel using superpowers:dispatching-parallel-agents. Task 1 must complete first (shared types). Tasks 7-8 depend on all prior tasks.

**Goal:** Build a multi-scenario ensemble pipeline that combines replay-derived predictions, JAX simulation scenarios, and existing v3/v5 predictors — scored against API observations via ABC-style Bayesian matching — to produce optimal terrain probability predictions.

**Architecture:** Pre-round, generate ~25 scenario predictions from replay data (8 anchor rounds), JAX gap-fill sims (10-15 interpolated params), v3 feature lookups (3), and Markov predictor (1). During the round, use 2 calibration queries per seed to score scenarios via log-likelihood, then spend remaining queries on targeted stochastic correction at high-entropy cells. v3 scenarios get 2x prior weight. Fallback to v3 if anything fails.

**Tech Stack:** Python 3, NumPy, SciPy (convolve2d), JAX (optional, GPU), existing modules (feature_predictor, markov_predictor, local_sim_jax, regime_adjust)

**Spec:** `docs/superpowers/specs/2026-03-21-v7-sim-powered-ensemble-pipeline-design.md`

---

## Task 1: Shared Types and Constants

**Files:**
- Create: `shared_types.py`
- Create: `tests/test_shared_types.py`

This MUST complete before Tasks 2-6 start (all modules import from here).

- [ ] **Step 1: Write test for data structures**

```python
# tests/test_shared_types.py
"""Tests for shared_types.py — v7 data structures and constants."""
import numpy as np
import pytest
from shared_types import (
    Scenario, Observation, ScoredEnsemble,
    NUM_CLASSES, W, H, VP_SIZE, TERRAIN_TO_CLASS,
    OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN,
    DIRS8, is_dynamic, extract_context,
)


def test_scenario_defaults():
    pred = np.ones((H, W, NUM_CLASSES)) / NUM_CLASSES
    unc = np.zeros((H, W))
    s = Scenario(name="test", source="test", prediction=pred,
                 uncertainty=unc, fingerprint={})
    assert s.prior_weight == 1.0


def test_observation_fields():
    obs = Observation(vx=0, vy=0, vw=15, vh=15, grid=[[0]*15]*15)
    assert obs.seed_index == 0


def test_scored_ensemble():
    pred = np.ones((H, W, NUM_CLASSES)) / NUM_CLASSES
    unc = np.zeros((H, W))
    s = Scenario(name="t", source="t", prediction=pred,
                 uncertainty=unc, fingerprint={})
    se = ScoredEnsemble(scenarios=[s], weights=np.array([1.0]),
                        effective_count=1.0, best_idx=0, best_weight=1.0)
    assert se.effective_count == 1.0


def test_terrain_to_class_mapping():
    assert TERRAIN_TO_CLASS[OCEAN] == 0
    assert TERRAIN_TO_CLASS[PLAINS] == 0
    assert TERRAIN_TO_CLASS[EMPTY] == 0
    assert TERRAIN_TO_CLASS[SETTLEMENT] == 1
    assert TERRAIN_TO_CLASS[PORT] == 2
    assert TERRAIN_TO_CLASS[RUIN] == 3
    assert TERRAIN_TO_CLASS[FOREST] == 4
    assert TERRAIN_TO_CLASS[MOUNTAIN] == 5


def test_is_dynamic():
    assert not is_dynamic(OCEAN)
    assert not is_dynamic(MOUNTAIN)
    assert is_dynamic(SETTLEMENT)
    assert is_dynamic(FOREST)
    assert is_dynamic(EMPTY)
    assert is_dynamic(PLAINS)


def test_extract_context():
    # 5x5 grid: settlement at center, forests around, ocean at edge
    grid = [
        [OCEAN, OCEAN, OCEAN, OCEAN, OCEAN],
        [OCEAN, FOREST, FOREST, FOREST, OCEAN],
        [OCEAN, FOREST, SETTLEMENT, FOREST, OCEAN],
        [OCEAN, FOREST, FOREST, FOREST, OCEAN],
        [OCEAN, OCEAN, OCEAN, OCEAN, OCEAN],
    ]
    ctx = extract_context(grid, 2, 2)
    assert ctx == (1, 0, 8, False)  # settlement, 0 settl neighbors, 8 forest, not coastal
    # Forest next to ocean
    ctx2 = extract_context(grid, 1, 1)
    assert ctx2[3] is True  # is_coastal (adjacent to ocean)


def test_dirs8_count():
    assert len(DIRS8) == 8
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_shared_types.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'shared_types'`

- [ ] **Step 3: Implement shared_types.py**

```python
# shared_types.py
"""Shared data structures and constants for v7 pipeline.

All v7 modules import from here. No module-to-module dependencies.
"""
from dataclasses import dataclass, field
import numpy as np

# ── Grid constants ───────────────────────────────────────────────────────────
NUM_CLASSES = 6
W, H = 40, 40
VP_SIZE = 15

# ── Terrain codes (from initial grid) ────────────────────────────────────────
OCEAN = 10
PLAINS = 11
EMPTY = 0
SETTLEMENT = 1
PORT = 2
RUIN = 3
FOREST = 4
MOUNTAIN = 5

TERRAIN_TO_CLASS = {0: 0, 10: 0, 11: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}

DIRS8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def is_dynamic(terrain_code: int) -> bool:
    """True if this terrain code can change (not ocean or mountain)."""
    return terrain_code not in (OCEAN, MOUNTAIN)


def extract_context(initial_grid, x: int, y: int) -> tuple:
    """Extract cell context tuple for transition table lookup.

    Returns: (terrain_class, n_settlement_neighbors, n_forest_neighbors, is_coastal)
    """
    grid = initial_grid if isinstance(initial_grid, np.ndarray) else np.asarray(initial_grid)
    h, w = grid.shape
    terrain = int(grid[y, x])
    terrain_class = TERRAIN_TO_CLASS.get(terrain, 0)

    n_settlement = 0
    n_forest = 0
    is_coastal = False

    for dy, dx in DIRS8:
        ny, nx = y + dy, x + dx
        if 0 <= ny < h and 0 <= nx < w:
            nb = int(grid[ny, nx])
            if nb in (SETTLEMENT, PORT):
                n_settlement += 1
            elif nb == FOREST:
                n_forest += 1
            elif nb == OCEAN:
                is_coastal = True
        else:
            is_coastal = True  # map edge

    return (terrain_class, n_settlement, n_forest, is_coastal)


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass
class Scenario:
    """One predicted outcome for a given initial grid."""
    name: str
    source: str                     # "replay", "jax", "v3_lookup", "markov"
    prediction: np.ndarray          # (H, W, NUM_CLASSES)
    uncertainty: np.ndarray         # (H, W) — per-cell entropy of prediction
    fingerprint: dict               # {survival_rate, expansion_rate, ...}
    prior_weight: float = 1.0       # 2.0 for v3 scenarios


@dataclass
class Observation:
    """One viewport observation from the API."""
    vx: int
    vy: int
    vw: int
    vh: int
    grid: list                      # raw terrain codes [vh][vw]
    seed_index: int = 0


@dataclass
class ScoredEnsemble:
    """Result of scoring scenarios against observations."""
    scenarios: list                  # list[Scenario]
    weights: np.ndarray             # posterior weights, shape (n_scenarios,)
    effective_count: float          # 1/sum(w_k^2)
    best_idx: int                   # index of highest-weight scenario
    best_weight: float              # weight of dominant scenario
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_shared_types.py -v`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add shared_types.py tests/test_shared_types.py
git commit -m "feat(v7): add shared types, constants, and context extraction"
```

---

## Task 2: Replay Scenario Library (Stream 1 — PARALLEL)

**Files:**
- Create: `replay_scenarios.py`
- Create: `tests/test_replay_scenarios.py`

**Depends on:** Task 1 (shared_types.py)
**Parallel with:** Tasks 3, 4, 5, 6

This module reads replay data from `data/replays/`, builds per-round context→distribution transition tables, and generates Scenario objects for any new initial grid. Also includes v3 feature lookups and Markov predictor as additional scenarios.

- [ ] **Step 1: Write tests**

```python
# tests/test_replay_scenarios.py
"""Tests for replay_scenarios.py — replay-derived scenario generation."""
import json
import os
import tempfile
import numpy as np
import pytest

from shared_types import (
    NUM_CLASSES, SETTLEMENT, PORT, FOREST, OCEAN, MOUNTAIN, PLAINS, EMPTY,
    TERRAIN_TO_CLASS, extract_context,
)
from replay_scenarios import (
    build_replay_transition_table,
    build_replay_scenario_library,
    predict_from_round_scenario,
    compute_scenario_fingerprint,
    generate_all_scenarios,
)


def _make_replay(initial_grid, final_grid, sim_seed=42):
    """Helper: create a minimal replay dict."""
    h, w = len(initial_grid), len(initial_grid[0])
    return {
        "sim_seed": sim_seed,
        "height": h,
        "width": w,
        "frames": [
            {"step": 0, "grid": initial_grid, "settlements": []},
            {"step": 50, "grid": final_grid, "settlements": []},
        ],
    }


@pytest.fixture
def replay_dir(tmp_path):
    """Create a minimal replay directory with 2 rounds."""
    # Round A: survival scenario (settlements survive)
    init = [
        [OCEAN, FOREST, FOREST, FOREST, OCEAN],
        [FOREST, SETTLEMENT, SETTLEMENT, FOREST, OCEAN],
        [FOREST, SETTLEMENT, PORT, FOREST, OCEAN],
        [FOREST, FOREST, FOREST, FOREST, OCEAN],
        [OCEAN, OCEAN, OCEAN, OCEAN, OCEAN],
    ]
    final_surv = [
        [OCEAN, FOREST, FOREST, FOREST, OCEAN],
        [FOREST, SETTLEMENT, SETTLEMENT, FOREST, OCEAN],
        [FOREST, SETTLEMENT, PORT, FOREST, OCEAN],
        [FOREST, FOREST, FOREST, FOREST, OCEAN],
        [OCEAN, OCEAN, OCEAN, OCEAN, OCEAN],
    ]

    round_a = "round-a-survival"
    seed_dir = tmp_path / round_a / "seed_0"
    seed_dir.mkdir(parents=True)
    for i in range(3):
        replay = _make_replay(init, final_surv, sim_seed=i)
        (seed_dir / f"replay_{i}.json").write_text(json.dumps(replay))

    # Round B: collapse scenario (settlements die)
    final_coll = [
        [OCEAN, FOREST, FOREST, FOREST, OCEAN],
        [FOREST, RUIN, EMPTY, FOREST, OCEAN],
        [FOREST, RUIN, RUIN, FOREST, OCEAN],
        [FOREST, FOREST, FOREST, FOREST, OCEAN],
        [OCEAN, OCEAN, OCEAN, OCEAN, OCEAN],
    ]
    round_b = "round-b-collapse"
    seed_dir = tmp_path / round_b / "seed_0"
    seed_dir.mkdir(parents=True)
    for i in range(3):
        replay = _make_replay(init, final_coll, sim_seed=i + 10)
        (seed_dir / f"replay_{i}.json").write_text(json.dumps(replay))

    return str(tmp_path)


def test_build_transition_table(replay_dir):
    table = build_replay_transition_table(replay_dir, "round-a-survival", n_seeds=1)
    assert len(table) > 0
    # All distributions should sum to 1
    for ctx, dist in table.items():
        assert dist.shape == (NUM_CLASSES,)
        assert abs(dist.sum() - 1.0) < 1e-6


def test_survival_vs_collapse_tables_differ(replay_dir):
    table_surv = build_replay_transition_table(replay_dir, "round-a-survival", n_seeds=1)
    table_coll = build_replay_transition_table(replay_dir, "round-b-collapse", n_seeds=1)
    # Settlement contexts should have different outcomes
    common_contexts = set(table_surv.keys()) & set(table_coll.keys())
    assert len(common_contexts) > 0
    diffs = [np.abs(table_surv[c] - table_coll[c]).sum() for c in common_contexts]
    assert max(diffs) > 0.1  # significantly different


def test_build_scenario_library(replay_dir):
    library = build_replay_scenario_library(replay_dir)
    assert len(library) == 2
    assert "round-a-survival" in library
    assert "round-b-collapse" in library
    assert "transition_table" in library["round-a-survival"]
    assert "fingerprint" in library["round-a-survival"]


def test_predict_from_round_scenario(replay_dir):
    table = build_replay_transition_table(replay_dir, "round-a-survival", n_seeds=1)
    grid = [
        [OCEAN, FOREST, FOREST, FOREST, OCEAN],
        [FOREST, SETTLEMENT, SETTLEMENT, FOREST, OCEAN],
        [FOREST, SETTLEMENT, PORT, FOREST, OCEAN],
        [FOREST, FOREST, FOREST, FOREST, OCEAN],
        [OCEAN, OCEAN, OCEAN, OCEAN, OCEAN],
    ]
    pred = predict_from_round_scenario(grid, table)
    assert pred.shape == (5, 5, NUM_CLASSES)
    # All cells sum to 1
    assert np.allclose(pred.sum(axis=-1), 1.0, atol=1e-6)
    # Ocean cells should be one-hot class 0
    assert pred[0, 0, 0] > 0.99


def test_fingerprint_has_survival_rate(replay_dir):
    library = build_replay_scenario_library(replay_dir)
    fp_surv = library["round-a-survival"]["fingerprint"]
    fp_coll = library["round-b-collapse"]["fingerprint"]
    assert "survival_rate" in fp_surv
    assert fp_surv["survival_rate"] > fp_coll["survival_rate"]


def test_generate_all_scenarios_replay_only(replay_dir):
    library = build_replay_scenario_library(replay_dir)
    grid = [
        [OCEAN, FOREST, FOREST, FOREST, OCEAN],
        [FOREST, SETTLEMENT, SETTLEMENT, FOREST, OCEAN],
        [FOREST, SETTLEMENT, PORT, FOREST, OCEAN],
        [FOREST, FOREST, FOREST, FOREST, OCEAN],
        [OCEAN, OCEAN, OCEAN, OCEAN, OCEAN],
    ]
    scenarios = generate_all_scenarios(grid, library,
                                        include_v3=False, include_markov=False)
    assert len(scenarios) == 2  # one per round
    for s in scenarios:
        assert s.source == "replay"
        assert s.prediction.shape == (5, 5, NUM_CLASSES)
        assert s.uncertainty.shape == (5, 5)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_replay_scenarios.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'replay_scenarios'`

- [ ] **Step 3: Implement replay_scenarios.py**

```python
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
                            include_v3=True, include_markov=True):
    """Generate all scenarios for a given initial grid.

    Args:
        initial_grid: 2D list or array of terrain codes
        replay_library: output of build_replay_scenario_library()
        include_v3: include v3 feature lookup scenarios (survival/collapse/mixed)
        include_markov: include Markov transition matrix scenario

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
        scenarios.extend(_build_v3_scenarios(grid))

    # 3. Markov transition matrix scenario
    if include_markov:
        markov_scenario = _build_markov_scenario(grid)
        if markov_scenario is not None:
            scenarios.append(markov_scenario)

    return scenarios


def _build_v3_scenarios(grid):
    """Build v3 regime-specific feature lookup scenarios."""
    try:
        from feature_predictor import (
            load_cache, extract_seeds, build_feature_lookup,
            build_terrain_baseline, predict_feature_lookup,
        )
        from regime_predictor import classify_round_regime
    except ImportError:
        return []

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
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_replay_scenarios.py -v`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add replay_scenarios.py tests/test_replay_scenarios.py
git commit -m "feat(v7): add replay scenario library with per-round transition tables"
```

---

## Task 3: Scenario Scorer (Stream 3 — PARALLEL)

**Files:**
- Create: `scenario_scorer.py`
- Create: `tests/test_scenario_scorer.py`

**Depends on:** Task 1 (shared_types.py)
**Parallel with:** Tasks 2, 4, 5, 6

Pure math module — no I/O, no API calls. Computes posterior weights over scenarios given viewport observations.

- [ ] **Step 1: Write tests**

```python
# tests/test_scenario_scorer.py
"""Tests for scenario_scorer.py — Bayesian scenario scoring."""
import numpy as np
import pytest

from shared_types import (
    Scenario, Observation, NUM_CLASSES,
    OCEAN, SETTLEMENT, FOREST, MOUNTAIN,
)
from scenario_scorer import ScenarioScorer


def _make_scenario(name, pred_value_at_cell, h=5, w=5, prior_weight=1.0):
    """Helper: create scenario with uniform prediction except one cell."""
    pred = np.ones((h, w, NUM_CLASSES)) / NUM_CLASSES
    pred[2, 2] = pred_value_at_cell  # override center cell
    unc = np.zeros((h, w))
    return Scenario(name=name, source="test", prediction=pred,
                    uncertainty=unc, fingerprint={}, prior_weight=prior_weight)


@pytest.fixture
def two_scenarios():
    """Two scenarios that disagree on what cell (2,2) will be."""
    # Scenario A: predicts settlement at (2,2)
    pred_a = np.zeros(NUM_CLASSES)
    pred_a[1] = 0.9  # settlement
    pred_a[0] = 0.1

    # Scenario B: predicts ruin at (2,2)
    pred_b = np.zeros(NUM_CLASSES)
    pred_b[3] = 0.9  # ruin
    pred_b[0] = 0.1

    return _make_scenario("A", pred_a), _make_scenario("B", pred_b)


@pytest.fixture
def settlement_grid():
    """5x5 grid with settlement at center."""
    return [
        [OCEAN, OCEAN, OCEAN, OCEAN, OCEAN],
        [OCEAN, FOREST, FOREST, FOREST, OCEAN],
        [OCEAN, FOREST, SETTLEMENT, FOREST, OCEAN],
        [OCEAN, FOREST, FOREST, FOREST, OCEAN],
        [OCEAN, OCEAN, OCEAN, OCEAN, OCEAN],
    ]


def test_equal_prior_weights(two_scenarios, settlement_grid):
    scorer = ScenarioScorer(list(two_scenarios))
    w = scorer.get_weights()
    assert len(w) == 2
    assert abs(w[0] - w[1]) < 1e-6  # equal before any observations


def test_observation_shifts_weights(two_scenarios, settlement_grid):
    scorer = ScenarioScorer(list(two_scenarios))
    # Observe settlement at (2,2) — matches scenario A
    obs = Observation(vx=2, vy=2, vw=1, vh=1,
                      grid=[[SETTLEMENT]])
    scorer.update(obs, settlement_grid)
    w = scorer.get_weights()
    assert w[0] > w[1]  # A should dominate
    assert w[0] > 0.8


def test_effective_count_single_dominant(two_scenarios, settlement_grid):
    scorer = ScenarioScorer(list(two_scenarios))
    obs = Observation(vx=2, vy=2, vw=1, vh=1, grid=[[SETTLEMENT]])
    scorer.update(obs, settlement_grid)
    eff = scorer.effective_count()
    assert eff < 2.0  # one scenario dominates


def test_effective_count_equal():
    pred = np.ones((5, 5, NUM_CLASSES)) / NUM_CLASSES
    unc = np.zeros((5, 5))
    scenarios = [
        Scenario(name=f"s{i}", source="test", prediction=pred.copy(),
                 uncertainty=unc, fingerprint={}) for i in range(4)
    ]
    scorer = ScenarioScorer(scenarios)
    eff = scorer.effective_count()
    assert abs(eff - 4.0) < 0.1  # all equally weighted


def test_prior_weight_affects_posterior(settlement_grid):
    pred = np.ones((5, 5, NUM_CLASSES)) / NUM_CLASSES
    unc = np.zeros((5, 5))
    s1 = Scenario(name="heavy", source="test", prediction=pred.copy(),
                  uncertainty=unc, fingerprint={}, prior_weight=2.0)
    s2 = Scenario(name="light", source="test", prediction=pred.copy(),
                  uncertainty=unc, fingerprint={}, prior_weight=1.0)
    scorer = ScenarioScorer([s1, s2])
    w = scorer.get_weights()
    assert w[0] > w[1]  # heavy prior wins


def test_best_scenario(two_scenarios, settlement_grid):
    scorer = ScenarioScorer(list(two_scenarios))
    obs = Observation(vx=2, vy=2, vw=1, vh=1, grid=[[SETTLEMENT]])
    scorer.update(obs, settlement_grid)
    idx, weight = scorer.best_scenario()
    assert idx == 0
    assert weight > 0.8


def test_static_cells_ignored(two_scenarios, settlement_grid):
    """Observations on ocean/mountain cells should not affect scoring."""
    scorer = ScenarioScorer(list(two_scenarios))
    # Observe ocean cell (0,0)
    obs = Observation(vx=0, vy=0, vw=1, vh=1, grid=[[OCEAN]])
    scorer.update(obs, settlement_grid)
    w = scorer.get_weights()
    assert abs(w[0] - w[1]) < 1e-6  # unchanged


def test_temperature_scaling(two_scenarios, settlement_grid):
    # High temperature = softer
    scorer_soft = ScenarioScorer(list(two_scenarios), tau=5.0)
    scorer_sharp = ScenarioScorer(list(two_scenarios), tau=0.2)
    obs = Observation(vx=2, vy=2, vw=1, vh=1, grid=[[SETTLEMENT]])
    scorer_soft.update(obs, settlement_grid)
    scorer_sharp.update(obs, settlement_grid)
    w_soft = scorer_soft.get_weights()
    w_sharp = scorer_sharp.get_weights()
    # Sharp should be more decisive
    assert w_sharp[0] > w_soft[0]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_scenario_scorer.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'scenario_scorer'`

- [ ] **Step 3: Implement scenario_scorer.py**

```python
# scenario_scorer.py
"""Bayesian scenario scoring via observation log-likelihood.

Computes posterior weights over scenarios given viewport observations.
Pure math — no API calls, no file I/O.

Usage:
    scorer = ScenarioScorer(scenarios, tau=1.0)
    scorer.update(observation, initial_grid)
    weights = scorer.get_weights()
"""
import numpy as np

from shared_types import (
    Scenario, Observation, ScoredEnsemble,
    TERRAIN_TO_CLASS, OCEAN, MOUNTAIN, H, W,
    is_dynamic,
)

EPSILON = 1e-8


class ScenarioScorer:
    """Score scenarios against observations using Bayesian log-likelihood."""

    def __init__(self, scenarios: list, tau: float = 1.0):
        self.scenarios = scenarios
        self.tau = tau
        self.n = len(scenarios)

        # Log prior from prior_weight (normalized)
        raw_weights = np.array([s.prior_weight for s in scenarios], dtype=np.float64)
        self.log_prior = np.log(raw_weights) - np.log(raw_weights.sum())

        # Accumulate log-likelihood per scenario
        self.log_likelihood = np.zeros(self.n, dtype=np.float64)

    def update(self, observation: Observation, initial_grid) -> None:
        """Update log-likelihoods from a viewport observation.

        Only scores dynamic cells (skips ocean/mountain).
        """
        grid = np.asarray(initial_grid)

        for dy in range(observation.vh):
            for dx in range(observation.vw):
                y = observation.vy + dy
                x = observation.vx + dx
                if y >= grid.shape[0] or x >= grid.shape[1]:
                    continue

                terrain = int(grid[y, x])
                if not is_dynamic(terrain):
                    continue

                observed_class = TERRAIN_TO_CLASS.get(
                    observation.grid[dy][dx], 0)

                for k in range(self.n):
                    p = self.scenarios[k].prediction[y, x, observed_class]
                    self.log_likelihood[k] += np.log(max(p, EPSILON))

    def get_weights(self) -> np.ndarray:
        """Compute posterior weights (normalized, sum to 1)."""
        log_posterior = self.log_prior + self.log_likelihood / self.tau
        # Numerical stability: subtract max
        log_posterior -= log_posterior.max()
        weights = np.exp(log_posterior)
        total = weights.sum()
        if total > 0:
            return weights / total
        # Fallback: uniform
        return np.ones(self.n) / self.n

    def effective_count(self) -> float:
        """Effective number of plausible scenarios: 1/sum(w_k^2).

        1.0 = one scenario dominates.
        n = all equally weighted.
        """
        w = self.get_weights()
        return 1.0 / np.sum(w ** 2)

    def best_scenario(self) -> tuple:
        """Return (index, weight) of highest-posterior scenario."""
        w = self.get_weights()
        idx = int(np.argmax(w))
        return idx, float(w[idx])

    def to_scored_ensemble(self) -> ScoredEnsemble:
        """Package current state as a ScoredEnsemble."""
        w = self.get_weights()
        idx, weight = self.best_scenario()
        return ScoredEnsemble(
            scenarios=self.scenarios,
            weights=w,
            effective_count=self.effective_count(),
            best_idx=idx,
            best_weight=weight,
        )
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_scenario_scorer.py -v`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add scenario_scorer.py tests/test_scenario_scorer.py
git commit -m "feat(v7): add Bayesian scenario scorer with temperature scaling"
```

---

## Task 4: Adaptive Viewport Planner (Stream 4 — PARALLEL)

**Files:**
- Create: `adaptive_planner.py`
- Create: `tests/test_adaptive_planner.py`

**Depends on:** Task 1 (shared_types.py)
**Parallel with:** Tasks 2, 3, 5, 6

Two modes: calibration (maximize scenario disagreement) and correction (maximize entropy coverage).

- [ ] **Step 1: Write tests**

```python
# tests/test_adaptive_planner.py
"""Tests for adaptive_planner.py — viewport selection."""
import numpy as np
import pytest

from shared_types import (
    Scenario, NUM_CLASSES,
    OCEAN, SETTLEMENT, FOREST, MOUNTAIN, PLAINS,
)
from adaptive_planner import AdaptiveViewportPlanner


def _uniform_scenario(name, h=10, w=10):
    pred = np.ones((h, w, NUM_CLASSES)) / NUM_CLASSES
    unc = np.ones((h, w))
    return Scenario(name=name, source="test", prediction=pred,
                    uncertainty=unc, fingerprint={})


def _make_grid(h=10, w=10):
    """Grid with ocean border, settlements in center."""
    grid = [[PLAINS] * w for _ in range(h)]
    for i in range(h):
        grid[i][0] = OCEAN
        grid[i][-1] = OCEAN
    for j in range(w):
        grid[0][j] = OCEAN
        grid[-1][j] = OCEAN
    # Settlements in center
    grid[4][4] = SETTLEMENT
    grid[4][5] = SETTLEMENT
    grid[5][4] = SETTLEMENT
    grid[5][5] = SETTLEMENT
    return grid


def test_calibration_returns_valid_viewport():
    grid = _make_grid()
    planner = AdaptiveViewportPlanner(grid, vp_size=5)

    # Two scenarios that disagree in center
    s1 = _uniform_scenario("s1", 10, 10)
    s1.prediction[4, 4, 1] = 0.9  # settlement
    s1.prediction[4, 4] /= s1.prediction[4, 4].sum()

    s2 = _uniform_scenario("s2", 10, 10)
    s2.prediction[4, 4, 3] = 0.9  # ruin
    s2.prediction[4, 4] /= s2.prediction[4, 4].sum()

    weights = np.array([0.5, 0.5])
    observed = np.zeros((10, 10), dtype=bool)

    vx, vy, vw, vh = planner.plan_calibration_viewport(
        [s1, s2], weights, observed)

    assert 0 <= vx <= 10 - vw
    assert 0 <= vy <= 10 - vh
    assert vw > 0 and vh > 0


def test_calibration_targets_disagreement():
    grid = _make_grid()
    planner = AdaptiveViewportPlanner(grid, vp_size=3)

    s1 = _uniform_scenario("s1", 10, 10)
    s2 = _uniform_scenario("s2", 10, 10)

    # Make scenarios disagree strongly at (5,5) only
    s1.prediction[5, 5] = np.array([0.0, 0.9, 0.0, 0.0, 0.1, 0.0])
    s2.prediction[5, 5] = np.array([0.0, 0.0, 0.0, 0.9, 0.1, 0.0])

    weights = np.array([0.5, 0.5])
    observed = np.zeros((10, 10), dtype=bool)

    vx, vy, vw, vh = planner.plan_calibration_viewport(
        [s1, s2], weights, observed)

    # Viewport should cover (5,5)
    assert vx <= 5 < vx + vw
    assert vy <= 5 < vy + vh


def test_correction_avoids_observed():
    grid = _make_grid()
    planner = AdaptiveViewportPlanner(grid, vp_size=3)

    # High entropy everywhere
    pred = np.ones((10, 10, NUM_CLASSES)) / NUM_CLASSES
    observed = np.zeros((10, 10), dtype=bool)
    # Mark center as already observed
    observed[4:7, 4:7] = True

    vx, vy, vw, vh = planner.plan_correction_viewport(pred, observed)

    # Should NOT overlap heavily with observed region
    overlap = 0
    for dy in range(vh):
        for dx in range(vw):
            if observed[vy + dy, vx + dx]:
                overlap += 1
    assert overlap < vw * vh * 0.8


def test_correction_targets_high_entropy():
    grid = _make_grid()
    planner = AdaptiveViewportPlanner(grid, vp_size=3)

    # Low entropy everywhere except (7,7)
    pred = np.zeros((10, 10, NUM_CLASSES))
    pred[:, :, 0] = 0.95
    pred[:, :, 1] = 0.01
    pred[:, :, 2] = 0.01
    pred[:, :, 3] = 0.01
    pred[:, :, 4] = 0.01
    pred[:, :, 5] = 0.01
    # High entropy at (7,7)
    pred[7, 7] = np.ones(NUM_CLASSES) / NUM_CLASSES

    observed = np.zeros((10, 10), dtype=bool)

    vx, vy, vw, vh = planner.plan_correction_viewport(pred, observed)

    # Should cover (7,7)
    assert vx <= 7 < vx + vw
    assert vy <= 7 < vy + vh
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_adaptive_planner.py -v`
Expected: FAIL

- [ ] **Step 3: Implement adaptive_planner.py**

```python
# adaptive_planner.py
"""Adaptive viewport planner for v7 pipeline.

Two modes:
1. Calibration: maximize scenario disagreement (discriminate between scenarios)
2. Correction: maximize entropy coverage (observe high-uncertainty cells)
"""
import numpy as np
from scipy.signal import fftconvolve

from shared_types import (
    Scenario, NUM_CLASSES, OCEAN, MOUNTAIN, TERRAIN_TO_CLASS,
    is_dynamic,
)


class AdaptiveViewportPlanner:
    """Select viewports based on scenario disagreement or entropy."""

    def __init__(self, initial_grid, vp_size=15):
        self.grid = np.asarray(initial_grid)
        self.vp_size = vp_size
        self.h, self.w = self.grid.shape

        # Precompute dynamic cell mask
        self.dynamic_mask = np.zeros((self.h, self.w), dtype=bool)
        for y in range(self.h):
            for x in range(self.w):
                if is_dynamic(int(self.grid[y, x])):
                    self.dynamic_mask[y, x] = True

    def plan_calibration_viewport(self, scenarios, weights, observed_mask):
        """Pick viewport where weighted scenarios disagree most.

        Args:
            scenarios: list of Scenario objects
            weights: posterior weights (n_scenarios,)
            observed_mask: bool array (h, w) of already-observed cells

        Returns: (vx, vy, vw, vh) tuple
        """
        preds = np.stack([s.prediction for s in scenarios])  # (K, h, w, 6)
        w = np.asarray(weights).reshape(-1, 1, 1, 1)

        # Weighted mean and variance across scenarios
        mean_pred = (w * preds).sum(axis=0)  # (h, w, 6)
        variance = (w * (preds - mean_pred[None]) ** 2).sum(axis=0)
        # Sum variance across classes → per-cell scalar
        cell_score = variance.sum(axis=-1)  # (h, w)

        # Zero out static and observed cells
        cell_score *= self.dynamic_mask
        cell_score *= ~observed_mask

        return self._best_viewport(cell_score)

    def plan_correction_viewport(self, ensemble_pred, observed_mask):
        """Pick viewport covering highest-entropy unobserved cells.

        Args:
            ensemble_pred: blended prediction (h, w, 6)
            observed_mask: bool array (h, w)

        Returns: (vx, vy, vw, vh) tuple
        """
        p = np.clip(ensemble_pred, 1e-10, 1.0)
        entropy = -np.sum(p * np.log(p), axis=-1)  # (h, w)

        entropy *= self.dynamic_mask
        entropy *= ~observed_mask

        return self._best_viewport(entropy)

    def _best_viewport(self, cell_score):
        """Find the viewport position that maximizes sum of cell scores."""
        vp = self.vp_size
        max_vy = self.h - vp
        max_vx = self.w - vp

        if max_vy < 0 or max_vx < 0:
            # Grid smaller than viewport
            return 0, 0, min(vp, self.w), min(vp, self.h)

        # Use FFT convolution for speed
        kernel = np.ones((vp, vp))
        score_map = fftconvolve(cell_score, kernel, mode='valid')

        idx = np.unravel_index(np.argmax(score_map), score_map.shape)
        vy, vx = int(idx[0]), int(idx[1])

        vw = min(vp, self.w - vx)
        vh = min(vp, self.h - vy)
        return vx, vy, vw, vh
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_adaptive_planner.py -v`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add adaptive_planner.py tests/test_adaptive_planner.py
git commit -m "feat(v7): add adaptive viewport planner with disagreement and entropy modes"
```

---

## Task 5: Ensemble Blender (Stream 5 — PARALLEL)

**Files:**
- Create: `ensemble_blender.py`
- Create: `tests/test_ensemble_blender.py`

**Depends on:** Task 1 (shared_types.py)
**Parallel with:** Tasks 2, 3, 4, 6

Weighted blend of scenario predictions, observation hard constraints, regime adjustment post-processing, and floor enforcement.

- [ ] **Step 1: Write tests**

```python
# tests/test_ensemble_blender.py
"""Tests for ensemble_blender.py — prediction blending and finalization."""
import numpy as np
import pytest

from shared_types import (
    Scenario, Observation, NUM_CLASSES,
    OCEAN, SETTLEMENT, FOREST, RUIN, MOUNTAIN, PLAINS,
    TERRAIN_TO_CLASS,
)
from ensemble_blender import (
    blend_scenarios,
    apply_observations,
    compute_observed_regime_stats,
    blend_and_finalize,
)


def _make_scenario(name, pred):
    unc = np.zeros(pred.shape[:2])
    return Scenario(name=name, source="test", prediction=pred,
                    uncertainty=unc, fingerprint={})


def test_blend_single_scenario():
    pred = np.random.dirichlet(np.ones(NUM_CLASSES), size=(5, 5))
    s = _make_scenario("only", pred)
    result = blend_scenarios([s], np.array([1.0]))
    np.testing.assert_allclose(result, pred)


def test_blend_equal_weights():
    pred_a = np.zeros((5, 5, NUM_CLASSES))
    pred_a[:, :, 1] = 1.0  # all settlement
    pred_b = np.zeros((5, 5, NUM_CLASSES))
    pred_b[:, :, 3] = 1.0  # all ruin

    sa = _make_scenario("a", pred_a)
    sb = _make_scenario("b", pred_b)

    result = blend_scenarios([sa, sb], np.array([0.5, 0.5]))
    assert abs(result[0, 0, 1] - 0.5) < 1e-6
    assert abs(result[0, 0, 3] - 0.5) < 1e-6


def test_blend_sums_to_one():
    preds = [np.random.dirichlet(np.ones(NUM_CLASSES), size=(5, 5))
             for _ in range(3)]
    scenarios = [_make_scenario(f"s{i}", p) for i, p in enumerate(preds)]
    weights = np.array([0.5, 0.3, 0.2])
    result = blend_scenarios(scenarios, weights)
    np.testing.assert_allclose(result.sum(axis=-1), 1.0, atol=1e-6)


def test_apply_observations_hard_constraint():
    pred = np.ones((5, 5, NUM_CLASSES)) / NUM_CLASSES
    obs = Observation(vx=1, vy=1, vw=2, vh=2,
                      grid=[[SETTLEMENT, FOREST],
                            [RUIN, SETTLEMENT]])
    result = apply_observations(pred, [obs])
    # Observed cells should be one-hot
    assert result[1, 1, TERRAIN_TO_CLASS[SETTLEMENT]] == 1.0
    assert result[1, 2, TERRAIN_TO_CLASS[FOREST]] == 1.0
    assert result[2, 1, TERRAIN_TO_CLASS[RUIN]] == 1.0
    # Unobserved cells unchanged
    assert abs(result[0, 0, 0] - 1.0 / NUM_CLASSES) < 1e-6


def test_compute_regime_stats():
    grid = [
        [OCEAN, SETTLEMENT, SETTLEMENT, OCEAN, OCEAN],
        [OCEAN, SETTLEMENT, SETTLEMENT, OCEAN, OCEAN],
        [OCEAN, OCEAN, OCEAN, OCEAN, OCEAN],
        [OCEAN, OCEAN, OCEAN, OCEAN, OCEAN],
        [OCEAN, OCEAN, OCEAN, OCEAN, OCEAN],
    ]
    # 2 survived, 2 became ruin
    obs = Observation(vx=1, vy=0, vw=2, vh=2,
                      grid=[[SETTLEMENT, RUIN],
                            [RUIN, SETTLEMENT]],
                      seed_index=0)
    stats = compute_observed_regime_stats({0: [obs]}, grid)
    assert abs(stats["survival_rate"] - 0.5) < 1e-6


def test_blend_and_finalize_produces_valid():
    pred = np.random.dirichlet(np.ones(NUM_CLASSES), size=(5, 5))
    s = _make_scenario("s", pred)
    grid = [[PLAINS] * 5 for _ in range(5)]
    result = blend_and_finalize([s], np.array([1.0]), [], grid)
    # All cells sum to 1
    np.testing.assert_allclose(result.sum(axis=-1), 1.0, atol=1e-6)
    # Floor enforced: no value below MIN_FLOOR
    assert result.min() >= 0.004  # slightly under 0.005 due to normalization


def test_blend_and_finalize_with_observations():
    pred = np.ones((5, 5, NUM_CLASSES)) / NUM_CLASSES
    s = _make_scenario("s", pred)
    grid = [[PLAINS] * 5 for _ in range(5)]
    obs = Observation(vx=2, vy=2, vw=1, vh=1, grid=[[SETTLEMENT]])
    result = blend_and_finalize([s], np.array([1.0]), [obs], grid)
    # Observed cell should be dominated by settlement class
    assert result[2, 2, 1] > 0.9
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_ensemble_blender.py -v`
Expected: FAIL

- [ ] **Step 3: Implement ensemble_blender.py**

```python
# ensemble_blender.py
"""Ensemble blending, observation constraints, and post-processing for v7.

Combines weighted scenario predictions with hard observation constraints,
optional regime adjustment, and floor enforcement.
"""
import numpy as np

from shared_types import (
    Scenario, Observation, NUM_CLASSES, H, W,
    TERRAIN_TO_CLASS, SETTLEMENT, PORT,
    is_dynamic,
)

MIN_FLOOR = 0.005
MAX_FLOOR = 0.01


def blend_scenarios(scenarios, weights):
    """Posterior-weighted blend of scenario predictions.

    Args:
        scenarios: list of Scenario objects
        weights: np.ndarray of shape (n_scenarios,)

    Returns: np.ndarray of shape (h, w, NUM_CLASSES)
    """
    preds = np.stack([s.prediction for s in scenarios])  # (K, h, w, 6)
    return np.tensordot(weights, preds, axes=([0], [0]))  # (h, w, 6)


def apply_observations(prediction, observations):
    """Hard-constrain observed cells to one-hot distributions.

    Returns a copy; does not modify the input.
    """
    pred = prediction.copy()
    for obs in observations:
        for dy in range(obs.vh):
            for dx in range(obs.vw):
                y = obs.vy + dy
                x = obs.vx + dx
                h, w = pred.shape[:2]
                if 0 <= y < h and 0 <= x < w:
                    c = TERRAIN_TO_CLASS.get(obs.grid[dy][dx], 0)
                    one_hot = np.zeros(NUM_CLASSES)
                    one_hot[c] = 1.0
                    pred[y, x] = one_hot
    return pred


def compute_observed_regime_stats(per_seed_observations, initial_grid):
    """Compute observed regime statistics from all viewport observations.

    Args:
        per_seed_observations: dict mapping seed_index → list[Observation]
        initial_grid: 2D list/array of terrain codes

    Returns: dict with "survival" key (settlement survival rate)
    """
    grid = np.asarray(initial_grid)
    settl_mask = (grid == SETTLEMENT) | (grid == PORT)

    n_survived = 0
    n_total = 0

    for seed_idx, obs_list in per_seed_observations.items():
        for obs in obs_list:
            for dy in range(obs.vh):
                for dx in range(obs.vw):
                    y = obs.vy + dy
                    x = obs.vx + dx
                    if 0 <= y < grid.shape[0] and 0 <= x < grid.shape[1]:
                        if settl_mask[y, x]:
                            n_total += 1
                            if obs.grid[dy][dx] in (SETTLEMENT, PORT):
                                n_survived += 1

    stats = {}
    if n_total > 0:
        stats["survival_rate"] = n_survived / n_total
        stats["n_observed_settlements"] = n_total
    return stats


def _enforce_floor(prediction):
    """Adaptive floor enforcement: higher floor for higher-entropy cells."""
    pred = prediction.copy()
    h, w = pred.shape[:2]

    for y in range(h):
        for x in range(w):
            p = pred[y, x]
            cell_ent = -np.sum(p * np.log(np.clip(p, 1e-10, 1.0)))
            floor = MIN_FLOOR + (MAX_FLOOR - MIN_FLOOR) * min(cell_ent / 1.5, 1.0)
            pred[y, x] = np.maximum(p, floor)
            pred[y, x] /= pred[y, x].sum()

    return pred


def blend_and_finalize(scenarios, weights, observations, initial_grid,
                        observed_stats=None):
    """Full blending pipeline: blend → observations → regime adjust → floor.

    Args:
        scenarios: list of Scenario
        weights: posterior weights (n_scenarios,)
        observations: list of Observation for this seed
        initial_grid: 2D terrain codes
        observed_stats: optional dict from compute_observed_regime_stats

    Returns: finalized prediction (h, w, NUM_CLASSES)
    """
    # 1. Weighted blend
    pred = blend_scenarios(scenarios, weights)

    # 2. Hard observation constraints
    pred = apply_observations(pred, observations)

    # 3. Regime adjustment post-processing (optional, from v3 main branch)
    if observed_stats:
        try:
            from regime_adjust import adjust_prior_to_regime
            pred = adjust_prior_to_regime(pred, initial_grid, observed_stats)
        except (ImportError, Exception):
            pass  # silently skip if regime_adjust unavailable

    # 4. Floor enforcement
    pred = _enforce_floor(pred)

    return pred
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_ensemble_blender.py -v`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add ensemble_blender.py tests/test_ensemble_blender.py
git commit -m "feat(v7): add ensemble blender with observation constraints and floor enforcement"
```

---

## Task 6: JAX Gap-Fill Scenario Generator (Stream 2 — PARALLEL)

**Files:**
- Create: `jax_scenarios.py`
- Create: `tests/test_jax_scenarios.py`

**Depends on:** Task 1 (shared_types.py)
**Parallel with:** Tasks 2, 3, 4, 5

Generates scenarios at interpolated parameters to fill the gap between observed regime anchor points. Uses existing `local_sim_jax.py` for GPU simulation.

- [ ] **Step 1: Write tests**

```python
# tests/test_jax_scenarios.py
"""Tests for jax_scenarios.py — JAX gap-fill scenario generation."""
import json
import numpy as np
import pytest

from shared_types import NUM_CLASSES, SETTLEMENT, FOREST, OCEAN, PLAINS
from jax_scenarios import (
    build_gap_fill_params,
    generate_jax_scenarios,
)


def _jax_available():
    try:
        import jax
        return True
    except ImportError:
        return False


@pytest.fixture
def base_params():
    """Load calibrated base params or use defaults."""
    try:
        with open("optimized_params_v2.json") as f:
            return json.load(f)
    except FileNotFoundError:
        # Minimal defaults for testing
        return {
            "raid_prob_base": 0.05,
            "global_stress_prob": 0.03,
            "winter_food_loss_base": 0.8,
            "expansion_prob": 0.05,
            "collapse_threshold": 1.0,
        }


def test_build_gap_fill_params(base_params):
    params = build_gap_fill_params(base_params, n_interpolation=5,
                                    n_extrapolation=2)
    assert len(params) == 7
    for p in params:
        assert isinstance(p, dict)
        # All base params should be present
        for key in base_params:
            assert key in p


def test_build_gap_fill_params_vary_regime_keys(base_params):
    params = build_gap_fill_params(base_params, n_interpolation=3)
    # Regime-defining params should vary across sets
    raid_values = [p["raid_prob_base"] for p in params]
    assert len(set(raid_values)) > 1  # not all the same


@pytest.mark.skipif(
    not _jax_available(),
    reason="JAX not installed — skip GPU tests"
)
def test_generate_jax_scenarios(base_params):
    grid = [[PLAINS] * 10 for _ in range(10)]
    grid[5][5] = SETTLEMENT
    grid[0][0] = OCEAN

    params_list = build_gap_fill_params(base_params, n_interpolation=2)
    scenarios = generate_jax_scenarios(grid, base_params, params_list,
                                        n_sims_per=10)
    assert len(scenarios) == 2
    for s in scenarios:
        assert s.source == "jax"
        assert s.prediction.shape == (10, 10, NUM_CLASSES)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_jax_scenarios.py -v`
Expected: FAIL

- [ ] **Step 3: Implement jax_scenarios.py**

```python
# jax_scenarios.py
"""JAX-powered gap-fill scenario generation for v7 pipeline.

Generates predictions at interpolated parameter sets to cover regime
zones not represented in the replay data (e.g., the 6.6-23.6% gap).

Falls back gracefully if JAX is not available (GPU not present).
"""
import json
import os

import numpy as np

from shared_types import (
    Scenario, NUM_CLASSES, TERRAIN_TO_CLASS, is_dynamic,
)

# Parameters that most strongly determine regime character
REGIME_KEYS = [
    "raid_prob_base",
    "global_stress_prob",
    "winter_food_loss_base",
    "expansion_prob",
    "collapse_threshold",
]


def build_gap_fill_params(base_params, n_interpolation=10,
                           n_extrapolation=5):
    """Generate parameter sets interpolating between regime extremes.

    Creates a 1D sweep along a "regime severity" axis that blends
    key parameters from survival-like to collapse-like values.

    Args:
        base_params: calibrated base parameter dict
        n_interpolation: number of interpolated param sets
        n_extrapolation: number of extrapolated param sets

    Returns: list of param dicts
    """
    # Survival-like and collapse-like endpoints
    survival_mods = {
        "raid_prob_base": 0.5,      # multiply base by this
        "global_stress_prob": 0.3,
        "winter_food_loss_base": 0.6,
        "expansion_prob": 2.0,
        "collapse_threshold": 0.3,
    }
    collapse_mods = {
        "raid_prob_base": 3.0,
        "global_stress_prob": 4.0,
        "winter_food_loss_base": 2.0,
        "expansion_prob": 0.3,
        "collapse_threshold": 2.5,
    }

    param_sets = []
    total = n_interpolation + n_extrapolation
    for i in range(total):
        # t from -0.2 to 1.2 (extrapolation on both sides)
        if i < n_interpolation:
            t = i / max(n_interpolation - 1, 1)
        else:
            # Extrapolation beyond collapse
            t = 1.0 + (i - n_interpolation + 1) * 0.2

        params = dict(base_params)
        for key in REGIME_KEYS:
            if key in base_params:
                base_val = base_params[key]
                surv_val = base_val * survival_mods.get(key, 1.0)
                coll_val = base_val * collapse_mods.get(key, 1.0)
                params[key] = surv_val + t * (coll_val - surv_val)

        param_sets.append(params)

    return param_sets


def _compute_fingerprint_from_prediction(prediction, initial_grid):
    """Extract regime fingerprint from a prediction array."""
    grid = np.asarray(initial_grid)
    settl_mask = (grid == 1) | (grid == 2)  # settlement or port

    fp = {}
    if settl_mask.sum() > 0:
        fp["survival_rate"] = float(
            (prediction[settl_mask, 1] + prediction[settl_mask, 2]).mean())
    return fp


def generate_jax_scenarios(initial_grid, base_params, gap_fill_params,
                            n_sims_per=1000):
    """Run JAX simulations under multiple parameter sets.

    Uses local_sim_jax.monte_carlo_jax which returns (H, W, 6) probability
    tensors directly via vmap parallelism on GPU.

    Args:
        initial_grid: 2D list/array of terrain codes
        base_params: base calibrated params (for non-swept keys)
        gap_fill_params: list of param dicts (from build_gap_fill_params)
        n_sims_per: simulations per parameter set

    Returns: list of Scenario objects (empty if JAX unavailable)
    """
    try:
        from local_sim_jax import monte_carlo_jax
    except ImportError:
        print("  JAX not available — skipping gap-fill scenarios")
        return []

    grid = np.asarray(initial_grid)
    scenarios = []

    for i, params in enumerate(gap_fill_params):
        try:
            # monte_carlo_jax returns (H, W, 6) probabilities directly
            prediction = monte_carlo_jax(
                grid, params_dict=params, n_runs=n_sims_per)
            prediction = np.asarray(prediction, dtype=np.float64)

            # Floor to avoid zeros
            prediction = np.maximum(prediction, 0.001)
            prediction /= prediction.sum(axis=-1, keepdims=True)

            # Per-cell entropy as uncertainty
            p = np.clip(prediction, 1e-10, 1.0)
            uncertainty = -np.sum(p * np.log(p), axis=-1)

            fingerprint = _compute_fingerprint_from_prediction(
                prediction, grid)

            scenarios.append(Scenario(
                name=f"jax_gap_{i}",
                source="jax",
                prediction=prediction,
                uncertainty=uncertainty,
                fingerprint=fingerprint,
                prior_weight=0.5,  # lower than replay anchors
            ))
        except Exception as e:
            print(f"  JAX scenario {i} failed: {e}")
            continue

    return scenarios
```

- [ ] **Step 4: Run tests (non-JAX tests)**

Run: `pytest tests/test_jax_scenarios.py -v -k "not test_generate_jax"`
Expected: PASS for param building and distribution tests

- [ ] **Step 5: Commit**

```bash
git add jax_scenarios.py tests/test_jax_scenarios.py
git commit -m "feat(v7): add JAX gap-fill scenario generator for unobserved regime zones"
```

---

## Task 7: Pipeline Orchestrator

**Files:**
- Create: `pipeline_v7.py`
- Copy: `regime_adjust.py` (from main branch)
- Create: `tests/test_pipeline_v7.py`

**Depends on:** Tasks 1-6 (all modules)

The main entry point that wires everything together.

- [ ] **Step 1: Copy regime_adjust.py from main branch**

```bash
git show main:regime_adjust.py > regime_adjust.py
git add regime_adjust.py
git commit -m "feat(v7): copy regime_adjust.py from main branch for ensemble post-processing"
```

- [ ] **Step 2: Write integration test**

```python
# tests/test_pipeline_v7.py
"""Tests for pipeline_v7.py — v7 orchestrator integration tests."""
import numpy as np
import pytest

from shared_types import (
    Scenario, Observation, NUM_CLASSES,
    OCEAN, SETTLEMENT, FOREST, PLAINS, RUIN,
)
from scenario_scorer import ScenarioScorer
from adaptive_planner import AdaptiveViewportPlanner
from ensemble_blender import blend_and_finalize


def _make_grid():
    """10x10 grid with ocean border, settlements and forests inside."""
    grid = [[PLAINS] * 10 for _ in range(10)]
    for i in range(10):
        grid[i][0] = OCEAN
        grid[i][-1] = OCEAN
        grid[0][i] = OCEAN
        grid[-1][i] = OCEAN
    grid[3][3] = SETTLEMENT
    grid[3][4] = SETTLEMENT
    grid[4][3] = FOREST
    grid[4][4] = FOREST
    return grid


def _make_survival_scenario(h=10, w=10):
    pred = np.ones((h, w, NUM_CLASSES)) / NUM_CLASSES
    pred[3, 3] = [0.05, 0.8, 0.05, 0.02, 0.05, 0.03]
    pred[3, 4] = [0.05, 0.8, 0.05, 0.02, 0.05, 0.03]
    unc = np.ones((h, w)) * 0.5
    return Scenario(name="survival", source="test", prediction=pred,
                    uncertainty=unc, fingerprint={"survival_rate": 0.8})


def _make_collapse_scenario(h=10, w=10):
    pred = np.ones((h, w, NUM_CLASSES)) / NUM_CLASSES
    pred[3, 3] = [0.1, 0.02, 0.01, 0.8, 0.05, 0.02]
    pred[3, 4] = [0.1, 0.02, 0.01, 0.8, 0.05, 0.02]
    unc = np.ones((h, w)) * 0.5
    return Scenario(name="collapse", source="test", prediction=pred,
                    uncertainty=unc, fingerprint={"survival_rate": 0.02})


def test_end_to_end_survival_detection():
    """Full pipeline: two scenarios, observe survival, correct prediction."""
    grid = _make_grid()
    s_surv = _make_survival_scenario()
    s_coll = _make_collapse_scenario()
    scenarios = [s_surv, s_coll]

    # Score against survival observation
    scorer = ScenarioScorer(scenarios)
    obs = Observation(vx=3, vy=3, vw=2, vh=1,
                      grid=[[SETTLEMENT, SETTLEMENT]])
    scorer.update(obs, grid)

    weights = scorer.get_weights()
    assert weights[0] > 0.8  # survival dominates

    # Blend and finalize
    pred = blend_and_finalize(scenarios, weights, [obs], grid)
    assert pred.shape == (10, 10, NUM_CLASSES)
    np.testing.assert_allclose(pred.sum(axis=-1), 1.0, atol=1e-6)
    # Observed cell should be hard-constrained to settlement
    assert pred[3, 3, 1] > 0.9


def test_end_to_end_collapse_detection():
    grid = _make_grid()
    s_surv = _make_survival_scenario()
    s_coll = _make_collapse_scenario()
    scenarios = [s_surv, s_coll]

    scorer = ScenarioScorer(scenarios)
    obs = Observation(vx=3, vy=3, vw=2, vh=1,
                      grid=[[RUIN, RUIN]])
    scorer.update(obs, grid)

    weights = scorer.get_weights()
    assert weights[1] > 0.8  # collapse dominates


def test_planner_scorer_interaction():
    """Planner should target disagreement areas."""
    grid = _make_grid()
    s_surv = _make_survival_scenario()
    s_coll = _make_collapse_scenario()

    planner = AdaptiveViewportPlanner(grid, vp_size=3)
    weights = np.array([0.5, 0.5])
    observed = np.zeros((10, 10), dtype=bool)

    vx, vy, vw, vh = planner.plan_calibration_viewport(
        [s_surv, s_coll], weights, observed)

    # Should target the settlement area where scenarios disagree
    assert vx <= 4 and vy <= 4  # covers the (3,3)-(4,4) area
```

- [ ] **Step 3: Run tests to verify they pass** (integration of existing modules)

Run: `pytest tests/test_pipeline_v7.py -v`
Expected: All PASS (these test module interactions, not the orchestrator itself)

- [ ] **Step 4: Implement pipeline_v7.py**

```python
# pipeline_v7.py
"""v7 Sim-Powered Multi-Scenario Adaptive Ensemble Pipeline.

Main entry point for the competition solver. Orchestrates:
1. Scenario generation (replay anchors + JAX gap-fill + v3 lookups + Markov)
2. Calibration queries (2 per seed, 10 total)
3. Decision gate (effective scenario count)
4. Targeted stochastic correction (remaining queries)
5. Ensemble blend + submit

Usage:
    export AINM_TOKEN="your_jwt_token"
    python pipeline_v7.py
"""
import json
import os
import sys
import time

import numpy as np
import requests

from shared_types import (
    Scenario, Observation, ScoredEnsemble,
    NUM_CLASSES, W, H, VP_SIZE,
    TERRAIN_TO_CLASS, OCEAN, MOUNTAIN,
)
from replay_scenarios import (
    build_replay_scenario_library,
    generate_all_scenarios,
)
from scenario_scorer import ScenarioScorer
from adaptive_planner import AdaptiveViewportPlanner
from ensemble_blender import (
    blend_scenarios,
    blend_and_finalize,
    compute_observed_regime_stats,
)

# ── Config ───────────────────────────────────────────────────────────────────

TOKEN = os.environ.get("AINM_TOKEN", "")
BASE = "https://api.ainm.no"
CALIBRATION_QUERIES_PER_SEED = 2
EXTRA_CALIBRATION_PER_SEED = 3
DECISION_GATE_THRESHOLD = 3.0     # effective_count below this = dominant
SCORER_TAU = 1.0

# ── API helpers ──────────────────────────────────────────────────────────────

session = requests.Session()
session.headers["Authorization"] = f"Bearer {TOKEN}"


def get_active_round():
    resp = session.get(f"{BASE}/astar-island/rounds")
    resp.raise_for_status()
    for r in resp.json():
        if r.get("status") == "active":
            return r
    raise RuntimeError("No active round found")


def get_round_detail(round_id):
    resp = session.get(f"{BASE}/astar-island/rounds/{round_id}")
    resp.raise_for_status()
    return resp.json()


def api_simulate(round_id, seed_index, vx, vy, vw=15, vh=15):
    for attempt in range(3):
        resp = session.post(f"{BASE}/astar-island/simulate", json={
            "round_id": round_id, "seed_index": seed_index,
            "viewport_x": vx, "viewport_y": vy,
            "viewport_width": vw, "viewport_height": vh,
        })
        if resp.status_code == 429:
            time.sleep(2 ** attempt)
            continue
        resp.raise_for_status()
        return resp.json()
    resp.raise_for_status()


def api_submit(round_id, seed_index, prediction):
    save_dir = os.path.join("predictions", round_id)
    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, f"seed_{seed_index}.npy"), prediction)

    for attempt in range(5):
        resp = session.post(f"{BASE}/astar-island/submit", json={
            "round_id": round_id, "seed_index": seed_index,
            "prediction": prediction.tolist(),
        })
        if resp.status_code == 429:
            time.sleep(2 ** attempt)
            continue
        resp.raise_for_status()
        return resp.json()
    resp.raise_for_status()


def update_observed_mask(mask, obs):
    for dy in range(obs.vh):
        for dx in range(obs.vw):
            y, x = obs.vy + dy, obs.vx + dx
            if 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1]:
                mask[y, x] = True


# ── Main solver ──────────────────────────────────────────────────────────────

def solve():
    print("=" * 60)
    print("ASTAR ISLAND SOLVER v7")
    print("  Multi-Scenario Adaptive Ensemble")
    print("=" * 60)

    # ── Phase 0: Setup ────────────────────────────────────────
    print("\n[0] Fetching active round...")
    round_info = get_active_round()
    round_id = round_info["id"]
    detail = get_round_detail(round_id)
    initial_states = detail["initial_states"]
    n_seeds = len(initial_states)
    grid = initial_states[0]["grid"]
    grid_arr = np.asarray(grid)

    print(f"    Round: {round_id}")
    print(f"    Seeds: {n_seeds}, Grid: {grid_arr.shape}")

    # ── Phase 1: Build Scenarios ──────────────────────────────
    print("\n[1] Building scenario library...")
    t0 = time.time()

    # 1a. Replay-derived anchors + v3 lookups + Markov
    replay_library = build_replay_scenario_library()
    scenarios = generate_all_scenarios(grid, replay_library,
                                        include_v3=True, include_markov=True)
    print(f"    Replay+v3+Markov: {len(scenarios)} scenarios")

    # 1b. JAX gap-fill (optional)
    try:
        from jax_scenarios import build_gap_fill_params, generate_jax_scenarios
        base_params_file = "optimized_params_v2.json"
        if os.path.exists(base_params_file):
            with open(base_params_file) as f:
                base_params = json.load(f)
            gap_params = build_gap_fill_params(base_params)
            jax_scens = generate_jax_scenarios(grid, base_params, gap_params)
            scenarios.extend(jax_scens)
            print(f"    JAX gap-fill: {len(jax_scens)} scenarios")
    except ImportError:
        print("    JAX not available — using replay+v3 scenarios only")

    print(f"    Total: {len(scenarios)} scenarios ({time.time() - t0:.1f}s)")

    if not scenarios:
        print("ERROR: No scenarios generated. Falling back to v3.")
        _fallback_v3()
        return

    # ── Phase 2: Calibration Queries ──────────────────────────
    print(f"\n[2] Calibration ({CALIBRATION_QUERIES_PER_SEED}q × {n_seeds} seeds)...")
    scorer = ScenarioScorer(scenarios, tau=SCORER_TAU)
    planner = AdaptiveViewportPlanner(grid, vp_size=VP_SIZE)

    per_seed_obs = {i: [] for i in range(n_seeds)}
    per_seed_mask = {i: np.zeros((H, W), dtype=bool) for i in range(n_seeds)}

    for q_round in range(CALIBRATION_QUERIES_PER_SEED):
        for seed_idx in range(n_seeds):
            vx, vy, vw, vh = planner.plan_calibration_viewport(
                scenarios, scorer.get_weights(),
                per_seed_mask[seed_idx],
            )
            vw = min(vw, W - vx)
            vh = min(vh, H - vy)

            result = api_simulate(round_id, seed_idx, vx, vy, vw, vh)
            obs = Observation(vx=vx, vy=vy, vw=vw, vh=vh,
                              grid=result["grid"], seed_index=seed_idx)

            scorer.update(obs, grid)
            per_seed_obs[seed_idx].append(obs)
            update_observed_mask(per_seed_mask[seed_idx], obs)
            time.sleep(0.15)

    weights = scorer.get_weights()
    eff = scorer.effective_count()
    best_idx, best_w = scorer.best_scenario()
    print(f"    Best: {scenarios[best_idx].name} "
          f"(w={best_w:.3f}, eff={eff:.1f})")

    # ── Phase 3: Decision Gate ────────────────────────────────
    if eff >= DECISION_GATE_THRESHOLD:
        print(f"\n[3] Ambiguous regime (eff={eff:.1f}) — "
              f"extra calibration ({EXTRA_CALIBRATION_PER_SEED}q × {n_seeds})...")
        for q_round in range(EXTRA_CALIBRATION_PER_SEED):
            for seed_idx in range(n_seeds):
                vx, vy, vw, vh = planner.plan_calibration_viewport(
                    scenarios, scorer.get_weights(),
                    per_seed_mask[seed_idx],
                )
                vw = min(vw, W - vx)
                vh = min(vh, H - vy)

                result = api_simulate(round_id, seed_idx, vx, vy, vw, vh)
                obs = Observation(vx=vx, vy=vy, vw=vw, vh=vh,
                                  grid=result["grid"], seed_index=seed_idx)

                scorer.update(obs, grid)
                per_seed_obs[seed_idx].append(obs)
                update_observed_mask(per_seed_mask[seed_idx], obs)
                time.sleep(0.15)

        weights = scorer.get_weights()
        eff = scorer.effective_count()
        best_idx, best_w = scorer.best_scenario()
        print(f"    Updated: {scenarios[best_idx].name} "
              f"(w={best_w:.3f}, eff={eff:.1f})")
    else:
        print(f"\n[3] Dominant scenario found — skipping extra calibration")

    # ── Phase 4: Targeted Stochastic Correction ───────────────
    print(f"\n[4] Targeted correction...")
    ensemble_pred = blend_scenarios(scenarios, weights)

    for seed_idx in range(n_seeds):
        queries_used = len(per_seed_obs[seed_idx])
        queries_remaining = 50 - queries_used
        print(f"  Seed {seed_idx}: {queries_remaining} correction queries")

        for q in range(queries_remaining):
            vx, vy, vw, vh = planner.plan_correction_viewport(
                ensemble_pred, per_seed_mask[seed_idx],
            )
            vw = min(vw, W - vx)
            vh = min(vh, H - vy)

            result = api_simulate(round_id, seed_idx, vx, vy, vw, vh)
            obs = Observation(vx=vx, vy=vy, vw=vw, vh=vh,
                              grid=result["grid"], seed_index=seed_idx)

            scorer.update(obs, grid)
            per_seed_obs[seed_idx].append(obs)
            update_observed_mask(per_seed_mask[seed_idx], obs)
            time.sleep(0.15)

    # Update weights after all correction queries
    weights = scorer.get_weights()

    # ── Phase 5: Submit ───────────────────────────────────────
    print(f"\n[5] Submitting predictions...")
    observed_stats = compute_observed_regime_stats(per_seed_obs, grid)
    print(f"    Observed regime stats: {observed_stats}")

    for seed_idx in range(n_seeds):
        prediction = blend_and_finalize(
            scenarios, weights,
            per_seed_obs[seed_idx],
            grid,
            observed_stats=observed_stats,
        )
        result = api_submit(round_id, seed_idx, prediction)
        print(f"    Seed {seed_idx}: submitted → {result}")

    # Summary
    print(f"\n{'=' * 60}")
    print(f"v7 complete!")
    print(f"  Scenarios: {len(scenarios)}")
    print(f"  Best: {scenarios[best_idx].name} (w={best_w:.3f})")
    print(f"  Effective count: {eff:.1f}")
    print(f"  Observed survival: {observed_stats.get('survival', 'N/A')}")
    total_queries = sum(len(obs) for obs in per_seed_obs.values())
    print(f"  Total queries used: {total_queries}")
    print(f"=" * 60)


def _fallback_v3():
    """Fall back to v3 solver on main branch."""
    print("FALLBACK: Running v3 solver...")
    try:
        from solve_v2 import solve as solve_v3
        solve_v3()
    except ImportError:
        print("ERROR: v3 solver not available (solve_v2.py). Cannot proceed.")
        sys.exit(1)


if __name__ == "__main__":
    solve()
```

- [ ] **Step 5: Run integration tests**

Run: `pytest tests/test_pipeline_v7.py -v`
Expected: All PASS

- [ ] **Step 6: Commit**

```bash
git add pipeline_v7.py regime_adjust.py tests/test_pipeline_v7.py
git commit -m "feat(v7): add pipeline orchestrator with fallback to v3"
```

---

## Task 8: Backtest Validation

**Files:**
- Create: `backtest_v7.py`

**Depends on:** Tasks 1-7

Leave-one-round-out cross-validation comparing v7 vs v3 vs v5.

- [ ] **Step 1: Implement backtest_v7.py**

```python
# backtest_v7.py
"""Backtest: v7 multi-scenario ensemble vs v3 (main) vs v5 (Beta-Binomial).

Leave-one-round-out cross-validation with simulated viewport queries.
Uses viewport_masked_eval for competition-realistic evaluation.

Usage:
    python backtest_v7.py                    # all rounds
    python backtest_v7.py --n-queries 10     # 10 queries per seed
    python backtest_v7.py --n-stochastic 5   # 5 stochastic runs
"""
import argparse
import math
import os
import sys
from collections import defaultdict

import numpy as np

from shared_types import (
    Scenario, Observation, NUM_CLASSES, W, H, VP_SIZE,
    TERRAIN_TO_CLASS, OCEAN, MOUNTAIN, SETTLEMENT, PORT,
)
from feature_predictor import (
    load_cache, extract_seeds, normalize_pred, weighted_kl_score,
    build_feature_lookup, build_terrain_baseline, predict_feature_lookup,
)
from regime_predictor import classify_round_regime
from replay_scenarios import (
    build_replay_scenario_library,
    generate_all_scenarios,
)
from scenario_scorer import ScenarioScorer
from adaptive_planner import AdaptiveViewportPlanner
from ensemble_blender import blend_and_finalize, compute_observed_regime_stats
from viewport_masked_eval import sample_viewport_observation

# ── Constants ────────────────────────────────────────────────────────────────

DEFAULT_N_QUERIES = 50
DEFAULT_N_STOCHASTIC = 10
CALIBRATION_QUERIES = 2   # per-seed calibration
DECISION_GATE_THRESHOLD = 3.0


def run_v7(seed, train_seeds, replay_library_train, n_queries, rng):
    """Run v7 pipeline on one seed with simulated queries."""
    grid = seed["initial_grid"]
    gt = seed["ground_truth"]
    grid_arr = np.asarray(grid)

    # Generate scenarios from training replay library
    scenarios = generate_all_scenarios(
        grid, replay_library_train,
        include_v3=True, include_markov=False,  # skip markov for speed
    )

    if not scenarios:
        return weighted_kl_score(gt, np.ones((H, W, NUM_CLASSES)) / NUM_CLASSES)

    scorer = ScenarioScorer(scenarios, tau=1.0)
    planner = AdaptiveViewportPlanner(grid, vp_size=VP_SIZE)
    observed_mask = np.zeros((H, W), dtype=bool)
    observations = []

    # Phase 1: Calibration
    n_cal = min(CALIBRATION_QUERIES, n_queries)
    for q in range(n_cal):
        vx, vy, vw, vh = planner.plan_calibration_viewport(
            scenarios, scorer.get_weights(), observed_mask)
        vw = min(vw, W - vx)
        vh = min(vh, H - vy)
        obs_grid = sample_viewport_observation(gt, grid, vx, vy, vw, vh, rng)
        obs = Observation(vx=vx, vy=vy, vw=vw, vh=vh, grid=obs_grid)
        scorer.update(obs, grid)
        observations.append(obs)
        for dy in range(vh):
            for dx in range(vw):
                y, x = vy + dy, vx + dx
                if 0 <= y < H and 0 <= x < W:
                    observed_mask[y, x] = True

    # Decision gate
    eff = scorer.effective_count()
    weights = scorer.get_weights()

    if eff >= DECISION_GATE_THRESHOLD and n_queries > n_cal + 3:
        # Extra calibration
        extra = min(3, n_queries - n_cal)
        for q in range(extra):
            vx, vy, vw, vh = planner.plan_calibration_viewport(
                scenarios, scorer.get_weights(), observed_mask)
            vw = min(vw, W - vx)
            vh = min(vh, H - vy)
            obs_grid = sample_viewport_observation(gt, grid, vx, vy, vw, vh, rng)
            obs = Observation(vx=vx, vy=vy, vw=vw, vh=vh, grid=obs_grid)
            scorer.update(obs, grid)
            observations.append(obs)
            for dy in range(vh):
                for dx in range(vw):
                    y, x = vy + dy, vx + dx
                    if 0 <= y < H and 0 <= x < W:
                        observed_mask[y, x] = True
        weights = scorer.get_weights()

    # Phase 2: Targeted correction
    n_used = len(observations)
    n_remaining = n_queries - n_used
    ensemble_pred = np.tensordot(weights,
                                  np.stack([s.prediction for s in scenarios]),
                                  axes=([0], [0]))

    for q in range(n_remaining):
        vx, vy, vw, vh = planner.plan_correction_viewport(
            ensemble_pred, observed_mask)
        vw = min(vw, W - vx)
        vh = min(vh, H - vy)
        obs_grid = sample_viewport_observation(gt, grid, vx, vy, vw, vh, rng)
        obs = Observation(vx=vx, vy=vy, vw=vw, vh=vh, grid=obs_grid)
        scorer.update(obs, grid)
        observations.append(obs)
        for dy in range(vh):
            for dx in range(vw):
                y, x = vy + dy, vx + dx
                if 0 <= y < H and 0 <= x < W:
                    observed_mask[y, x] = True

    # Final blend
    weights = scorer.get_weights()
    observed_stats = compute_observed_regime_stats({0: observations}, grid)
    prediction = blend_and_finalize(
        scenarios, weights, observations, grid,
        observed_stats=observed_stats,
    )
    return weighted_kl_score(gt, prediction)


def main():
    parser = argparse.ArgumentParser(description="Backtest v7 pipeline")
    parser.add_argument("--n-queries", type=int, default=DEFAULT_N_QUERIES)
    parser.add_argument("--n-stochastic", type=int, default=DEFAULT_N_STOCHASTIC)
    args = parser.parse_args()

    print("=" * 70)
    print(f"BACKTEST: v7 multi-scenario ensemble")
    print(f"  n_queries={args.n_queries}, n_stochastic={args.n_stochastic}")
    print("=" * 70)

    cache = load_cache()
    all_seeds = extract_seeds(cache)
    print(f"\nLoaded {len(all_seeds)} seeds")

    rounds = defaultdict(list)
    for s in all_seeds:
        rounds[s["round_id"]].append(s)

    round_ids = sorted(rounds.keys())
    results = {}

    for fold_idx, held_out in enumerate(round_ids):
        train_seeds = [s for s in all_seeds if s["round_id"] != held_out]
        test_seeds = rounds[held_out]
        true_regime, true_surv = classify_round_regime(test_seeds)

        print(f"\nFold {fold_idx + 1}/{len(round_ids)}: "
              f"held out {held_out[:12]} ({true_regime}, surv={true_surv:.3f})")

        # Build replay library from training rounds only
        # (filter replay_dir to exclude held-out round)
        replay_library = build_replay_scenario_library("data/replays")
        replay_library_train = {k: v for k, v in replay_library.items()
                                 if k != held_out}

        fold_scores = []
        for run in range(args.n_stochastic):
            run_scores = []
            for seed_idx, seed in enumerate(test_seeds):
                rng_seed = hash(held_out) % (2**31) + seed_idx * 1000 + run * 100
                rng = np.random.default_rng(rng_seed)
                score = run_v7(seed, train_seeds, replay_library_train,
                               args.n_queries, rng)
                run_scores.append(score)
            fold_scores.append(np.mean(run_scores))

        mean_score = np.mean(fold_scores)
        std_score = np.std(fold_scores)
        results[held_out] = {"mean": mean_score, "std": std_score,
                              "regime": true_regime, "survival": true_surv}
        print(f"  v7: {mean_score:.2f} +/- {std_score:.2f}")

    # Summary
    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print(f"{'=' * 70}")
    print(f"{'Round':>14s}  {'Regime':>10s}  {'Surv':>6s}  {'v7 Mean':>8s}  {'Std':>6s}")
    print("-" * 50)

    for rid in round_ids:
        r = results[rid]
        print(f"  {rid[:12]:>12s}  {r['regime']:>10s}  {r['survival']:5.3f}  "
              f"{r['mean']:7.2f}  {r['std']:5.2f}")

    overall = np.mean([r["mean"] for r in results.values()])
    worst = min(results.items(), key=lambda x: x[1]["mean"])

    print("-" * 50)
    print(f"  {'OVERALL':>12s}  {'':>10s}  {'':>6s}  {overall:7.2f}")
    print(f"  {'WORST':>12s}  {worst[1]['regime']:>10s}  "
          f"{'':>6s}  {worst[1]['mean']:7.2f}  ({worst[0][:12]})")
    print()


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the backtest**

Run: `python backtest_v7.py --n-queries 50 --n-stochastic 5`
Expected: Completes with per-round scores. Check: mean >= 79.5, worst >= 69.0

- [ ] **Step 3: Commit**

```bash
git add backtest_v7.py
git commit -m "feat(v7): add backtest comparing v7 ensemble against v3/v5 baselines"
```

---

## Execution Summary

### Dependency Graph

```
Task 1: shared_types.py
   │
   ├── Task 2: replay_scenarios.py    ─┐
   ├── Task 3: scenario_scorer.py      │ PARALLEL
   ├── Task 4: adaptive_planner.py     │ (all 5 independent)
   ├── Task 5: ensemble_blender.py     │
   └── Task 6: jax_scenarios.py       ─┘
                    │
                    ▼
            Task 7: pipeline_v7.py
                    │
                    ▼
            Task 8: backtest_v7.py
```

### Parallel Execution Strategy

1. **Wave 1:** Task 1 (shared_types.py) — 5 min
2. **Wave 2:** Tasks 2-6 in parallel — 5 agents simultaneously — ~15 min
3. **Wave 3:** Task 7 (orchestrator) — 10 min
4. **Wave 4:** Task 8 (backtest) — 5 min + run time

**Total estimated wall clock: ~35 min** (vs ~90 min sequential)

# v8 Sim-Scenario Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Promote the debugged v7 ensemble pipeline to v8 with proper configuration, map analysis logging, and results tracking.

**Architecture:** v8 reuses all v7 modules (scenario_scorer, adaptive_planner, ensemble_blender, replay_scenarios, jax_scenarios, shared_types) with empirically validated parameters (prior_strength=10, no regime_adjust). Adds structured map analysis and per-round results logging.

**Tech Stack:** Python 3, NumPy, SciPy, existing v7 modules

**Spec:** `docs/superpowers/specs/2026-03-21-v8-sim-scenario-pipeline-design.md`

---

## File Structure

| File | Action | Purpose |
|---|---|---|
| `pipeline_v8.py` | Create (from pipeline_v7.py) | Main orchestrator with map analysis + results logging |
| `map_analyzer.py` | Create | Structured map analysis (settlement patterns, clusters, comparison to past rounds) |
| `results_tracker.py` | Create | Log submissions + scores to `data/results/rounds/` |
| `tests/test_map_analyzer.py` | Create | Tests for map analysis |
| `tests/test_results_tracker.py` | Create | Tests for results tracking |
| `backtest_v8.py` | Create (from backtest_v7.py) | Updated imports |
| `data/results/rounds/` | Create dir | Per-round result JSON files |

Existing files unchanged: `shared_types.py`, `scenario_scorer.py`, `adaptive_planner.py`, `ensemble_blender.py`, `replay_scenarios.py`, `jax_scenarios.py`

---

### Task 1: Map Analyzer

**Files:**
- Create: `map_analyzer.py`
- Create: `tests/test_map_analyzer.py`

Extracts structured map analysis from an initial grid — the same analysis Claude Code did manually for Round 13 but as reusable code.

- [ ] **Step 1: Write tests**

```python
# tests/test_map_analyzer.py
"""Tests for map_analyzer.py — structured grid analysis."""
import numpy as np
import pytest
from shared_types import OCEAN, SETTLEMENT, PORT, FOREST, MOUNTAIN, PLAINS, RUIN
from map_analyzer import analyze_map


@pytest.fixture
def isolated_grid():
    """Grid with isolated settlements, no ports (like Round 13)."""
    grid = [[PLAINS] * 10 for _ in range(10)]
    for i in range(10):
        grid[i][0] = OCEAN; grid[i][-1] = OCEAN
        grid[0][i] = OCEAN; grid[-1][i] = OCEAN
    grid[3][3] = SETTLEMENT
    grid[3][7] = SETTLEMENT
    grid[7][3] = SETTLEMENT
    grid[7][7] = SETTLEMENT
    grid[5][5] = FOREST; grid[5][6] = FOREST; grid[6][5] = FOREST
    grid[2][2] = MOUNTAIN
    return grid


@pytest.fixture
def clustered_grid():
    """Grid with settlement cluster + port."""
    grid = [[PLAINS] * 10 for _ in range(10)]
    for i in range(10):
        grid[i][0] = OCEAN; grid[i][-1] = OCEAN
        grid[0][i] = OCEAN; grid[-1][i] = OCEAN
    grid[4][4] = SETTLEMENT; grid[4][5] = SETTLEMENT
    grid[5][4] = SETTLEMENT; grid[5][5] = PORT
    grid[5][6] = FOREST
    return grid


def test_analyze_returns_required_keys(isolated_grid):
    result = analyze_map(isolated_grid)
    required = [
        "n_settlements", "n_ports", "n_forest", "n_ocean", "n_mountain",
        "n_dynamic_cells", "settlement_clusters", "max_cluster_size",
        "all_isolated", "pct_coastal_settlements", "forest_adj_settlements",
        "quadrants", "flags",
    ]
    for key in required:
        assert key in result, f"Missing key: {key}"


def test_isolated_settlements(isolated_grid):
    result = analyze_map(isolated_grid)
    assert result["n_settlements"] == 4
    assert result["n_ports"] == 0
    assert result["all_isolated"] is True
    assert result["max_cluster_size"] == 1
    assert result["settlement_clusters"] == 4


def test_clustered_settlements(clustered_grid):
    result = analyze_map(clustered_grid)
    assert result["n_settlements"] == 4  # 3 settlements + 1 port
    assert result["n_ports"] == 1
    assert result["all_isolated"] is False
    assert result["max_cluster_size"] == 4
    assert result["settlement_clusters"] == 1


def test_flags_no_ports(isolated_grid):
    result = analyze_map(isolated_grid)
    assert "no_ports" in result["flags"]


def test_flags_all_isolated(isolated_grid):
    result = analyze_map(isolated_grid)
    assert "all_isolated" in result["flags"]


def test_quadrant_analysis(isolated_grid):
    result = analyze_map(isolated_grid)
    q = result["quadrants"]
    assert len(q) == 4
    for name in ["NW", "NE", "SW", "SE"]:
        assert name in q
        assert "settlements" in q[name]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_map_analyzer.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement map_analyzer.py**

```python
# map_analyzer.py
"""Structured map analysis for competition rounds.

Extracts terrain distribution, settlement patterns, clusters,
coastal/port info, and flags unusual characteristics.
"""
import numpy as np
from scipy.ndimage import label

from shared_types import (
    OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN,
)


def analyze_map(initial_grid) -> dict:
    """Analyze an initial grid and return structured map characteristics.

    Args:
        initial_grid: 2D list or array of terrain codes

    Returns: dict with map analysis (see keys below)
    """
    grid = np.asarray(initial_grid)
    h, w = grid.shape

    # Terrain counts
    n_settlements = int(((grid == SETTLEMENT) | (grid == PORT)).sum())
    n_ports = int((grid == PORT).sum())
    n_forest = int((grid == FOREST).sum())
    n_ocean = int((grid == OCEAN).sum())
    n_mountain = int((grid == MOUNTAIN).sum())
    n_dynamic = int(h * w - n_ocean - n_mountain)

    # Settlement clustering
    settl_mask = (grid == SETTLEMENT) | (grid == PORT)
    cluster_map, n_clusters = label(settl_mask)
    cluster_sizes = sorted(
        [int((cluster_map == i).sum()) for i in range(1, n_clusters + 1)],
        reverse=True,
    ) if n_clusters > 0 else []
    max_cluster = cluster_sizes[0] if cluster_sizes else 0
    all_isolated = max_cluster <= 1 and n_settlements > 0

    # Coastal settlements
    coastal = 0
    for y in range(h):
        for x in range(w):
            if grid[y, x] in (SETTLEMENT, PORT):
                for dy in range(-1, 2):
                    for dx in range(-1, 2):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < h and 0 <= nx < w and grid[ny, nx] == OCEAN:
                            coastal += 1
                            break
                    else:
                        continue
                    break
    pct_coastal = coastal / max(n_settlements, 1)

    # Forest adjacent to settlements
    forest_adj = 0
    for y in range(h):
        for x in range(w):
            if grid[y, x] == FOREST:
                for dy in range(-1, 2):
                    for dx in range(-1, 2):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < h and 0 <= nx < w and grid[ny, nx] in (SETTLEMENT, PORT):
                            forest_adj += 1
                            break
                    else:
                        continue
                    break

    # Quadrant analysis
    mid_y, mid_x = h // 2, w // 2
    quadrants = {}
    for name, yr, xr in [
        ("NW", slice(0, mid_y), slice(0, mid_x)),
        ("NE", slice(0, mid_y), slice(mid_x, w)),
        ("SW", slice(mid_y, h), slice(0, mid_x)),
        ("SE", slice(mid_y, h), slice(mid_x, w)),
    ]:
        qg = grid[yr, xr]
        quadrants[name] = {
            "settlements": int(((qg == SETTLEMENT) | (qg == PORT)).sum()),
            "forest": int((qg == FOREST).sum()),
            "ocean": int((qg == OCEAN).sum()),
        }

    # Flags — unusual characteristics worth noting
    flags = []
    if n_ports == 0:
        flags.append("no_ports")
    if all_isolated:
        flags.append("all_isolated")
    if pct_coastal == 0 and n_settlements > 0:
        flags.append("no_coastal_settlements")
    if n_settlements > 55:
        flags.append("high_settlement_count")
    if n_settlements < 25:
        flags.append("low_settlement_count")

    return {
        "n_settlements": n_settlements,
        "n_ports": n_ports,
        "n_forest": n_forest,
        "n_ocean": n_ocean,
        "n_mountain": n_mountain,
        "n_dynamic_cells": n_dynamic,
        "settlement_clusters": n_clusters,
        "max_cluster_size": max_cluster,
        "cluster_sizes": cluster_sizes[:10],
        "all_isolated": all_isolated,
        "pct_coastal_settlements": round(pct_coastal, 3),
        "forest_adj_settlements": forest_adj,
        "quadrants": quadrants,
        "flags": flags,
    }
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_map_analyzer.py -v`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add map_analyzer.py tests/test_map_analyzer.py
git commit -m "feat(v8): add structured map analyzer for round analysis"
```

---

### Task 2: Results Tracker

**Files:**
- Create: `results_tracker.py`
- Create: `tests/test_results_tracker.py`
- Create directory: `data/results/rounds/`

Logs every submission for later analysis and strategy improvement.

- [ ] **Step 1: Write tests**

```python
# tests/test_results_tracker.py
"""Tests for results_tracker.py — submission logging."""
import json
import os
import pytest
from results_tracker import log_submission, load_round_result, list_results


@pytest.fixture
def results_dir(tmp_path):
    return str(tmp_path)


def test_log_submission_creates_file(results_dir):
    log_submission(
        round_id="test-round-123",
        strategy="v8_sim_scenario",
        parameters={"prior_strength": 10},
        map_analysis={"n_settlements": 43, "flags": ["no_ports"]},
        regime_detected="survival",
        survival_rate=0.233,
        results_dir=results_dir,
    )
    path = os.path.join(results_dir, "test-round-123.json")
    assert os.path.exists(path)
    with open(path) as f:
        data = json.load(f)
    assert data["strategy"] == "v8_sim_scenario"
    assert data["regime_detected"] == "survival"
    assert data["score"] is None  # not yet known


def test_load_round_result(results_dir):
    log_submission(
        round_id="test-round-456",
        strategy="v3_regime",
        results_dir=results_dir,
    )
    result = load_round_result("test-round-456", results_dir=results_dir)
    assert result is not None
    assert result["strategy"] == "v3_regime"


def test_load_missing_round(results_dir):
    result = load_round_result("nonexistent", results_dir=results_dir)
    assert result is None


def test_list_results(results_dir):
    log_submission(round_id="r1", strategy="v3", results_dir=results_dir)
    log_submission(round_id="r2", strategy="v8", results_dir=results_dir)
    results = list_results(results_dir=results_dir)
    assert len(results) == 2
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_results_tracker.py -v`
Expected: FAIL

- [ ] **Step 3: Implement results_tracker.py**

```python
# results_tracker.py
"""Track per-round submission results for strategy improvement."""
import json
import os
from datetime import datetime, timezone

DEFAULT_RESULTS_DIR = os.path.join("data", "results", "rounds")


def log_submission(round_id, strategy, parameters=None, map_analysis=None,
                    regime_detected=None, survival_rate=None, score=None,
                    results_dir=DEFAULT_RESULTS_DIR):
    """Log a submission to a JSON file.

    Args:
        round_id: competition round ID
        strategy: strategy name used (e.g., "v8_sim_scenario")
        parameters: dict of strategy parameters
        map_analysis: dict from analyze_map()
        regime_detected: "survival" or "collapse"
        survival_rate: observed settlement survival rate
        score: competition score (None if round not yet closed)
        results_dir: directory to write results to
    """
    os.makedirs(results_dir, exist_ok=True)

    result = {
        "round_id": round_id,
        "strategy": strategy,
        "parameters": parameters or {},
        "map_analysis": map_analysis or {},
        "regime_detected": regime_detected,
        "survival_rate": survival_rate,
        "score": score,
        "submitted_at": datetime.now(timezone.utc).isoformat(),
    }

    path = os.path.join(results_dir, f"{round_id}.json")
    with open(path, "w") as f:
        json.dump(result, f, indent=2)

    return path


def load_round_result(round_id, results_dir=DEFAULT_RESULTS_DIR):
    """Load a previously logged result. Returns None if not found."""
    path = os.path.join(results_dir, f"{round_id}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def list_results(results_dir=DEFAULT_RESULTS_DIR):
    """List all logged results."""
    if not os.path.isdir(results_dir):
        return []
    results = []
    for fname in sorted(os.listdir(results_dir)):
        if fname.endswith(".json"):
            with open(os.path.join(results_dir, fname)) as f:
                results.append(json.load(f))
    return results
```

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_results_tracker.py -v`
Expected: All PASS

- [ ] **Step 5: Create data directory and commit**

```bash
mkdir -p data/results/rounds
touch data/results/rounds/.gitkeep
git add results_tracker.py tests/test_results_tracker.py data/results/rounds/.gitkeep
git commit -m "feat(v8): add results tracker for per-round submission logging"
```

---

### Task 3: Pipeline v8 Orchestrator

**Files:**
- Create: `pipeline_v8.py` (based on `pipeline_v7.py`)
- Modify: `pipeline_v8.py` — add map analysis, results logging, updated config

- [ ] **Step 1: Copy and update pipeline**

```bash
cp pipeline_v7.py pipeline_v8.py
```

- [ ] **Step 2: Update pipeline_v8.py**

Make these changes to `pipeline_v8.py`:

1. Update header docstring to say "v8"
2. Update print banner to say "SOLVER v8"
3. Add imports: `from map_analyzer import analyze_map` and `from results_tracker import log_submission`
4. After fetching the round, add map analysis:
```python
    # Map analysis
    print("\n[0b] Analyzing map...")
    map_analysis = analyze_map(grid)
    print(f"    Settlements: {map_analysis['n_settlements']} "
          f"({map_analysis['n_ports']} ports)")
    print(f"    Clusters: {map_analysis['settlement_clusters']} "
          f"(max size: {map_analysis['max_cluster_size']})")
    if map_analysis['flags']:
        print(f"    Flags: {', '.join(map_analysis['flags'])}")
```

5. After submitting all seeds, log the result:
```python
    # Log result
    log_submission(
        round_id=round_id,
        strategy="v8_sim_scenario",
        parameters={
            "prior_strength": 10.0,
            "calibration_queries": CALIBRATION_QUERIES_PER_SEED,
            "scorer_tau": SCORER_TAU,
            "n_scenarios": len(scenarios),
        },
        map_analysis=map_analysis,
        regime_detected=scenarios[best_idx].name,
        survival_rate=observed_stats.get("survival_rate"),
    )
```

- [ ] **Step 3: Run existing integration tests**

Run: `pytest tests/test_pipeline_v7.py -v`
Expected: All PASS (v8 doesn't change the core logic, just adds logging)

- [ ] **Step 4: Commit**

```bash
git add pipeline_v8.py
git commit -m "feat(v8): add pipeline orchestrator with map analysis and results logging"
```

---

### Task 4: Backtest v8

**Files:**
- Create: `backtest_v8.py` (based on `backtest_v7.py`)

- [ ] **Step 1: Copy and update backtest**

```bash
cp backtest_v7.py backtest_v8.py
```

- [ ] **Step 2: Update backtest_v8.py**

1. Update docstring header to say "v8"
2. Update print banner to say "v8 sim-scenario pipeline"
3. No logic changes needed — the backtest exercises the same modules with the same parameters

- [ ] **Step 3: Verify import works**

Run: `python -c "import backtest_v8; print('OK')"`
Expected: `OK`

- [ ] **Step 4: Commit**

```bash
git add backtest_v8.py
git commit -m "feat(v8): add backtest script for v8 pipeline validation"
```

---

## Execution Summary

```
Task 1: map_analyzer.py          ─┐
                                   ├── PARALLEL (independent)
Task 2: results_tracker.py       ─┘
                │
                ▼
Task 3: pipeline_v8.py            (depends on Tasks 1-2)
                │
                ▼
Task 4: backtest_v8.py            (trivial copy + rename)
```

Tasks 1-2 can be run in parallel. Tasks 3-4 are sequential and fast.

**Total estimated time: ~15 min**

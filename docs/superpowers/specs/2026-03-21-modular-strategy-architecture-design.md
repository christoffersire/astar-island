# Modular Strategy Architecture — Design Spec

**Date:** 2026-03-21
**Status:** proposed
**Branch:** Separate worktree from `torbjorn/test`

## Problem

The Astar Island competition codebase is monolithic: 73 Python files in root, constants duplicated across 4+ files, API helpers copied in every solver, no shared interface between strategies. This blocks:
- Automated strategy selection (no common interface to compare strategies)
- Unified backtesting (each strategy has its own hardcoded backtest script)
- Round coordination skills (no structured data flow between analysis → selection → prediction → review)
- The 160-minute round window is wasted — we submit in 60 seconds with no ability to dispatch parallel work

## Decisions Made

- **Restructure first, skills second.** Skills (Part 2 of the original prompt) are out of scope for this spec.
- **Approach 3: Packages for shared code, per-file strategies.** `core/` and `components/` are proper packages. Strategies are single files unless complexity demands a sub-package (v7 gets its own directory).
- **Shared map analysis, not per-strategy.** `analyze_map()` lives in `core/grid.py`. Strategies implement `recommended_for(map_analysis)` to express their fitness.
- **Components are shared building blocks.** Truly common code (feature lookup, Bayesian predictor, regime detection) goes in `components/`. Strategy-specific orchestration stays with the strategy.
- **Old root files stay.** Only strategy/core code moves into the new structure. Root scripts (backtests, analysis, optimization) are untouched.
- **Unified backtest as verification.** One `evaluation/backtest.py` that takes a Strategy object and runs leave-one-out. This is how we prove the restructure is correct.
- **Work in a separate worktree.** The live `torbjorn/test` branch is untouched until the restructure is verified.

## Architecture

### Dependency Graph

```
evaluation/  ──→  strategies/  ──→  components/  ──→  core/
                       │                                 ↑
                       └─────────────────────────────────┘
simulation/  ──→  core/
```

No reverse dependencies. No cycles. `core/` imports nothing from our codebase.

### Directory Structure

```
astar-island/
├── core/
│   ├── __init__.py
│   ├── api.py                  # Shared API client (deduplicated)
│   ├── types.py                # Constants, MapAnalysis, Observation, PredictionResult
│   ├── scoring.py              # KL divergence, competition metric
│   └── grid.py                 # analyze_map(), extract_context(), is_dynamic()
│
├── components/
│   ├── __init__.py
│   ├── feature_lookup.py       # Context-based transition tables
│   ├── bayesian_predictor.py   # DirichletCell, BayesianGridPredictor
│   ├── markov_predictor.py     # MarkovPredictor
│   ├── regime_detection.py     # Discrete + Beta-Binomial + viewport-based detection
│   ├── viewport_planning.py    # Entropy/importance/adaptive viewport placement
│   └── post_processing.py      # Floor enforcement, smoothing, normalization
│
├── strategies/
│   ├── __init__.py
│   ├── base.py                 # Strategy ABC
│   ├── registry.py             # Discovery, ranking, metadata
│   ├── v3_regime.py            # Regime detection + feature lookup (one file)
│   ├── v5_bayesian.py          # Dual Bayesian + Beta-Binomial blend (one file)
│   └── v7/                     # Multi-scenario adaptive ensemble
│       ├── __init__.py
│       ├── strategy.py         # V7Strategy class
│       ├── scenario_scorer.py
│       ├── ensemble_blender.py
│       ├── replay_scenarios.py
│       └── adaptive_planner.py
│
├── simulation/
│   ├── __init__.py
│   ├── local_sim.py            # CPU simulator
│   ├── local_sim_jax.py        # JAX GPU simulator
│   └── replay_db.py            # Raw replay transition table building
│
├── evaluation/
│   ├── __init__.py
│   ├── backtest.py             # Unified leave-one-round-out framework
│   └── compare.py              # Head-to-head strategy comparison
│
├── data/
│   ├── replays/                # Raw replay JSON per round/seed
│   ├── ground_truth/           # ground_truth_cache.json (moved here)
│   │   └── cache.json
│   └── results/                # NEW: tracked results
│       ├── backtest/           # Per-strategy backtest scores
│       └── rounds/             # Per-round submission logs
│
└── [old root files unchanged]
```

### Core Package

#### `core/types.py`

Consolidates constants duplicated across 4+ files. Single source of truth.

```python
import numpy as np
from dataclasses import dataclass, field

# Grid constants
NUM_CLASSES = 6
W, H = 40, 40
VP_SIZE = 15

# Terrain codes
OCEAN, PLAINS, EMPTY = 10, 11, 0
SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN = 1, 2, 3, 4, 5
TERRAIN_TO_CLASS = {0: 0, 10: 0, 11: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}
DIRS8 = [(-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1)]

@dataclass
class MapAnalysis:
    n_settlements: int
    n_ports: int
    n_forests: int
    settlement_clusters: list           # list of cluster sizes
    all_isolated: bool
    coastal_settlements: int
    terrain_distribution: dict          # class -> fraction
    quadrant_balance: np.ndarray        # (4,) settlement counts per quadrant

@dataclass
class Observation:
    vx: int
    vy: int
    vw: int
    vh: int
    grid: list                          # raw terrain codes [vh][vw]
    seed_index: int = 0

@dataclass
class PredictionResult:
    predictions: list                   # list of (40,40,6) arrays, one per seed
    regime_detected: str | None = None
    survival_rate_observed: float | None = None
    queries_used: int = 0
    metadata: dict = field(default_factory=dict)
```

#### `core/api.py`

Single API client replacing 3 duplicate implementations. Handles retries, rate limiting, session management.

```python
class AstarAPI:
    def __init__(self, token: str | None = None):
        """Initialize with token from env or parameter."""

    def get_active_round(self) -> dict: ...
    def get_round_detail(self, round_id: str) -> dict: ...
    def get_budget(self) -> dict: ...
    def simulate(self, round_id, seed_index, vx, vy, vw=15, vh=15) -> dict: ...
    def submit(self, round_id, seed_index, prediction: np.ndarray) -> dict: ...
    def save_and_submit(self, round_id, seed_index, prediction: np.ndarray,
                        save_dir: str = "predictions") -> dict: ...
```

#### `core/grid.py`

Shared map analysis. Called once per round by the coordination layer.

```python
def analyze_map(grid: np.ndarray) -> MapAnalysis:
    """Full map analysis: settlement patterns, terrain distribution, clustering."""

def extract_context(initial_grid: np.ndarray, x: int, y: int) -> tuple:
    """Cell context tuple for transition table lookup.
    Returns: (terrain_class, n_settlement_neighbors, n_forest_neighbors, is_coastal)"""

def compute_cell_context(grid: np.ndarray, x: int, y: int) -> dict:
    """Rich cell context dict for Bayesian predictor and viewport planning.
    Returns dict with terrain_class, n_settlement, n_forest, is_coastal, etc.
    Extracted from bayesian_predictor.py — lives here so components/viewport_planning.py
    and components/bayesian_predictor.py can both import from core without cross-importing."""

def is_dynamic(terrain_code: int) -> bool:
    """True if this terrain code can change (not ocean or mountain)."""
```

#### `core/scoring.py`

Competition metric. Currently scattered across feature_predictor.py and backtest files.

```python
def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """KL(p || q) with epsilon floor."""

def entropy(p: np.ndarray) -> float:
    """Shannon entropy."""

def weighted_kl_score(prediction: np.ndarray, ground_truth: np.ndarray) -> float:
    """Competition metric: 100 * exp(-3 * weighted_KL).
    Entropy-weighted so high-entropy cells dominate scoring."""
```

### Components Package

Each component is self-contained. No component imports another component. All import only from `core/`.

#### `components/feature_lookup.py`

Extracted from `feature_predictor.py` and `feature_predictor_v2.py`. The context-based transition table system. Includes both the original v1 functions and the v2 variants (used by v5 in `build_endpoint_prior`).

```python
# v1 functions (from feature_predictor.py) — used by v3, v7
def build_feature_lookup(seeds: list) -> dict:
    """Build context -> distribution lookup from training seeds."""

def build_terrain_baseline(seeds: list) -> dict:
    """Build terrain-type baseline (mean GT per terrain type)."""

def predict_feature_lookup(grid, lookup: dict, baseline: dict) -> np.ndarray:
    """Apply feature lookup to produce (H, W, NUM_CLASSES) predictions."""

# v2 functions (from feature_predictor_v2.py) — used by v5
# NOTE: predict_feature_lookup_v2 internally calls extract_cell_features (a v1 helper).
# In the source, this is imported from feature_predictor.py. After the restructure,
# it must call the v1 function already present in this same file — no external import.
def build_feature_lookup_v2(seeds: list) -> dict:
    """Build v2 context -> distribution lookup with extended features."""

def predict_feature_lookup_v2(grid, lookup: dict, baseline: dict) -> np.ndarray:
    """Apply v2 feature lookup with extended context."""

# Shared helpers
def load_cache(path: str = "data/ground_truth/cache.json") -> dict:
    """Load ground truth cache."""

def extract_seeds(cache: dict) -> list:
    """Flatten cache into list of seed dicts with initial_grid, ground_truth, round_id."""

def normalize_pred(pred: np.ndarray) -> np.ndarray:
    """Floor + renormalize prediction array."""
```

#### `components/bayesian_predictor.py`

Existing `bayesian_predictor.py` cleaned up. `DirichletCell` and `BayesianGridPredictor`. Removes duplicated constants, imports from `core.types`.

#### `components/markov_predictor.py`

Existing `markov_predictor.py` cleaned up. `MarkovPredictor` with `fit()` and `predict()`.

#### `components/regime_detection.py`

Merges `regime_predictor.py` and `beta_regime.py`:

```python
def classify_round_regime(seeds: list) -> tuple[str, float]:
    """Classify regime from ground truth data. Returns (label, avg_survival)."""

def detect_regime_from_observations(obs: list, grid) -> tuple[str, float, dict]:
    """Detect regime from API viewport observations."""

def select_regime_detection_viewports(grid, n_viewports: int) -> list[tuple[int, int, int, int]]:
    """Choose viewports that maximize regime detection signal.
    Returns list of (vx, vy, vw, vh) tuples."""

class BetaRegimeEstimator:
    """Continuous Beta-Binomial regime estimation."""
```

#### `components/viewport_planning.py`

Extracted from `viewport_planner.py`. Pure functions for viewport placement.

```python
def compute_importance_map(grid, predictions=None) -> np.ndarray: ...
def greedy_viewport_placement(importance, vp_size, n_viewports) -> list: ...
def adaptive_viewport_placement(importance, observed_mask, vp_size) -> tuple: ...
def allocate_budget(n_seeds, total_budget, coverage_fraction) -> dict: ...
```

#### `components/post_processing.py`

Shared post-processing functions used across strategies. Extracted from:
- `enforce_floor()`: from `ensemble_blender.py` `_enforce_floor()` — used by v7, also useful for v3/v5
- `spatial_smooth()`: from `pipeline.py` Gaussian smoothing — used by v5
- `normalize()`: floor + renormalize, used everywhere

Note: `strategies/v7/ensemble_blender.py` retains v7-specific logic: `blend_scenarios()`, `apply_observations()`, `compute_observed_regime_stats()`, `blend_and_finalize()`. Only the generic `_enforce_floor()` function moves to `components/post_processing.py`. The v7 blender imports from `components.post_processing` for floor enforcement.

```python
def enforce_floor(pred: np.ndarray, min_floor=0.005, max_floor=0.01) -> np.ndarray: ...
def spatial_smooth(pred: np.ndarray, sigma=0.3) -> np.ndarray: ...
def normalize(pred: np.ndarray) -> np.ndarray: ...
```

### Strategy Interface

#### `strategies/base.py`

```python
from abc import ABC, abstractmethod
from typing import Callable
from core.types import MapAnalysis, PredictionResult

class Strategy(ABC):
    name: str
    description: str

    def __init__(self, cache_path: str = "data/ground_truth/cache.json",
                 replay_dir: str = "data/replays",
                 train_round_ids: list[str] | None = None):
        """Initialize strategy with data paths.

        Args:
            cache_path: Path to ground truth cache JSON.
            replay_dir: Path to replay data directory.
            train_round_ids: If provided, restrict training to these rounds only.
                             Used by backtest to exclude the held-out round.
                             If None, use all available data.
        """
        self.cache_path = cache_path
        self.replay_dir = replay_dir
        self.train_round_ids = train_round_ids

    @abstractmethod
    def recommended_for(self, map_analysis: MapAnalysis) -> float:
        """Confidence 0-1 that this strategy is best for this map.
        Based on map characteristics and known backtest performance."""

    @abstractmethod
    def query_budget(self) -> tuple[int, int]:
        """(min_queries, max_queries) needed across all seeds."""

    @abstractmethod
    def predict(self, round_id: str, initial_states: list,
                query_fn: Callable, budget: int) -> PredictionResult:
        """Run full prediction pipeline.

        Args:
            round_id: Competition round ID
            initial_states: List of seed dicts with 'grid' key
            query_fn: Callable(round_id, seed_index, vx, vy, vw, vh) -> dict
                      Returns {'grid': [[int]]} viewport observation
            budget: Total query budget available

        Returns:
            PredictionResult with predictions and metadata
        """
```

**Training data protocol:** Strategies load training data internally using `self.cache_path` and `self.replay_dir`. When `self.train_round_ids` is set (by the backtest framework), strategies filter to only those rounds. This avoids data leakage in leave-one-out evaluation. In live competition, `train_round_ids` is `None` and all data is used.

#### `strategies/registry.py`

```python
def list_strategies() -> list[Strategy]:
    """Return all registered strategies."""

def get_strategy(name: str) -> Strategy:
    """Get strategy by name."""

def rank_strategies(map_analysis: MapAnalysis) -> list[tuple[Strategy, float]]:
    """Rank strategies by recommended_for() score. Returns [(strategy, confidence)]."""
```

### Strategies

#### `strategies/v3_regime.py` — V3Strategy

Wraps `solve_v2_r13.py` logic. Internally uses `components.feature_lookup` + `components.regime_detection`.

- `recommended_for()`: High confidence (0.8+) for isolated settlements, no-port maps. Lower (0.5) otherwise.
- `query_budget()`: `(5, 10)` — regime detection only.
- `predict()`: Detect regime → select regime-specific lookup → adjust → return.

#### `strategies/v5_bayesian.py` — V5Strategy

Wraps `pipeline.py` logic. Uses `components.bayesian_predictor` + `components.markov_predictor` + `components.regime_detection` + `components.viewport_planning` + `components.post_processing`.

- `recommended_for()`: Moderate confidence (0.6) broadly. Higher (0.7) when query budget is large.
- `query_budget()`: `(30, 50)` — needs many queries for Bayesian updates.
- `predict()`: Build prior → Beta regime → viewport plan → observe → update → smooth → return.

#### `strategies/v7/` — V7Strategy

Sub-package with 5 modules. `strategy.py` implements the interface, delegates to `scenario_scorer.py`, `ensemble_blender.py`, `replay_scenarios.py`, `adaptive_planner.py`.

- `recommended_for()`: Higher confidence (0.7+) when replay data available for similar maps.
- `query_budget()`: `(10, 50)` — adaptive via decision gate.
- `predict()`: Build scenarios → calibration queries → decision gate → correction queries → blend → return.

### Simulation Package

- `simulation/local_sim.py` — Existing CPU simulator, cleaned imports.
- `simulation/local_sim_jax.py` — Existing JAX GPU simulator (49K lines, minimal changes).
- `simulation/replay_db.py` — Raw replay data layer. Reads JSON from `data/replays/`, builds context→distribution transition tables. Extracted from `replay_scenarios.py`'s `build_replay_transition_table()`. This is pure data access — distinct from v7's scenario generation which uses these tables to build `Scenario` objects.

### Evaluation Package

#### `evaluation/backtest.py`

```python
@dataclass
class BacktestResult:
    strategy_name: str
    per_round: dict                 # round_id -> score
    per_regime: dict                # regime -> mean score
    overall_mean: float
    worst_fold: float

def backtest_strategy(strategy_cls: type[Strategy],
                      cache_path: str = "data/ground_truth/cache.json",
                      replay_dir: str = "data/replays",
                      n_folds: int | None = None,
                      **strategy_kwargs) -> BacktestResult:
    """Leave-one-round-out backtest through the Strategy interface.

    Accepts a strategy CLASS, not an instance. For each held-out round:
    1. Construct strategy with train_round_ids excluding the held-out round:
       strategy = strategy_cls(cache_path, replay_dir, train_round_ids, **strategy_kwargs)
    2. Build mock query_fn that returns viewport slices from ground truth
    3. Call strategy.predict() with mock query_fn
    4. Score predictions against ground truth using competition metric
    """
```

The mock `query_fn` is key — it simulates API queries by slicing ground truth data, so strategies run identically in backtest and live competition. Each call to the mock returns a viewport slice as if the API responded, including stochastic variation from ground truth distributions.

#### `evaluation/compare.py`

```python
def compare_strategies(results: list[BacktestResult]) -> str:
    """Head-to-head comparison table. Per-round, per-regime, overall."""
```

### Data Directory

```
data/
├── replays/                # Existing (8 rounds, ~3.6GB in GCS)
├── ground_truth/
│   └── cache.json          # Moved from data/ground_truth_cache.json
└── results/                # NEW
    ├── backtest/           # {strategy_name}.json with BacktestResult
    └── rounds/             # {round_id}.json with submission log
```

Round submission log format:
```json
{
  "round_id": "7b4bda99",
  "strategy": "v3_regime",
  "parameters": {},
  "map_analysis": {"n_settlements": 43, "n_ports": 0, "all_isolated": true},
  "regime_detected": "survival",
  "survival_rate_observed": 0.233,
  "queries_used": 10,
  "score": null,
  "submitted_at": "2026-03-21T08:45:00Z"
}
```

## Source Mapping

Where each new file's code comes from:

| New file | Primary source(s) |
|---|---|
| `core/types.py` | `shared_types.py` + constants from `feature_predictor.py`, `bayesian_predictor.py`, `regime_predictor.py` |
| `core/api.py` | API helpers from `solve_v2_r13.py`, `pipeline.py`, `pipeline_v7.py` |
| `core/grid.py` | `shared_types.py` (`extract_context`, `is_dynamic`) + `bayesian_predictor.py` (`compute_cell_context`) + new `analyze_map()` |
| `core/scoring.py` | `feature_predictor.py` (`weighted_kl_score`, `kl_divergence`, `entropy`) |
| `components/feature_lookup.py` | `feature_predictor.py` + `feature_predictor_v2.py` (lookup functions, cache loading, seed extraction) |
| `components/bayesian_predictor.py` | `bayesian_predictor.py` (cleaned imports) |
| `components/markov_predictor.py` | `markov_predictor.py` (cleaned imports) |
| `components/regime_detection.py` | `regime_predictor.py` + `beta_regime.py` |
| `components/viewport_planning.py` | `viewport_planner.py` |
| `components/post_processing.py` | `ensemble_blender.py` (floor) + `pipeline.py` (smoothing) |
| `strategies/v3_regime.py` | `solve_v2_r13.py` (logic only, no API code) |
| `strategies/v5_bayesian.py` | `pipeline.py` (logic only, no API code) |
| `strategies/v7/strategy.py` | `pipeline_v7.py` (logic only, no API code) |
| `strategies/v7/scenario_scorer.py` | `scenario_scorer.py` |
| `strategies/v7/ensemble_blender.py` | `ensemble_blender.py` |
| `strategies/v7/replay_scenarios.py` | `replay_scenarios.py` (scenario generation, not raw DB) |
| `strategies/v7/adaptive_planner.py` | `adaptive_planner.py` |
| `simulation/local_sim.py` | `local_sim.py` |
| `simulation/local_sim_jax.py` | `local_sim_jax.py` |
| `simulation/replay_db.py` | `replay_scenarios.py` (`build_replay_transition_table`) |
| `evaluation/backtest.py` | New, replaces `backtest.py`, `backtest_v5.py`, etc. |
| `evaluation/compare.py` | New |

## Verification Plan

### Success Criteria

1. **v3 backtest score matches**: `backtest_strategy(V3Strategy)` produces 79.5 mean (+-0.5)
2. **v7 backtest score matches**: Same for V7Strategy, ~79.5 mean
3. **v5 backtest score matches**: Same for V5Strategy
4. **Strategy discovery works**: `registry.list_strategies()` returns all three, `rank_strategies(map_analysis)` returns ordered recommendations
5. **No import cycles**: `core` imports nothing internal. `components` imports only `core`. `strategies` imports `core` + `components`. `evaluation` imports `core` + `strategies`.
6. **Old root files unbroken**: `python solve_v2_r13.py` still works from root

### Out of Scope

- Part 2: Claude Code skills (separate spec after restructure lands)
- Moving or deleting old root scripts
- GCP deployment changes
- New strategy development
- Performance optimization

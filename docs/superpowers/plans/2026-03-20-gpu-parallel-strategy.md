# GPU Parallel Strategy & Anti-Overfitting Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enable massively parallel simulation on GPU (JAX) and CPU, with competition-realistic evaluation and overfitting prevention, to discover optimal strategies for the Astar Island competition.

**Architecture:** Two parallel workstreams — Stream A (CPU, immediate) builds anti-overfitting infrastructure and runs calibration on existing code; Stream B (GPU) rewrites the simulator in JAX for 10,000x parallelism and sets up an autoresearch experiment loop. Both streams share the anti-overfitting evaluation harness.

**Tech Stack:** JAX (GPU sim), NumPy (CPU sim), LightGBM (models), GCP Compute Engine (VMs), Python multiprocessing (CPU parallelism)

**Spec:** `docs/superpowers/specs/2026-03-20-gpu-parallel-strategy-design.md`

---

## File Structure

```
astar-island/
├── augment.py                    # NEW: D4 grid symmetry augmentation
├── viewport_masked_eval.py       # NEW: Competition-realistic evaluation harness
├── anti_overfit.py               # NEW: Leave-one-round-out CV, worst-fold, ensembling
├── local_sim_jax.py              # NEW: JAX port of local_sim.py for GPU parallelism
├── autoresearch/
│   ├── program.md                # NEW: Instructions for experiment agents
│   ├── experiment.py             # NEW: Single experiment runner (modify config → eval → score)
│   └── coordinator.py            # NEW: Orchestrate parallel experiment agents
├── gcp/
│   ├── setup_cpu_vm.sh           # NEW: Provision c3-highcpu-176 VM
│   ├── setup_gpu_vm.sh           # NEW: Provision g2-standard-16 + L4 GPU VM
│   ├── run_calibration.sh        # NEW: Launch parallel calibration on CPU VM
│   └── run_autoresearch.sh       # NEW: Launch autoresearch loop on GPU VM
├── tests/
│   ├── test_augment.py           # NEW: Tests for D4 augmentation
│   ├── test_viewport_masked.py   # NEW: Tests for viewport-masked evaluation
│   ├── test_anti_overfit.py      # NEW: Tests for CV and ensembling
│   └── test_local_sim_jax.py     # NEW: Tests validating JAX sim matches Python sim
├── local_sim.py                  # EXISTING: CPU simulator (reference)
├── calibrate_from_replays.py     # MODIFY: Add viewport-masked scoring option
├── train_model.py                # MODIFY: Add anti-overfit options
└── pipeline.py                   # EXISTING: Competition orchestrator (modify later)
```

---

## Stream A: CPU Infrastructure (Start Immediately)

### Task 1: D4 Grid Augmentation

**Files:**
- Create: `augment.py`
- Create: `tests/test_augment.py`

The 40x40 grid has D4 symmetry (4 rotations × 2 reflections = 8 transforms). This multiplies our 5 grids into 40 effective training examples.

- [ ] **Step 1: Write failing tests for augmentation**

```python
# tests/test_augment.py
import numpy as np
from augment import augment_grid, augment_distribution, ALL_TRANSFORMS

def test_identity_in_transforms():
    """Identity should be one of the 8 transforms."""
    grid = np.arange(16).reshape(4, 4)
    results = [t(grid) for t in ALL_TRANSFORMS]
    assert any(np.array_equal(grid, r) for r in results)

def test_eight_unique_transforms():
    """Asymmetric grid should produce 8 unique results."""
    grid = np.array([[1, 2], [3, 4]])
    results = [t(grid).tobytes() for t in ALL_TRANSFORMS]
    assert len(set(results)) == 8

def test_distribution_augment_consistency():
    """Augmented distribution should match augmented grid sampling."""
    grid = np.random.randint(0, 6, (40, 40))
    dist = np.zeros((40, 40, 6))
    for y in range(40):
        for x in range(40):
            dist[y, x, grid[y, x]] = 1.0
    for t_grid, t_dist in zip(
        [t(grid) for t in ALL_TRANSFORMS],
        [augment_distribution(dist, i) for i in range(8)]
    ):
        for y in range(40):
            for x in range(40):
                assert t_dist[y, x, t_grid[y, x]] == 1.0

def test_roundtrip():
    """Applying transform then its inverse should recover original."""
    grid = np.random.randint(0, 6, (40, 40))
    for t, t_inv in zip(ALL_TRANSFORMS, INVERSE_TRANSFORMS):
        assert np.array_equal(t_inv(t(grid)), grid)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/torbjornbeining/Alias_NM/challenges/astar-island && python -m pytest tests/test_augment.py -v`
Expected: ImportError — `augment` module not found

- [ ] **Step 3: Implement augmentation**

```python
# augment.py
"""D4 symmetry group augmentation for 40x40 grids and distributions."""
import numpy as np

def _rot0(g): return g
def _rot90(g): return np.rot90(g, 1)
def _rot180(g): return np.rot90(g, 2)
def _rot270(g): return np.rot90(g, 3)
def _flip_h(g): return np.fliplr(g)
def _flip_v(g): return np.flipud(g)
def _flip_d1(g): return np.rot90(np.fliplr(g), 1)  # transpose
def _flip_d2(g): return np.rot90(np.flipud(g), 1)

ALL_TRANSFORMS = [_rot0, _rot90, _rot180, _rot270, _flip_h, _flip_v, _flip_d1, _flip_d2]
INVERSE_TRANSFORMS = [_rot0, _rot270, _rot180, _rot90, _flip_h, _flip_v, _flip_d1, _flip_d2]

def augment_grid(grid, transform_idx):
    """Apply D4 transform to a 2D grid. Returns new array."""
    return ALL_TRANSFORMS[transform_idx](np.asarray(grid))

def augment_distribution(dist, transform_idx):
    """Apply D4 transform to a (H, W, C) distribution tensor.
    Spatial dims get transformed, class dim stays."""
    d = np.asarray(dist)
    t = ALL_TRANSFORMS[transform_idx]
    # Apply spatial transform to each class channel
    return np.stack([t(d[:, :, c]) for c in range(d.shape[2])], axis=2)

def augment_pair(grid, dist):
    """Yield all 8 (augmented_grid, augmented_dist) pairs."""
    for i in range(8):
        yield augment_grid(grid, i), augment_distribution(dist, i)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /Users/torbjornbeining/Alias_NM/challenges/astar-island && python -m pytest tests/test_augment.py -v`
Expected: All 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add augment.py tests/test_augment.py
git commit -m "feat: add D4 grid augmentation for 8x data multiplication"
```

---

### Task 2: Viewport-Masked Evaluation Harness

**Files:**
- Create: `viewport_masked_eval.py`
- Create: `tests/test_viewport_masked.py`
- Reference: `replay_harness.py:34-60` (existing viewport simulation logic)
- Reference: `viewport_planner.py` (existing viewport placement)
- Reference: `pipeline.py:51-62` (competition config constants)

This is the most critical piece — it ensures we never evaluate under conditions more favorable than competition.

- [ ] **Step 1: Write failing tests**

```python
# tests/test_viewport_masked.py
import numpy as np
from viewport_masked_eval import (
    simulate_competition,
    ViewportMaskedEvaluator,
)

def _make_simple_grid():
    """40x40 grid: ocean border, plains interior, one settlement cluster."""
    grid = [[10] * 40 for _ in range(40)]  # ocean
    for y in range(2, 38):
        for x in range(2, 38):
            grid[y][x] = 11  # plains
    grid[10][10] = 1  # settlement
    grid[12][12] = 1  # settlement
    grid[11][11] = 4  # forest
    return grid

def _make_uniform_gt():
    """Ground truth: uniform distribution everywhere."""
    gt = np.ones((40, 40, 6)) / 6.0
    return gt

def test_query_budget_respected():
    """Should use exactly n_queries viewport observations."""
    grid = _make_simple_grid()
    gt = _make_uniform_gt()
    result = simulate_competition(grid, gt, n_queries=50, viewport_size=15)
    assert result["queries_used"] == 50

def test_viewport_size_constraint():
    """Each observation should be at most 15x15."""
    grid = _make_simple_grid()
    gt = _make_uniform_gt()
    result = simulate_competition(grid, gt, n_queries=50, viewport_size=15)
    for obs in result["observations"]:
        assert obs["w"] <= 15 and obs["h"] <= 15

def test_prediction_shape():
    """Output prediction should be (40, 40, 6) probability distribution."""
    grid = _make_simple_grid()
    gt = _make_uniform_gt()
    result = simulate_competition(grid, gt, n_queries=50, viewport_size=15)
    pred = result["prediction"]
    assert pred.shape == (40, 40, 6)
    assert np.allclose(pred.sum(axis=-1), 1.0, atol=1e-6)

def test_score_deterministic_with_seed():
    """Same rng seed should produce same score."""
    grid = _make_simple_grid()
    gt = _make_uniform_gt()
    r1 = simulate_competition(grid, gt, n_queries=50, rng_seed=42)
    r2 = simulate_competition(grid, gt, n_queries=50, rng_seed=42)
    assert r1["score"] == r2["score"]

def test_evaluator_leave_one_out():
    """Leave-one-round-out should produce n_rounds folds."""
    evaluator = ViewportMaskedEvaluator(n_queries=50, viewport_size=15)
    # Mock seeds with round_ids
    seeds = [
        {"initial_grid": _make_simple_grid(), "ground_truth": _make_uniform_gt(),
         "round_id": f"round_{i}"} for i in range(5)
    ]
    results = evaluator.leave_one_round_out(seeds)
    assert len(results) == 5
    assert "worst_fold" in results[0] or "mean_score" in results
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/torbjornbeining/Alias_NM/challenges/astar-island && python -m pytest tests/test_viewport_masked.py -v`
Expected: ImportError

- [ ] **Step 3: Implement viewport-masked evaluator**

```python
# viewport_masked_eval.py
"""Competition-realistic evaluation: predict 40x40x6 from limited 15x15 viewports."""
import numpy as np
from collections import defaultdict

from feature_predictor import (
    normalize_pred, weighted_kl_score, entropy, kl_divergence,
    NUM_CLASSES, W, H, OCEAN, MOUNTAIN,
)
from viewport_planner import (
    compute_importance_map, greedy_viewport_placement,
)
from bayesian_predictor import BayesianGridPredictor, TERRAIN_TO_CLASS


def sample_viewport_observation(gt, initial_grid, vx, vy, vw, vh, rng):
    """Sample one stochastic realization from ground truth within a viewport.

    Mimics what the competition API returns: one terrain outcome per cell,
    drawn from the true distribution.
    """
    class_to_terrain = {0: 11, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}
    observed = []
    for dy in range(vh):
        row = []
        y = vy + dy
        for dx in range(vw):
            x = vx + dx
            if y >= H or x >= W:
                row.append(0)
                continue
            init = initial_grid[y][x]
            if init == OCEAN:
                row.append(OCEAN)
            elif init == MOUNTAIN:
                row.append(MOUNTAIN)
            else:
                probs = gt[y, x]
                cls = rng.choice(NUM_CLASSES, p=probs)
                row.append(class_to_terrain[cls])
        observed.append(row)
    return observed


def simulate_competition(initial_grid, ground_truth, n_queries=50,
                         viewport_size=15, rng_seed=None,
                         prior_func=None, prior_strength=30.0,
                         pool_weight=0.3):
    """Simulate a full competition round under realistic constraints.

    Args:
        initial_grid: 40x40 list-of-lists (terrain codes)
        ground_truth: (40, 40, 6) numpy array of true distributions
        n_queries: total query budget (default 50)
        viewport_size: max viewport dimension (default 15)
        rng_seed: for reproducibility
        prior_func: callable(grid) -> (40, 40, 6) prior prediction
        prior_strength: Dirichlet prior weight
        pool_weight: cross-seed pooling weight (0 = no pooling)

    Returns dict with: prediction, score, queries_used, observations
    """
    rng = np.random.default_rng(rng_seed)
    grid_arr = np.array(initial_grid)

    # Initialize predictor with prior
    predictor = BayesianGridPredictor(
        initial_grid=initial_grid,
        prior_strength=prior_strength,
    )
    if prior_func is not None:
        prior = prior_func(initial_grid)
        predictor.set_prior(prior)

    # Plan viewports using importance map from current prediction
    observations = []
    for q in range(n_queries):
        pred_so_far = predictor.predict()
        importance = compute_importance_map(pred_so_far, grid_arr)
        viewports = greedy_viewport_placement(
            importance, n=1, vw=viewport_size, vh=viewport_size,
        )
        if not viewports:
            break
        vx, vy, vw, vh = viewports[0]

        # Sample observation
        obs_grid = sample_viewport_observation(
            ground_truth, initial_grid, vx, vy, vw, vh, rng,
        )
        observations.append({"vx": vx, "vy": vy, "w": vw, "h": vh, "grid": obs_grid})

        # Update predictor
        predictor.update_from_viewport(vx, vy, obs_grid)

    prediction = predictor.predict()
    prediction = normalize_pred(prediction)
    score = weighted_kl_score(ground_truth, prediction)

    return {
        "prediction": prediction,
        "score": score,
        "queries_used": len(observations),
        "observations": observations,
    }


class ViewportMaskedEvaluator:
    """Evaluator with leave-one-round-out CV and worst-fold reporting."""

    def __init__(self, n_queries=50, viewport_size=15,
                 prior_strength=30.0, pool_weight=0.3, n_stochastic=5):
        self.n_queries = n_queries
        self.viewport_size = viewport_size
        self.prior_strength = prior_strength
        self.pool_weight = pool_weight
        self.n_stochastic = n_stochastic  # average over N random observation draws

    def evaluate_seed(self, seed, prior_func=None, rng_seed=0):
        """Evaluate one seed under competition constraints, averaged over stochastic draws."""
        scores = []
        for i in range(self.n_stochastic):
            result = simulate_competition(
                seed["initial_grid"], seed["ground_truth"],
                n_queries=self.n_queries,
                viewport_size=self.viewport_size,
                rng_seed=rng_seed + i,
                prior_func=prior_func,
                prior_strength=self.prior_strength,
                pool_weight=self.pool_weight,
            )
            scores.append(result["score"])
        return float(np.mean(scores))

    def leave_one_round_out(self, seeds, prior_builder=None):
        """Leave-one-round-out cross-validation.

        Args:
            seeds: list of dicts with initial_grid, ground_truth, round_id
            prior_builder: callable(train_seeds) -> prior_func
                          Builds a prior from training seeds only.

        Returns dict with per-fold scores, mean, worst-fold, std.
        """
        round_ids = sorted(set(s["round_id"] for s in seeds))
        fold_scores = {}

        for held_out in round_ids:
            train_seeds = [s for s in seeds if s["round_id"] != held_out]
            test_seeds = [s for s in seeds if s["round_id"] == held_out]

            prior_func = None
            if prior_builder is not None:
                prior_func = prior_builder(train_seeds)

            fold_score = np.mean([
                self.evaluate_seed(s, prior_func=prior_func)
                for s in test_seeds
            ])
            fold_scores[held_out] = float(fold_score)

        scores = list(fold_scores.values())
        return {
            "per_fold": fold_scores,
            "mean_score": float(np.mean(scores)),
            "worst_fold": float(np.min(scores)),
            "best_fold": float(np.max(scores)),
            "std": float(np.std(scores)),
        }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /Users/torbjornbeining/Alias_NM/challenges/astar-island && python -m pytest tests/test_viewport_masked.py -v`
Expected: All 5 tests PASS

- [ ] **Step 5: Commit**

```bash
git add viewport_masked_eval.py tests/test_viewport_masked.py
git commit -m "feat: add viewport-masked evaluation harness for competition-realistic scoring"
```

---

### Task 3: Anti-Overfitting Utilities

**Files:**
- Create: `anti_overfit.py`
- Create: `tests/test_anti_overfit.py`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_anti_overfit.py
import numpy as np
from anti_overfit import (
    ensemble_predictions,
    apply_label_smoothing,
    cap_model_complexity,
    regime_stratified_report,
)

def test_ensemble_averages():
    """Ensemble of identical predictions should return same prediction."""
    pred = np.random.dirichlet([1]*6, size=(40, 40))
    preds = [pred, pred, pred]
    result = ensemble_predictions(preds)
    assert np.allclose(result, pred, atol=1e-10)

def test_ensemble_normalizes():
    """Ensemble output should sum to 1 along class axis."""
    preds = [np.random.dirichlet([1]*6, size=(40, 40)) for _ in range(3)]
    result = ensemble_predictions(preds)
    assert np.allclose(result.sum(axis=-1), 1.0, atol=1e-6)

def test_label_smoothing():
    """Label smoothing should push one-hot toward uniform."""
    one_hot = np.zeros((2, 2, 6))
    one_hot[:, :, 0] = 1.0
    smoothed = apply_label_smoothing(one_hot, epsilon=0.1)
    assert smoothed[0, 0, 0] < 1.0
    assert smoothed[0, 0, 1] > 0.0
    assert np.allclose(smoothed.sum(axis=-1), 1.0, atol=1e-6)

def test_regime_stratified_report():
    """Should separate collapse and survival rounds in report."""
    fold_scores = {
        "round_a": 80.0,
        "round_b": 7.4,
        "round_c": 55.0,
    }
    regime_map = {
        "round_a": "survival",
        "round_b": "collapse",
        "round_c": "survival",
    }
    report = regime_stratified_report(fold_scores, regime_map)
    assert report["survival_mean"] == (80.0 + 55.0) / 2
    assert report["collapse_mean"] == 7.4
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/torbjornbeining/Alias_NM/challenges/astar-island && python -m pytest tests/test_anti_overfit.py -v`
Expected: ImportError

- [ ] **Step 3: Implement anti-overfitting utilities**

```python
# anti_overfit.py
"""Anti-overfitting utilities: ensembling, smoothing, complexity caps, stratified reporting."""
import numpy as np


def ensemble_predictions(predictions, weights=None):
    """Weighted average of multiple (H, W, C) prediction arrays.

    Args:
        predictions: list of (H, W, C) arrays
        weights: optional list of floats (default: uniform)

    Returns: (H, W, C) averaged and normalized prediction
    """
    if weights is None:
        weights = [1.0 / len(predictions)] * len(predictions)
    else:
        total = sum(weights)
        weights = [w / total for w in weights]

    result = sum(w * p for w, p in zip(weights, predictions))
    result = np.maximum(result, 1e-8)
    result /= result.sum(axis=-1, keepdims=True)
    return result


def apply_label_smoothing(dist, epsilon=0.05):
    """Smooth a distribution toward uniform. Prevents overconfident predictions.

    new_dist = (1 - epsilon) * dist + epsilon * uniform
    """
    n_classes = dist.shape[-1]
    uniform = np.ones_like(dist) / n_classes
    smoothed = (1 - epsilon) * dist + epsilon * uniform
    smoothed /= smoothed.sum(axis=-1, keepdims=True)
    return smoothed


def cap_model_complexity(n_training_cells, max_params_ratio=0.1):
    """Suggest maximum model parameters given training data size.

    Rule of thumb: effective params should be < 10% of training examples.
    For 5 rounds × 1600 cells = 8000 cells, max ~800 effective params.
    """
    max_params = int(n_training_cells * max_params_ratio)
    return {
        "max_params": max_params,
        "suggested_lgb_leaves": min(63, max(7, max_params // 6)),
        "suggested_lgb_rounds": min(300, max(50, max_params // 2)),
        "n_training_cells": n_training_cells,
    }


def regime_stratified_report(fold_scores, regime_map):
    """Stratify leave-one-out scores by regime (survival vs collapse).

    Args:
        fold_scores: dict {round_id: score}
        regime_map: dict {round_id: "survival" | "collapse"}

    Returns: dict with per-regime means and overall stats
    """
    by_regime = {}
    for round_id, score in fold_scores.items():
        regime = regime_map.get(round_id, "unknown")
        by_regime.setdefault(regime, []).append(score)

    report = {}
    for regime, scores in by_regime.items():
        report[f"{regime}_mean"] = float(np.mean(scores))
        report[f"{regime}_scores"] = scores

    all_scores = list(fold_scores.values())
    report["overall_mean"] = float(np.mean(all_scores))
    report["overall_worst"] = float(np.min(all_scores))
    report["overall_std"] = float(np.std(all_scores))
    return report
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /Users/torbjornbeining/Alias_NM/challenges/astar-island && python -m pytest tests/test_anti_overfit.py -v`
Expected: All 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add anti_overfit.py tests/test_anti_overfit.py
git commit -m "feat: add anti-overfitting utilities (ensemble, smoothing, complexity caps)"
```

---

### Task 4: GCP CPU VM Setup Scripts

**Files:**
- Create: `gcp/setup_cpu_vm.sh`
- Create: `gcp/run_calibration.sh`

- [ ] **Step 1: Create CPU VM setup script**

```bash
# gcp/setup_cpu_vm.sh
#!/bin/bash
# Provision and configure a high-CPU VM for parallel calibration sweeps.
# Usage: bash gcp/setup_cpu_vm.sh [PROJECT_ID]
set -euo pipefail

PROJECT_ID="${1:?Usage: $0 <project-id>}"
ZONE="europe-north1-b"
VM_NAME="astar-calibration-cpu"
MACHINE_TYPE="c3-highcpu-176"

echo "Creating VM: $VM_NAME ($MACHINE_TYPE) in $ZONE..."
gcloud compute instances create "$VM_NAME" \
    --project="$PROJECT_ID" \
    --zone="$ZONE" \
    --machine-type="$MACHINE_TYPE" \
    --image-family=debian-12 \
    --image-project=debian-cloud \
    --boot-disk-size=100GB \
    --boot-disk-type=pd-ssd \
    --scopes=cloud-platform

echo "Waiting for VM to be ready..."
sleep 30

echo "Installing dependencies..."
gcloud compute ssh "$VM_NAME" --zone="$ZONE" --project="$PROJECT_ID" --command="
    sudo apt-get update -qq
    sudo apt-get install -y -qq python3-pip python3-venv git
    python3 -m venv ~/venv
    source ~/venv/bin/activate
    pip install numpy lightgbm scipy
"

echo "VM ready. To connect:"
echo "  gcloud compute ssh $VM_NAME --zone=$ZONE --project=$PROJECT_ID"
echo ""
echo "To copy code:"
echo "  gcloud compute scp --recurse . $VM_NAME:~/astar-island/ --zone=$ZONE --project=$PROJECT_ID"
echo ""
echo "To delete when done:"
echo "  gcloud compute instances delete $VM_NAME --zone=$ZONE --project=$PROJECT_ID"
```

- [ ] **Step 2: Create calibration runner script**

```bash
# gcp/run_calibration.sh
#!/bin/bash
# Run parallel calibration sweep on CPU VM.
# Usage: ssh into VM, then: bash gcp/run_calibration.sh
set -euo pipefail

cd ~/astar-island
source ~/venv/bin/activate

export AINM_TOKEN="${AINM_TOKEN:?Set AINM_TOKEN first}"

echo "=== Starting calibration sweep ==="
echo "Workers: $(nproc)"
echo "Time: $(date)"

# Run calibration with all available cores
python3 calibrate_from_replays.py \
    --workers "$(nproc)" \
    --candidates 10000 \
    --sim-runs 50 \
    2>&1 | tee calibration_log_$(date +%Y%m%d_%H%M%S).txt

echo "=== Calibration complete ==="
echo "Results saved to data/calibrated_params_replay.json"
```

- [ ] **Step 3: Commit**

```bash
mkdir -p gcp
git add gcp/setup_cpu_vm.sh gcp/run_calibration.sh
git commit -m "feat: add GCP CPU VM setup and calibration runner scripts"
```

---

## Stream B: GPU / JAX (Start in Parallel)

### Task 5: JAX Simulator — Core Data Structures

**Files:**
- Create: `local_sim_jax.py` (first 100 lines — constants, state init)
- Create: `tests/test_local_sim_jax.py`

The JAX sim represents all state as fixed-size arrays (no Python lists/dicts) so `jax.vmap` can batch across 10K+ sims. Key design challenge: settlements are a dynamic list in Python but must be a fixed-size array in JAX.

- [ ] **Step 1: Write failing tests for JAX state initialization**

```python
# tests/test_local_sim_jax.py
import numpy as np

def test_jax_available():
    """JAX should be importable."""
    import jax
    import jax.numpy as jnp
    assert hasattr(jax, 'vmap')

def test_init_state_shape():
    """Initial state should have correct array shapes."""
    from local_sim_jax import init_state, MAX_SETTLEMENTS
    grid = np.zeros((40, 40), dtype=np.int32)
    grid[5, 5] = 1   # settlement
    grid[10, 10] = 2  # port
    state = init_state(grid)
    assert state["grid"].shape == (40, 40)
    assert state["pop"].shape == (MAX_SETTLEMENTS,)
    assert state["food"].shape == (MAX_SETTLEMENTS,)
    assert state["alive"].shape == (MAX_SETTLEMENTS,)
    assert state["n_settlements"] >= 2

def test_init_state_values():
    """Settlements should have correct initial values from grid."""
    from local_sim_jax import init_state, DEFAULT_PARAMS_JAX
    grid = np.zeros((40, 40), dtype=np.int32)
    grid[5, 5] = 1  # settlement
    state = init_state(grid)
    # First settlement should be at (5, 5) with default params
    assert state["alive"][0] == 1
    assert state["pop"][0] == DEFAULT_PARAMS_JAX["initial_population"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/torbjornbeining/Alias_NM/challenges/astar-island && python -m pytest tests/test_local_sim_jax.py -v`
Expected: ImportError

- [ ] **Step 3: Implement JAX state structures**

```python
# local_sim_jax.py (part 1 — data structures and init)
"""
JAX-accelerated Norse civilization simulator for GPU-parallel Monte Carlo.

Mirrors local_sim.py but uses fixed-size JAX arrays for vmap compatibility.
Key difference: settlements stored as fixed-size arrays with alive mask,
not a dynamic Python list.
"""
import jax
import jax.numpy as jnp
import numpy as np
from functools import partial

# Terrain codes (same as local_sim.py)
OCEAN = 10
PLAINS = 11
EMPTY = 0
SETTLEMENT = 1
PORT = 2
RUIN = 3
FOREST = 4
MOUNTAIN = 5

MAX_SETTLEMENTS = 200  # Fixed upper bound for settlement arrays
W, H = 40, 40

DEFAULT_PARAMS_JAX = {
    "food_per_forest": 0.8,
    "food_per_plains": 0.3,
    "initial_food": 4.0,
    "initial_wealth": 2.0,
    "initial_population": 10.0,
    "initial_defense": 1.0,
    "initial_tech": 0.0,
    "population_growth_food_threshold": 3.0,
    "population_growth_rate": 0.05,
    "expansion_food_threshold": 4.0,
    "expansion_prob": 0.10,
    "port_wealth_threshold": 3.0,
    "longship_wealth_threshold": 6.0,
    "longship_range": 4,
    "raid_prob_base": 0.05,
    "raid_food_threshold": 1.5,
    "raid_desperation_bonus": 0.08,
    "raid_loot_fraction": 0.15,
    "collapse_threshold": 0.0,
    "dispersal_fraction": 0.5,
    "trade_range": 8,
    "trade_food_gain": 0.5,
    "trade_wealth_gain": 0.3,
    "tech_diffusion_rate": 0.05,
    "winter_food_loss_base": 0.7,
    "winter_severity_std": 0.2,
    "reclaim_prob": 0.06,
    "rebuild_prob": 0.08,
    "rebuild_food_threshold": 3.0,
    "port_restore_prob": 0.05,
    "ruin_decay_prob": 0.08,
    "collapse_to_plains_prob": 0.30,
    "collapse_to_forest_prob": 0.15,
    "expansion_range": 2,
    "base_population": 10.0,
    "global_stress_prob": 0.0,
    "global_stress_severity": 0.5,
}


def params_to_array(params_dict):
    """Convert params dict to a flat JAX array for vmap compatibility."""
    keys = sorted(DEFAULT_PARAMS_JAX.keys())
    return jnp.array([float(params_dict[k]) for k in keys])


def array_to_params(params_array):
    """Convert flat array back to dict (for debugging)."""
    keys = sorted(DEFAULT_PARAMS_JAX.keys())
    return {k: float(params_array[i]) for i, k in enumerate(keys)}


PARAM_KEYS = sorted(DEFAULT_PARAMS_JAX.keys())
PARAM_IDX = {k: i for i, k in enumerate(PARAM_KEYS)}


def _p(params_arr, name):
    """Get parameter value from flat array."""
    return params_arr[PARAM_IDX[name]]


def init_state(grid_np, params_dict=None):
    """Initialize simulation state from a numpy grid.

    Returns a dict of JAX arrays representing the full state.
    Not JIT-compiled — called once per simulation batch setup.
    """
    if params_dict is None:
        params_dict = DEFAULT_PARAMS_JAX

    grid = np.asarray(grid_np, dtype=np.int32)

    # Find settlements
    sy, sx = np.where((grid == SETTLEMENT) | (grid == PORT))
    n_settl = len(sy)

    # Fixed-size arrays
    pop = np.zeros(MAX_SETTLEMENTS, dtype=np.float32)
    food = np.zeros(MAX_SETTLEMENTS, dtype=np.float32)
    wealth = np.zeros(MAX_SETTLEMENTS, dtype=np.float32)
    defense = np.zeros(MAX_SETTLEMENTS, dtype=np.float32)
    tech = np.zeros(MAX_SETTLEMENTS, dtype=np.float32)
    has_port = np.zeros(MAX_SETTLEMENTS, dtype=np.int32)
    has_longship = np.zeros(MAX_SETTLEMENTS, dtype=np.int32)
    faction = np.zeros(MAX_SETTLEMENTS, dtype=np.int32)
    alive = np.zeros(MAX_SETTLEMENTS, dtype=np.int32)
    settl_x = np.zeros(MAX_SETTLEMENTS, dtype=np.int32)
    settl_y = np.zeros(MAX_SETTLEMENTS, dtype=np.int32)

    for i in range(n_settl):
        pop[i] = params_dict["initial_population"]
        food[i] = params_dict["initial_food"]
        wealth[i] = params_dict["initial_wealth"]
        defense[i] = params_dict["initial_defense"]
        tech[i] = params_dict["initial_tech"]
        has_port[i] = int(grid[sy[i], sx[i]] == PORT)
        faction[i] = i
        alive[i] = 1
        settl_x[i] = sx[i]
        settl_y[i] = sy[i]

    return {
        "grid": jnp.array(grid),
        "pop": jnp.array(pop),
        "food": jnp.array(food),
        "wealth": jnp.array(wealth),
        "defense": jnp.array(defense),
        "tech": jnp.array(tech),
        "has_port": jnp.array(has_port),
        "has_longship": jnp.array(has_longship),
        "faction": jnp.array(faction),
        "alive": jnp.array(alive),
        "settl_x": jnp.array(settl_x),
        "settl_y": jnp.array(settl_y),
        "n_settlements": n_settl,
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /Users/torbjornbeining/Alias_NM/challenges/astar-island && python -m pytest tests/test_local_sim_jax.py -v`
Expected: All 3 tests PASS (requires JAX installed)

- [ ] **Step 5: Commit**

```bash
git add local_sim_jax.py tests/test_local_sim_jax.py
git commit -m "feat: add JAX simulator data structures and state initialization"
```

---

### Task 6: JAX Simulator — Phase Functions

**Files:**
- Modify: `local_sim_jax.py` (add phase functions)
- Modify: `tests/test_local_sim_jax.py` (add phase tests)
- Reference: `local_sim.py:126-393` (Python phase implementations)

The JAX phases must be pure functions (no side effects) that take and return state dicts. The biggest challenges:
- **Expansion** creates new settlements → increment counter in fixed-size array
- **Conflict** has settlement-to-settlement interactions → pairwise distance matrix
- **Environment** iterates all cells → vectorized grid operations

- [ ] **Step 1: Write failing tests for phase functions**

```python
# Add to tests/test_local_sim_jax.py

def test_phase_growth_increases_food():
    """Growth phase should increase food for settlements adjacent to forest."""
    from local_sim_jax import init_state, phase_growth, params_to_array, DEFAULT_PARAMS_JAX
    import jax
    grid = np.zeros((40, 40), dtype=np.int32)
    grid[5, 5] = 1   # settlement
    grid[5, 6] = 4   # forest adjacent
    grid[5, 4] = 4   # forest adjacent
    state = init_state(grid)
    params = params_to_array(DEFAULT_PARAMS_JAX)
    key = jax.random.PRNGKey(42)
    new_state = phase_growth(state, params, key)
    assert float(new_state["food"][0]) > float(state["food"][0])

def test_phase_winter_decreases_food():
    """Winter should decrease food."""
    from local_sim_jax import init_state, phase_winter, params_to_array, DEFAULT_PARAMS_JAX
    import jax
    grid = np.zeros((40, 40), dtype=np.int32)
    grid[5, 5] = 1
    state = init_state(grid)
    params = params_to_array(DEFAULT_PARAMS_JAX)
    key = jax.random.PRNGKey(42)
    new_state = phase_winter(state, params, key)
    assert float(new_state["food"][0]) < float(state["food"][0])

def test_full_sim_produces_valid_grid():
    """Full 50-year sim should produce a grid with valid terrain codes."""
    from local_sim_jax import init_state, run_sim_jax, params_to_array, DEFAULT_PARAMS_JAX
    import jax
    grid = np.zeros((40, 40), dtype=np.int32)
    # Ocean border
    grid[0, :] = 10; grid[-1, :] = 10; grid[:, 0] = 10; grid[:, -1] = 10
    # Plains interior
    grid[1:-1, 1:-1] = 11
    grid[5, 5] = 1; grid[10, 10] = 1; grid[15, 15] = 4
    state = init_state(grid)
    params = params_to_array(DEFAULT_PARAMS_JAX)
    key = jax.random.PRNGKey(42)
    final_grid = run_sim_jax(state, params, key)
    valid_codes = {0, 1, 2, 3, 4, 5, 10, 11}
    unique = set(np.array(final_grid).flatten().tolist())
    assert unique.issubset(valid_codes)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/torbjornbeining/Alias_NM/challenges/astar-island && python -m pytest tests/test_local_sim_jax.py::test_phase_growth_increases_food -v`
Expected: ImportError — `phase_growth` not found

- [ ] **Step 3: Implement JAX phase functions**

This is the largest implementation step. Add to `local_sim_jax.py`:

```python
# Add to local_sim_jax.py after init_state

@jax.jit
def phase_growth(state, params, key):
    """Food production, population growth, port/longship development.

    Note: Expansion (founding new settlements) handled separately
    because it modifies the settlement count.
    """
    grid = state["grid"]
    pop = state["pop"]
    food = state["food"]
    wealth = state["wealth"]
    tech = state["tech"]
    has_port = state["has_port"]
    has_longship = state["has_longship"]
    alive = state["alive"]
    sx = state["settl_x"]
    sy = state["settl_y"]

    # Food from adjacent terrain (8-neighborhood)
    # Build adjacency food map: for each cell, sum food from neighbors
    forest_mask = (grid == FOREST).astype(jnp.float32)
    buildable_mask = ((grid == PLAINS) | (grid == EMPTY)).astype(jnp.float32)

    # For each settlement, count adjacent forest and buildable cells
    food_per_forest = _p(params, "food_per_forest")
    food_per_plains = _p(params, "food_per_plains")

    def compute_food_gain(i):
        x, y = sx[i], sy[i]
        gain = jnp.float32(0.0)
        # 8-neighborhood
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                if dx == 0 and dy == 0:
                    continue
                nx = jnp.clip(x + dx, 0, W - 1)
                ny = jnp.clip(y + dy, 0, H - 1)
                gain += forest_mask[ny, nx] * food_per_forest
                gain += buildable_mask[ny, nx] * food_per_plains
        return gain * alive[i]

    food_gains = jax.vmap(compute_food_gain)(jnp.arange(MAX_SETTLEMENTS))
    food = food + food_gains

    # Population growth
    growth_thresh = _p(params, "population_growth_food_threshold")
    growth_rate = _p(params, "population_growth_rate")
    growing = (food > growth_thresh) & (alive == 1)
    pop = jnp.where(growing, pop * (1 + growth_rate), pop)

    # Wealth from tech
    wealth = wealth + 0.05 * tech * alive

    # Port development (simplified: check if adjacent to ocean)
    # Pre-compute ocean adjacency map
    ocean_mask = (grid == OCEAN).astype(jnp.float32)

    def is_coastal(i):
        x, y = sx[i], sy[i]
        coastal = jnp.float32(0.0)
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                if dx == 0 and dy == 0:
                    continue
                nx = jnp.clip(x + dx, 0, W - 1)
                ny = jnp.clip(y + dy, 0, H - 1)
                coastal += ocean_mask[ny, nx]
        return coastal > 0

    coastal = jax.vmap(is_coastal)(jnp.arange(MAX_SETTLEMENTS))
    port_thresh = _p(params, "port_wealth_threshold")
    new_ports = (~has_port.astype(bool)) & (wealth >= port_thresh) & coastal & (alive == 1)
    has_port = jnp.where(new_ports, 1, has_port)

    # Update grid for new ports
    def update_port_cell(carry, i):
        grid = carry
        should_update = new_ports[i]
        grid = jnp.where(should_update, grid.at[sy[i], sx[i]].set(PORT), grid)
        return grid, None

    grid, _ = jax.lax.scan(update_port_cell, grid, jnp.arange(MAX_SETTLEMENTS))

    # Longship
    ls_thresh = _p(params, "longship_wealth_threshold")
    new_ls = (~has_longship.astype(bool)) & (wealth >= ls_thresh) & (alive == 1)
    has_longship = jnp.where(new_ls, 1, has_longship)

    return {**state,
            "grid": grid, "pop": pop, "food": food, "wealth": wealth,
            "has_port": has_port, "has_longship": has_longship}


@jax.jit
def phase_conflict(state, params, key):
    """Raids between settlements. Pairwise distance-based."""
    alive = state["alive"]
    sx = state["settl_x"]
    sy = state["settl_y"]
    food = state["food"]
    wealth = state["wealth"]
    faction = state["faction"]
    has_longship = state["has_longship"]

    raid_prob_base = _p(params, "raid_prob_base")
    raid_food_thresh = _p(params, "raid_food_threshold")
    raid_desp_bonus = _p(params, "raid_desperation_bonus")
    loot_frac = _p(params, "raid_loot_fraction")
    collapse_thresh = _p(params, "collapse_threshold")
    ls_range = _p(params, "longship_range")

    # Pairwise Chebyshev distances
    dx = jnp.abs(sx[:, None] - sx[None, :])
    dy = jnp.abs(sy[:, None] - sy[None, :])
    dist = jnp.maximum(dx, dy)  # (MAX_SETTL, MAX_SETTL)

    # Raid range per attacker
    raid_range = 1 + has_longship * ls_range.astype(jnp.int32)

    # For each settlement, determine if it raids and who
    keys = jax.random.split(key, MAX_SETTLEMENTS)

    def process_raid(i):
        k1, k2 = jax.random.split(keys[i])
        # Raid probability
        prob = raid_prob_base + jnp.where(food[i] < raid_food_thresh, raid_desp_bonus, 0.0)
        will_raid = (jax.random.uniform(k1) < prob) & (alive[i] == 1)

        # Valid targets: alive, different faction, in range
        in_range = dist[i] <= raid_range[i]
        valid = in_range & (alive == 1) & (faction != faction[i])
        # Fallback: any alive in range
        any_valid = in_range & (alive == 1) & (jnp.arange(MAX_SETTLEMENTS) != i)
        target_mask = jnp.where(valid.sum() > 0, valid, any_valid)
        target_mask = target_mask & will_raid

        # Pick random target (uniform among valid)
        target_probs = target_mask.astype(jnp.float32)
        target_probs = target_probs / jnp.maximum(target_probs.sum(), 1e-8)
        target_idx = jax.random.choice(k2, MAX_SETTLEMENTS, p=target_probs)

        return will_raid & (target_mask.sum() > 0), target_idx

    raids_happen, targets = jax.vmap(process_raid)(jnp.arange(MAX_SETTLEMENTS))

    # Apply raids (simplified: each raider steals from target)
    for_food_delta = jnp.zeros(MAX_SETTLEMENTS)
    for_wealth_delta = jnp.zeros(MAX_SETTLEMENTS)

    def apply_raid(carry, i):
        fd, wd = carry
        happens = raids_happen[i]
        t = targets[i]
        loot_f = food[t] * loot_frac * happens
        loot_w = wealth[t] * loot_frac * happens
        fd = fd.at[i].add(loot_f)
        fd = fd.at[t].add(-loot_f)
        wd = wd.at[i].add(loot_w)
        wd = wd.at[t].add(-loot_w)
        return (fd, wd), None

    (food_delta, wealth_delta), _ = jax.lax.scan(
        apply_raid, (for_food_delta, for_wealth_delta), jnp.arange(MAX_SETTLEMENTS)
    )

    food = food + food_delta
    wealth = wealth + wealth_delta

    # Collapse check
    collapsed = (food < collapse_thresh) & (alive == 1)
    alive = jnp.where(collapsed, 0, alive)

    # Update grid for collapsed settlements
    key, subkey = jax.random.split(key)
    collapse_rolls = jax.random.uniform(subkey, shape=(MAX_SETTLEMENTS,))
    ctp = _p(params, "collapse_to_plains_prob")
    ctf = _p(params, "collapse_to_forest_prob")

    def collapse_cell(carry, i):
        grid = carry
        is_collapsed = collapsed[i]
        roll = collapse_rolls[i]
        new_val = jnp.where(roll < ctf, FOREST,
                 jnp.where(roll < ctf + ctp, PLAINS, RUIN))
        grid = jnp.where(is_collapsed, grid.at[sy[i], sx[i]].set(new_val), grid)
        return grid, None

    grid, _ = jax.lax.scan(collapse_cell, state["grid"], jnp.arange(MAX_SETTLEMENTS))

    return {**state, "grid": grid, "food": food, "wealth": wealth, "alive": alive}


@jax.jit
def phase_trade(state, params, key):
    """Port-to-port trade: wealth/food exchange and tech diffusion."""
    alive = state["alive"]
    has_port = state["has_port"]
    sx = state["settl_x"]
    sy = state["settl_y"]
    food = state["food"]
    wealth = state["wealth"]
    tech = state["tech"]

    trade_range = _p(params, "trade_range")
    food_gain = _p(params, "trade_food_gain")
    wealth_gain = _p(params, "trade_wealth_gain")
    tech_diff = _p(params, "tech_diffusion_rate")

    # Port mask
    is_port = (has_port == 1) & (alive == 1)

    # Pairwise distances
    dx = jnp.abs(sx[:, None] - sx[None, :])
    dy = jnp.abs(sy[:, None] - sy[None, :])
    dist = jnp.maximum(dx, dy)

    # Trade pairs: both ports, in range, upper triangle only
    can_trade = (is_port[:, None] & is_port[None, :] &
                 (dist <= trade_range) &
                 (jnp.arange(MAX_SETTLEMENTS)[:, None] < jnp.arange(MAX_SETTLEMENTS)[None, :]))

    # Count trades per settlement
    n_trades = can_trade.sum(axis=1) + can_trade.sum(axis=0)
    food = food + n_trades * food_gain
    wealth = wealth + n_trades * wealth_gain

    # Tech diffusion: each trade partner gets closer to max tech
    # Simplified: each port with trades moves toward global max among trading partners
    max_tech_available = jnp.where(is_port, tech, -jnp.inf)
    partner_max = jnp.where(can_trade | can_trade.T, max_tech_available[None, :], -jnp.inf).max(axis=1)
    has_partner = n_trades > 0
    tech = jnp.where(has_partner, tech + (partner_max - tech) * tech_diff, tech)

    return {**state, "food": food, "wealth": wealth, "tech": tech}


@jax.jit
def phase_winter(state, params, key):
    """Winter food loss and starvation collapse."""
    food = state["food"]
    pop = state["pop"]
    alive = state["alive"]

    winter_base = _p(params, "winter_food_loss_base")
    winter_std = _p(params, "winter_severity_std")
    base_pop = _p(params, "base_population")
    collapse_thresh = _p(params, "collapse_threshold")

    # Stochastic severity per settlement
    severity_noise = jax.random.normal(key, shape=(MAX_SETTLEMENTS,))
    severity = jnp.maximum(0.0, 1.0 + severity_noise * winter_std)

    pop_factor = jnp.maximum(1.0, pop / base_pop)
    food_consumed = winter_base * severity * pop_factor
    food = food - food_consumed * alive

    # Collapse from starvation
    collapsed = (food < collapse_thresh) & (alive == 1)
    alive = jnp.where(collapsed, 0, alive)

    # Grid updates for collapsed (same as conflict)
    key, subkey = jax.random.split(key)
    rolls = jax.random.uniform(subkey, shape=(MAX_SETTLEMENTS,))
    ctp = _p(params, "collapse_to_plains_prob")
    ctf = _p(params, "collapse_to_forest_prob")

    sy = state["settl_y"]
    sx = state["settl_x"]

    def collapse_cell(carry, i):
        grid = carry
        is_collapsed = collapsed[i]
        roll = rolls[i]
        new_val = jnp.where(roll < ctf, FOREST,
                 jnp.where(roll < ctf + ctp, PLAINS, RUIN))
        grid = jnp.where(is_collapsed, grid.at[sy[i], sx[i]].set(new_val), grid)
        return grid, None

    grid, _ = jax.lax.scan(collapse_cell, state["grid"], jnp.arange(MAX_SETTLEMENTS))

    return {**state, "grid": grid, "food": food, "alive": alive}


@jax.jit
def phase_environment(state, params, key):
    """Forest reclamation, ruin decay — vectorized over the full grid."""
    grid = state["grid"]

    reclaim_prob = _p(params, "reclaim_prob")
    ruin_decay_prob = _p(params, "ruin_decay_prob")

    key1, key2, key3 = jax.random.split(key, 3)
    rolls = jax.random.uniform(key1, shape=(H, W))
    rolls2 = jax.random.uniform(key2, shape=(H, W))

    # Count adjacent forest for each cell (conv-like operation)
    forest_mask = (grid == FOREST).astype(jnp.float32)
    # Sum 8-neighbors using shifts
    adj_forest = jnp.zeros((H, W))
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            if dx == 0 and dy == 0:
                continue
            adj_forest += jnp.roll(jnp.roll(forest_mask, dy, axis=0), dx, axis=1)

    has_adj_forest = adj_forest > 0

    # Ruin → forest (if adjacent forest and roll < reclaim_prob)
    ruin_to_forest = (grid == RUIN) & has_adj_forest & (rolls < reclaim_prob)
    # Ruin → plains (decay)
    ruin_to_plains = (grid == RUIN) & ~ruin_to_forest & (rolls2 < ruin_decay_prob)
    # Buildable → forest (reclamation)
    buildable_to_forest = ((grid == PLAINS) | (grid == EMPTY)) & has_adj_forest & (rolls < reclaim_prob)

    grid = jnp.where(ruin_to_forest, FOREST, grid)
    grid = jnp.where(ruin_to_plains, PLAINS, grid)
    grid = jnp.where(buildable_to_forest, FOREST, grid)

    return {**state, "grid": grid}


def run_sim_jax(state, params, key, n_years=50):
    """Run full simulation for n_years. Returns final grid."""

    def step(carry, year_key):
        state, params = carry
        k1, k2, k3, k4, k5 = jax.random.split(year_key, 5)
        state = phase_growth(state, params, k1)
        state = phase_conflict(state, params, k2)
        state = phase_trade(state, params, k3)
        state = phase_winter(state, params, k4)
        state = phase_environment(state, params, k5)
        return (state, params), None

    keys = jax.random.split(key, n_years)
    (final_state, _), _ = jax.lax.scan(step, (state, params), keys)
    return final_state["grid"]


def monte_carlo_jax(initial_grid_np, params_dict, n_runs=10000, key=None):
    """Run n_runs simulations in parallel using vmap. Returns (H, W, 6) probabilities."""
    if key is None:
        key = jax.random.PRNGKey(0)

    state = init_state(initial_grid_np, params_dict)
    params = params_to_array(params_dict)

    # Batch: replicate state across n_runs, split RNG keys
    keys = jax.random.split(key, n_runs)

    # vmap over RNG key only (state and params shared)
    batched_sim = jax.vmap(lambda k: run_sim_jax(state, params, k))
    final_grids = batched_sim(keys)  # (n_runs, H, W)

    # Count terrain classes
    counts = jnp.zeros((H, W, 6), dtype=jnp.float32)
    # Map terrain codes to classes
    class_map = jnp.zeros(12, dtype=jnp.int32)  # max code = 11
    class_map = class_map.at[0].set(0)   # EMPTY → 0
    class_map = class_map.at[10].set(0)  # OCEAN → 0
    class_map = class_map.at[11].set(0)  # PLAINS → 0
    class_map = class_map.at[1].set(1)   # SETTLEMENT → 1
    class_map = class_map.at[2].set(2)   # PORT → 2
    class_map = class_map.at[3].set(3)   # RUIN → 3
    class_map = class_map.at[4].set(4)   # FOREST → 4
    class_map = class_map.at[5].set(5)   # MOUNTAIN → 5

    classes = class_map[final_grids]  # (n_runs, H, W)
    for c in range(6):
        counts = counts.at[:, :, c].set((classes == c).sum(axis=0))

    probs = counts / n_runs
    return np.array(probs)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /Users/torbjornbeining/Alias_NM/challenges/astar-island && python -m pytest tests/test_local_sim_jax.py -v`
Expected: All 6 tests PASS

- [ ] **Step 5: Commit**

```bash
git add local_sim_jax.py tests/test_local_sim_jax.py
git commit -m "feat: implement JAX simulator with all 5 phases and batched MC"
```

---

### Task 7: JAX Sim Validation Against Python Sim

**Files:**
- Modify: `tests/test_local_sim_jax.py`

Validate that JAX sim produces statistically similar distributions to Python sim.

- [ ] **Step 1: Write validation test**

```python
# Add to tests/test_local_sim_jax.py
def test_jax_matches_python_sim_statistically():
    """JAX MC and Python MC should produce similar distributions (within noise)."""
    from local_sim_jax import monte_carlo_jax, DEFAULT_PARAMS_JAX
    from local_sim import monte_carlo, DEFAULT_PARAMS

    # Same grid
    grid = [[10] * 40 for _ in range(40)]
    for y in range(2, 38):
        for x in range(2, 38):
            grid[y][x] = 11
    grid[5][5] = 1; grid[10][10] = 1; grid[3][5] = 4; grid[4][5] = 4

    # Run both with same effective params, large N for convergence
    py_pred = monte_carlo(grid, DEFAULT_PARAMS, n_runs=500, n_workers=4)
    jax_pred = monte_carlo_jax(grid, DEFAULT_PARAMS_JAX, n_runs=500)

    # Compare: mean absolute difference should be small (< 0.1 per cell per class)
    # Note: they won't match exactly because random streams differ
    mad = np.abs(py_pred - jax_pred).mean()
    print(f"Mean absolute difference: {mad:.4f}")
    assert mad < 0.15, f"JAX and Python sims diverge too much: MAD={mad:.4f}"

    # Key behavioral check: settlement survival pattern should be similar
    # Check class 1 (settlement) predictions near initial settlements
    assert np.corrcoef(py_pred[:,:,1].flat, jax_pred[:,:,1].flat)[0,1] > 0.5
```

- [ ] **Step 2: Run validation test**

Run: `cd /Users/torbjornbeining/Alias_NM/challenges/astar-island && python -m pytest tests/test_local_sim_jax.py::test_jax_matches_python_sim_statistically -v -s`
Expected: PASS with MAD < 0.15

- [ ] **Step 3: If test fails, debug and adjust JAX phase implementations**

Compare fingerprints (survival_rate, expansion_rate, etc.) between JAX and Python to identify which phase diverges. Adjust the corresponding JAX phase function.

- [ ] **Step 4: Commit**

```bash
git add tests/test_local_sim_jax.py
git commit -m "test: validate JAX simulator matches Python simulator statistically"
```

---

### Task 8: GCP GPU VM Setup

**Files:**
- Create: `gcp/setup_gpu_vm.sh`

- [ ] **Step 1: Create GPU VM setup script**

```bash
# gcp/setup_gpu_vm.sh
#!/bin/bash
# Provision GPU VM with JAX for parallel simulation.
# Usage: bash gcp/setup_gpu_vm.sh [PROJECT_ID]
set -euo pipefail

PROJECT_ID="${1:?Usage: $0 <project-id>}"
ZONE="europe-west4-a"  # L4 GPUs available here
VM_NAME="astar-gpu-sim"
MACHINE_TYPE="g2-standard-16"
ACCELERATOR="type=nvidia-l4,count=1"

echo "Creating GPU VM: $VM_NAME ($MACHINE_TYPE + L4) in $ZONE..."
gcloud compute instances create "$VM_NAME" \
    --project="$PROJECT_ID" \
    --zone="$ZONE" \
    --machine-type="$MACHINE_TYPE" \
    --accelerator="$ACCELERATOR" \
    --maintenance-policy=TERMINATE \
    --image-family=common-cu124-debian-12 \
    --image-project=deeplearning-platform-release \
    --boot-disk-size=200GB \
    --boot-disk-type=pd-ssd \
    --scopes=cloud-platform \
    --metadata="install-nvidia-driver=True"

echo "Waiting for VM and driver installation..."
sleep 120

echo "Installing JAX with CUDA support..."
gcloud compute ssh "$VM_NAME" --zone="$ZONE" --project="$PROJECT_ID" --command="
    python3 -m venv ~/venv
    source ~/venv/bin/activate
    pip install --upgrade pip
    pip install 'jax[cuda12]' numpy lightgbm scipy
    python3 -c 'import jax; print(f\"JAX devices: {jax.devices()}\"); assert len(jax.devices()) > 0'
"

echo "GPU VM ready. To connect:"
echo "  gcloud compute ssh $VM_NAME --zone=$ZONE --project=$PROJECT_ID"
echo ""
echo "To copy code:"
echo "  gcloud compute scp --recurse . $VM_NAME:~/astar-island/ --zone=$ZONE --project=$PROJECT_ID"
echo ""
echo "To delete when done:"
echo "  gcloud compute instances delete $VM_NAME --zone=$ZONE --project=$PROJECT_ID"
```

- [ ] **Step 2: Commit**

```bash
git add gcp/setup_gpu_vm.sh
git commit -m "feat: add GCP GPU VM setup script with JAX CUDA support"
```

---

### Task 9: Autoresearch Experiment Loop

**Files:**
- Create: `autoresearch/program.md`
- Create: `autoresearch/experiment.py`
- Create: `autoresearch/coordinator.py`
- Create: `gcp/run_autoresearch.sh`

- [ ] **Step 1: Create experiment program (agent instructions)**

```markdown
# autoresearch/program.md
# Astar Island Strategy Optimization — Experiment Program

## Objective
Find strategy configurations that maximize the viewport-masked
leave-one-round-out backtest score, with emphasis on worst-fold performance.

## Metric
- Primary: worst-fold score across 5 leave-one-round-out folds
- Secondary: mean score across all folds
- Target: worst-fold > 50, mean > 70

## What you can modify
Edit `autoresearch/experiment_config.json` to change:
- prior_strength (float, 1-100)
- pool_weight (float, 0-1)
- coverage_fraction (float, 0.3-1.0)
- n_sim_runs (int, 50-5000) — MC simulation count
- min_floor (float, 0.001-0.05) — minimum probability floor
- sim_params (dict) — any subset of simulator parameters

## What you cannot modify
- The evaluation harness (viewport_masked_eval.py)
- The scoring function
- The ground truth data

## Time budget
Each experiment must complete within 5 minutes wall-clock.

## Process
1. Read current best score from `autoresearch/results.json`
2. Modify `autoresearch/experiment_config.json` with your hypothesis
3. Run: `python autoresearch/experiment.py`
4. Check output score
5. If improved: commit config and update results.json
6. If not improved: revert and try different hypothesis
```

- [ ] **Step 2: Create experiment runner**

```python
# autoresearch/experiment.py
"""Run one experiment: load config → evaluate → report score."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from feature_predictor import load_cache, extract_seeds, build_feature_lookup, predict_feature_lookup
from viewport_masked_eval import ViewportMaskedEvaluator
from anti_overfit import regime_stratified_report

CONFIG_FILE = os.path.join(os.path.dirname(__file__), "experiment_config.json")
RESULTS_FILE = os.path.join(os.path.dirname(__file__), "results.json")
DEFAULT_CONFIG = {
    "prior_strength": 30.0,
    "pool_weight": 0.3,
    "coverage_fraction": 0.6,
    "n_sim_runs": 100,
    "min_floor": 0.005,
    "n_stochastic": 5,
    "sim_params": {},
}


def load_config():
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE) as f:
            return {**DEFAULT_CONFIG, **json.load(f)}
    return DEFAULT_CONFIG


def run_experiment():
    config = load_config()
    print(f"=== Experiment Config ===")
    print(json.dumps(config, indent=2))

    # Load data
    cache = load_cache()
    seeds = extract_seeds(cache)

    if not seeds:
        print("ERROR: No seeds found in cache")
        return

    # Build prior function using feature lookup (leave-one-out inside evaluator)
    def prior_builder(train_seeds):
        lookup = build_feature_lookup(train_seeds)
        return lambda grid: predict_feature_lookup(grid, lookup)

    # Evaluate
    evaluator = ViewportMaskedEvaluator(
        n_queries=50,
        viewport_size=15,
        prior_strength=config["prior_strength"],
        pool_weight=config["pool_weight"],
        n_stochastic=config["n_stochastic"],
    )

    start = time.time()
    results = evaluator.leave_one_round_out(seeds, prior_builder=prior_builder)
    elapsed = time.time() - start

    # Regime-stratified report
    regime_map = {}
    for s in seeds:
        rid = s["round_id"]
        # Detect regime from ground truth
        gt = s["ground_truth"]
        settl_prob = gt[:, :, 1].mean() + gt[:, :, 2].mean()
        regime_map[rid] = "collapse" if settl_prob < 0.02 else "survival"

    stratified = regime_stratified_report(results["per_fold"], regime_map)

    # Report
    print(f"\n=== Results ({elapsed:.0f}s) ===")
    print(f"Mean score:  {results['mean_score']:.1f}")
    print(f"Worst fold:  {results['worst_fold']:.1f}")
    print(f"Best fold:   {results['best_fold']:.1f}")
    print(f"Std:         {results['std']:.1f}")
    print(f"Per-fold:    {results['per_fold']}")
    print(f"Stratified:  {stratified}")

    # Save results
    entry = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": config,
        "results": results,
        "stratified": stratified,
        "elapsed_seconds": elapsed,
    }

    history = []
    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE) as f:
            history = json.load(f)

    history.append(entry)
    with open(RESULTS_FILE, "w") as f:
        json.dump(history, f, indent=2)

    return results


if __name__ == "__main__":
    run_experiment()
```

- [ ] **Step 3: Create coordinator for parallel experiments**

```python
# autoresearch/coordinator.py
"""Coordinate parallel experiment agents. Tracks best results and assigns configs."""
import json
import os
import subprocess
import sys
import time
from copy import deepcopy

import numpy as np

RESULTS_FILE = os.path.join(os.path.dirname(__file__), "results.json")
CONFIG_FILE = os.path.join(os.path.dirname(__file__), "experiment_config.json")

# Parameter ranges for random exploration
PARAM_RANGES = {
    "prior_strength": (5.0, 100.0),
    "pool_weight": (0.0, 1.0),
    "coverage_fraction": (0.3, 1.0),
    "min_floor": (0.001, 0.05),
}


def get_best_score():
    """Get best worst-fold score from history."""
    if not os.path.exists(RESULTS_FILE):
        return -1.0, {}
    with open(RESULTS_FILE) as f:
        history = json.load(f)
    if not history:
        return -1.0, {}
    best = max(history, key=lambda e: e["results"]["worst_fold"])
    return best["results"]["worst_fold"], best["config"]


def random_config(rng, base_config=None):
    """Generate random experiment config, optionally mutating a base."""
    if base_config is None:
        config = {}
        for key, (lo, hi) in PARAM_RANGES.items():
            config[key] = float(rng.uniform(lo, hi))
    else:
        config = deepcopy(base_config)
        # Mutate 1-2 parameters
        keys = list(PARAM_RANGES.keys())
        n_mutate = rng.integers(1, 3)
        for key in rng.choice(keys, size=n_mutate, replace=False):
            lo, hi = PARAM_RANGES[key]
            config[key] = float(rng.uniform(lo, hi))
    return config


def run_loop(n_experiments=100, timeout_seconds=300):
    """Run experiment loop: generate config, evaluate, keep if improved."""
    rng = np.random.default_rng(int(time.time()))
    best_score, best_config = get_best_score()
    print(f"Starting. Current best worst-fold: {best_score:.1f}")

    for i in range(n_experiments):
        # Generate config: 50% random, 50% mutation of best
        if best_score > 0 and rng.random() < 0.5:
            config = random_config(rng, best_config)
        else:
            config = random_config(rng)

        # Write config
        with open(CONFIG_FILE, "w") as f:
            json.dump(config, f, indent=2)

        print(f"\n--- Experiment {i+1}/{n_experiments} ---")
        print(f"Config: {config}")

        # Run experiment
        try:
            result = subprocess.run(
                [sys.executable, os.path.join(os.path.dirname(__file__), "experiment.py")],
                capture_output=True, text=True, timeout=timeout_seconds,
            )
            print(result.stdout[-500:] if len(result.stdout) > 500 else result.stdout)
            if result.returncode != 0:
                print(f"FAILED: {result.stderr[-200:]}")
                continue
        except subprocess.TimeoutExpired:
            print(f"TIMEOUT after {timeout_seconds}s")
            continue

        # Check if improved
        new_score, _ = get_best_score()
        if new_score > best_score:
            print(f"*** IMPROVED: {best_score:.1f} → {new_score:.1f} ***")
            best_score = new_score
            best_config = config

    print(f"\nDone. Final best worst-fold: {best_score:.1f}")
    print(f"Best config: {best_config}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=100, help="Number of experiments")
    parser.add_argument("--timeout", type=int, default=300, help="Per-experiment timeout (s)")
    args = parser.parse_args()
    run_loop(n_experiments=args.n, timeout_seconds=args.timeout)
```

- [ ] **Step 4: Create autoresearch runner script**

```bash
# gcp/run_autoresearch.sh
#!/bin/bash
# Run autoresearch experiment loop on GPU VM.
# Usage: ssh into GPU VM, then: bash gcp/run_autoresearch.sh
set -euo pipefail

cd ~/astar-island
source ~/venv/bin/activate

export AINM_TOKEN="${AINM_TOKEN:?Set AINM_TOKEN first}"

echo "=== Starting autoresearch loop ==="
echo "GPU: $(python3 -c 'import jax; print(jax.devices())')"
echo "Time: $(date)"

python3 autoresearch/coordinator.py \
    --n 200 \
    --timeout 300 \
    2>&1 | tee autoresearch_log_$(date +%Y%m%d_%H%M%S).txt

echo "=== Autoresearch complete ==="
echo "Results in autoresearch/results.json"
```

- [ ] **Step 5: Commit**

```bash
mkdir -p autoresearch
git add autoresearch/program.md autoresearch/experiment.py autoresearch/coordinator.py gcp/run_autoresearch.sh
git commit -m "feat: add autoresearch experiment loop for automated strategy optimization"
```

---

### Task 10: Integration — Wire Everything Together

**Files:**
- Modify: `calibrate_from_replays.py` — add viewport-masked scoring mode
- Create: `run_full_eval.py` — single script to evaluate any strategy under competition constraints

- [ ] **Step 1: Create full evaluation script**

```python
# run_full_eval.py
"""Full competition-realistic evaluation with all anti-overfitting measures.

Usage:
    python run_full_eval.py                     # default config
    python run_full_eval.py --prior-strength 50 # override param
"""
import argparse
import json
import numpy as np

from feature_predictor import load_cache, extract_seeds, build_feature_lookup, predict_feature_lookup
from viewport_masked_eval import ViewportMaskedEvaluator
from anti_overfit import regime_stratified_report, ensemble_predictions
from augment import augment_pair


def main():
    parser = argparse.ArgumentParser(description="Competition-realistic evaluation")
    parser.add_argument("--prior-strength", type=float, default=30.0)
    parser.add_argument("--pool-weight", type=float, default=0.3)
    parser.add_argument("--n-queries", type=int, default=50)
    parser.add_argument("--n-stochastic", type=int, default=10)
    parser.add_argument("--augment", action="store_true", help="Use D4 augmentation for training")
    args = parser.parse_args()

    cache = load_cache()
    seeds = extract_seeds(cache)
    print(f"Loaded {len(seeds)} seeds from {len(set(s['round_id'] for s in seeds))} rounds")

    def prior_builder(train_seeds):
        if args.augment:
            aug_seeds = []
            for s in train_seeds:
                for aug_grid, aug_dist in augment_pair(s["initial_grid"], s["ground_truth"]):
                    aug_seeds.append({
                        "initial_grid": aug_grid.tolist(),
                        "ground_truth": aug_dist,
                        "round_id": s["round_id"],
                    })
            train_seeds = aug_seeds
        lookup = build_feature_lookup(train_seeds)
        return lambda grid: predict_feature_lookup(grid, lookup)

    evaluator = ViewportMaskedEvaluator(
        n_queries=args.n_queries,
        viewport_size=15,
        prior_strength=args.prior_strength,
        pool_weight=args.pool_weight,
        n_stochastic=args.n_stochastic,
    )

    print("Running leave-one-round-out evaluation...")
    results = evaluator.leave_one_round_out(seeds, prior_builder=prior_builder)

    # Detect regimes
    regime_map = {}
    for s in seeds:
        rid = s["round_id"]
        gt = s["ground_truth"]
        settl_prob = gt[:, :, 1].mean() + gt[:, :, 2].mean()
        regime_map[rid] = "collapse" if settl_prob < 0.02 else "survival"

    stratified = regime_stratified_report(results["per_fold"], regime_map)

    print(f"\n{'='*50}")
    print(f"RESULTS (viewport-masked, leave-one-round-out)")
    print(f"{'='*50}")
    print(f"Mean score:     {results['mean_score']:.1f}")
    print(f"Worst fold:     {results['worst_fold']:.1f}")
    print(f"Best fold:      {results['best_fold']:.1f}")
    print(f"Std:            {results['std']:.1f}")
    print(f"\nPer fold:")
    for rid, score in results["per_fold"].items():
        regime = regime_map.get(rid, "?")
        print(f"  {rid[:8]} ({regime:>8}): {score:.1f}")
    print(f"\nStratified: {json.dumps(stratified, indent=2)}")
    print(f"\nConfig: prior_strength={args.prior_strength}, "
          f"pool_weight={args.pool_weight}, augment={args.augment}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Test the full pipeline locally**

Run: `cd /Users/torbjornbeining/Alias_NM/challenges/astar-island && python run_full_eval.py --n-stochastic 2`
Expected: Prints per-fold scores with regime stratification. No crashes.

- [ ] **Step 3: Commit**

```bash
git add run_full_eval.py
git commit -m "feat: add full competition-realistic evaluation pipeline"
```

---

## Execution Order

Tasks can be parallelized as follows:

```
Stream A (CPU):                    Stream B (GPU):
┌──────────┐                       ┌──────────┐
│ Task 1   │ D4 augmentation       │ Task 5   │ JAX state structs
│ Task 2   │ Viewport eval    ←──→ │ Task 6   │ JAX phases
│ Task 3   │ Anti-overfit          │ Task 7   │ JAX validation
└────┬─────┘                       │ Task 8   │ GPU VM setup
     │                             └────┬─────┘
     │                                  │
     ├──────────────────────────────────┤
     │                                  │
┌────┴─────┐                       ┌────┴─────┐
│ Task 4   │ CPU VM setup          │ Task 9   │ Autoresearch
└────┬─────┘                       └────┬─────┘
     │                                  │
     └──────────────┬───────────────────┘
                    │
               ┌────┴─────┐
               │ Task 10  │ Integration
               └──────────┘
```

**Independent tasks (can run in parallel):**
- Tasks 1, 2, 3 (anti-overfit infrastructure)
- Tasks 5, 6 (JAX sim)
- Tasks 4, 8 (VM setup scripts)

**Dependencies:**
- Task 7 depends on Tasks 5, 6
- Task 9 depends on Tasks 2, 3
- Task 10 depends on Tasks 1-3, 7, 9

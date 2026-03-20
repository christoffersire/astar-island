# GPU Parallel Strategy & Anti-Overfitting Design

**Date:** 2026-03-20
**Status:** Approved
**Context:** NM i AI 2026 — Astar Island challenge, rank 45/207

## Problem Statement

We have 5 completed rounds of data (only 5 unique 40x40 grids) and unlimited GCP credits. We need to:
1. Maximize simulation throughput for calibration and strategy search
2. Prevent overfitting on 5 rounds
3. Account for the competition-vs-training mismatch (full grid in replay vs 15x15 viewport in competition)
4. Test multiple strategies in parallel

## Architecture: Two Parallel Workstreams

### Stream A: CPU (starts immediately)

**GCP VM:** `c3-highcpu-176` (176 vCPUs), `europe-north1`, ~$4/hr

**A1: Finish replay fetch**
- Resume for remaining rounds (`76909e29`, `71451d74`)
- Extract compact `.npy` final-frame distributions
- Target: 100 replays × 5 seeds × 5 rounds = 2,500 total

**A2: Viewport-masked backtesting harness**
- New evaluation mode simulating competition constraints:
  - Input: initial grid (full 40x40) + 50 queries of 15x15 viewports
  - Must predict full 40x40×6 from partial observations
  - Score: same entropy-weighted KL formula as competition
- This becomes the ONLY evaluation metric

**A3: Anti-overfitting framework**
- Leave-one-round-out CV (5-fold, each fold = 1 round)
- Grid augmentation — 8x via D4 symmetry (rotations/reflections)
- Viewport noise injection — randomly offset viewport positions during training
- Early stopping on held-out round's viewport-masked score
- Report both mean and worst-fold scores

**A4: Parallel calibration sweep**
- `calibrate_from_replays.py --workers 176 --candidates 10000`
- Sweep 22 sim parameters against replay trajectory fingerprints
- Output: per-regime calibrated params (survival vs collapse)

**A5: Baseline model training**
- LightGBM with anti-overfit improvements
- Viewport-masked features only
- Establish baseline scores under realistic evaluation

### Stream B: GPU (starts in parallel)

**GCP VM:** `g2-standard-16` with 1x L4 (24GB) or `a2-highgpu-1g` with 1x A100 (40GB)

**B1: JAX sim rewrite** (`local_sim_jax.py`)
- Port 5-phase Norse sim to JAX with `jax.vmap` for batch parallelism
- Entire state (40×40 grid + settlement stats) as JAX arrays
- Single GPU: 10,000+ sims simultaneously (vs 176 on CPU)
- Validate JAX output matches Python `local_sim.py` within stochastic tolerance

**B2: GPU-parallel calibration**
- Same sweep as CPU but 50-100x faster
- 100K+ parameter candidates in minutes
- Per-regime calibration with global optima search

**B3: Autoresearch experiment loop**
- Adapted from Karpathy's autoresearch pattern:
  - Fixed metric: viewport-masked leave-one-round-out backtest score
  - Mutable: strategy config (prior_strength, pool_weight, viewport placement, regime thresholds, sim params)
  - Loop: modify config → run GPU-sim backtest → score → keep/discard
  - Budget: 5-minute wall-clock per experiment
- 4-8 parallel experiment agents on separate VMs
- Ensemble top performers

### Convergence (Day 3+)

GPU sim replaces CPU sim. Autoresearch loop uses calibrated baselines from Stream A. Best strategies feed into the competition pipeline.

## Anti-Overfitting Strategy

Cardinal rule: every experiment is scored under competition-realistic conditions.

| Technique | What it does | Why it matters |
|---|---|---|
| Leave-one-round-out CV | Train on 4 rounds, eval on 1, rotate | Only honest eval with 5 datapoints |
| Grid D4 augmentation | 8 rotations/reflections per grid | 5 grids → 40 effective grids |
| Viewport masking | Train/eval on 15×15 crops, not full grid | Prevents learning full-grid patterns unavailable in competition |
| Information bottleneck | Features only from observable cells | Model can't cheat with unseen information |
| Regime-stratified eval | Report survival and collapse scores separately | Prevents survival overfitting hiding collapse failures |
| Worst-fold reporting | Optimize for worst leave-one-out fold, not mean | Directly targets the 7.4 collapse disaster |
| Ensemble across folds | Each fold produces a model; average predictions | Reduces variance from any single split |
| Parameter count budget | Cap model complexity relative to training examples | Hard limit: ~100 effective parameters for 5 grids |

## File Structure

```
astar-island/
├── gcp/
│   ├── setup_cpu_vm.sh          # Provision + configure CPU VM
│   ├── setup_gpu_vm.sh          # Provision + configure GPU VM
│   ├── run_calibration.sh       # Launch parallel calibration
│   └── run_autoresearch.sh      # Launch experiment loop
├── local_sim_jax.py             # JAX port of local_sim.py
├── viewport_masked_eval.py      # Competition-realistic evaluation
├── augment.py                   # D4 grid augmentation
├── autoresearch/
│   ├── program.md               # Instructions for experiment agents
│   ├── experiment.py            # Single experiment runner
│   └── coordinator.py           # Orchestrates parallel agents
└── anti_overfit.py              # CV, ensembling, regularization utils
```

## Key Decisions

1. **JAX over CuPy/PyTorch:** JAX's `vmap` is the cleanest path for batching a simulation loop. No explicit CUDA kernels needed.
2. **Autoresearch over Optuna/Bayesian optimization:** The strategy space isn't just hyperparameters — it includes algorithmic choices (viewport placement, regime detection). Autoresearch's "modify code, test, keep/discard" loop handles this naturally.
3. **Worst-fold over mean-fold optimization:** Our catastrophic collapse round (7.4) shows that mean performance hides tail risk. Optimizing worst-fold directly addresses this.
4. **L4 GPU as default:** 24GB VRAM is sufficient for batching 10K 40×40 grids. A100 only needed if we add neural models.

## Competition-Training Alignment

Training (replay/offline): full 40x40 at every year, 100+ replays per seed.
Competition (live round): full 40x40 initial grid + 50 queries of 15x15 viewports of year-50.

Resolution: viewport-masked evaluation. During training/eval, the model receives:
- Full initial grid (year 0) — same as competition
- N simulated 15x15 viewport observations (sampled from replay distributions) — mimics competition queries
- Must output full 40x40×6 probability distribution

This ensures no strategy can exploit information unavailable during competition.

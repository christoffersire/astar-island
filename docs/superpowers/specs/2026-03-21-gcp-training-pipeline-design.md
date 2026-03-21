# GCP Training & Evaluation Pipeline

**Date:** 2026-03-21
**Status:** approved

## Overview

Deploy training and evaluation workloads to GCP for maximum throughput:
- 4 GPU VMs for JAX hyperparameter sweep (parallel)
- 1 GPU VM for XGBoost entropy-weighted training
- 1 CPU VM for full backtest + diversity analysis across all 8 strategies

All VMs auto-delete when done. Results pushed to GCS (`gs://astar-island-data`).

## GCP Project

- Project: `ai-nm26osl-1799`
- Zone: `europe-west4-a` (GPU) / `europe-north1-b` (CPU)
- Bucket: `gs://astar-island-data`

## VM Configuration

| VM Name | Machine | GPU | Task | Est. Time |
|---------|---------|-----|------|-----------|
| astar-jax-0 | g2-standard-16 | L4 | JAX (64,32) lr=1e-3 | ~15 min |
| astar-jax-1 | g2-standard-16 | L4 | JAX (128,64) lr=1e-3 | ~20 min |
| astar-jax-2 | g2-standard-16 | L4 | JAX (256,128) lr=5e-4 | ~30 min |
| astar-jax-3 | g2-standard-16 | L4 | JAX (128,64,32) lr=1e-3 | ~25 min |
| astar-xgb-0 | g2-standard-16 | L4 | XGBoost gpu_hist, entropy-weighted | ~10 min |
| astar-backtest | c3-highcpu-44 | none | Backtest all 8 strategies + diversity | ~30 min |

## Pipeline Flow

```
Phase 1 (parallel GPU training):
  gpu-0..3: JAX sweep → save model weights to GCS
  gpu-4:    XGBoost → save model to GCS

Phase 2 (after Phase 1 completes):
  cpu-0:    Pull models from GCS
            Backtest all 8 strategies (LOO, all rounds)
            Run StrategyDiversityAnalyzer
            Push results to GCS
```

## New Files

### gcp/train_jax.py
Training script run on each GPU VM. Takes hyperparameters as CLI args.

```
Usage: python gcp/train_jax.py \
    --hidden-dims 128,64 \
    --lr 1e-3 \
    --batch-size 4096 \
    --epochs 100 \
    --replay-dir data/replays \
    --output-dir results/jax_training \
    --validation-rounds <last-2-round-ids>
```

Steps:
1. Load training data from distribution.npy files
2. Train JaxPredictor with given hyperparameters
3. Evaluate on validation rounds using weighted_kl_score
4. Save: model weights, training log, validation scores
5. Upload results to GCS: `gs://astar-island-data/training/jax/{config_name}/`

### gcp/train_xgboost.py
Training script for entropy-weighted XGBoost on GPU.

```
Usage: python gcp/train_xgboost.py \
    --replay-dir data/replays \
    --output-dir results/xgb_training \
    --tree-method gpu_hist \
    --max-replays-per-seed 500
```

Steps:
1. Load all replay data
2. Train CellTransitionModel with entropy_weighted=True, tree_method='gpu_hist'
3. Evaluate on held-out rounds
4. Save model + SHAP feature importances
5. Upload to GCS: `gs://astar-island-data/training/xgboost/`

### gcp/backtest_all.py
Full backtest + diversity analysis script.

```
Usage: python gcp/backtest_all.py \
    --cache-path data/ground_truth/cache.json \
    --replay-dir data/replays \
    --output-dir results/backtest \
    --n-jobs 44
```

Steps:
1. Import all 8 strategy classes
2. Run backtest_strategy() for each (parallel via multiprocessing)
3. Collect full predictions for StrategyDiversityAnalyzer
4. Generate diversity report (correlation matrix, PCA, recommendations)
5. Save all results + report
6. Upload to GCS: `gs://astar-island-data/backtest/`

### gcp/deploy_jax_sweep.sh
Deploys 4 GPU VMs in parallel, each with different JAX config.

### gcp/deploy_xgboost_gpu.sh
Deploys 1 GPU VM for XGBoost training.

### gcp/deploy_backtest_all.sh
Deploys 1 CPU VM for full backtest + diversity.

## Deployment Pattern

All deploy scripts follow the existing pattern from `deploy_fetch_replays.sh`:
1. Create VM (or reuse existing)
2. Upload code via tar + scp
3. Install dependencies
4. Pull data from GCS
5. Run training/eval in background
6. Auto-delete VM when done

## Dependencies

GPU VMs need: `jax[cuda12]`, `equinox`, `optax`, `xgboost`, `numpy`, `scipy`, `scikit-learn`, `google-cloud-storage`
CPU VM needs: `numpy`, `scipy`, `scikit-learn`, `xgboost`, `google-cloud-storage`

## Output Structure in GCS

```
gs://astar-island-data/
├── training/
│   ├── jax/
│   │   ├── config_64_32_lr1e3/
│   │   │   ├── model_weights.eqx
│   │   │   ├── training_log.json
│   │   │   └── validation_scores.json
│   │   ├── config_128_64_lr1e3/
│   │   ├── config_256_128_lr5e4/
│   │   └── config_128_64_32_lr1e3/
│   └── xgboost/
│       ├── model.json
│       ├── feature_importances.json
│       └── training_log.json
├── backtest/
│   ├── per_strategy/
│   │   ├── v3_regime.json
│   │   ├── markov_standalone.json
│   │   └── ...
│   ├── diversity_report.md
│   ├── correlation_matrix.npy
│   └── pca_analysis.json
```

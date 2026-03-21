# Competition Loss Optimization

**Date:** 2026-03-21
**Status:** approved

## Overview

Two changes to directly optimize for the competition scoring metric (`100 * exp(-3 * entropy_weighted_KL)`) instead of generic cross-entropy/MSE:

1. **Sample-weighted XGBoost** — modify existing `CellTransitionModel` to weight training samples by neighborhood complexity (proxy for cell entropy). Two-pass training.
2. **JAX Neural Net** — new MLP trained with the exact competition loss function (entropy-weighted KL divergence) on Monte Carlo replay distributions.

## Context

Current models optimize cross-entropy (XGBoost) or MSE (feature lookups), but the competition weights cells by ground truth entropy. High-entropy cells (uncertain terrain — settlement borders, mixed areas) dominate the score. Directly optimizing for this should improve competition scores.

Training data: 15 rounds of replays with `distribution.npy` files (Monte Carlo averaged distributions). Train on rounds[:-2], validate on last 2 rounds using `weighted_kl_score()`.

## Change 1: Sample-weighted XGBoost

**File:** `components/cell_transition_model.py` (modify `fit()`)

**Approach:** Two-pass training:
1. First pass: train XGBoost normally (as today)
2. Predict on training data, compute entropy of predicted distributions
3. Second pass: retrain with `sample_weight=entropy_of_predictions`

This upweights cells where the model predicts high uncertainty — the same cells the competition metric weights highest.

## Change 2: JAX Neural Net

**New files:**
- `components/jax_predictor.py` — `JaxPredictor`: MLP model, training, prediction
- `strategies/jax_neural.py` — `JaxNeuralStrategy`: thin Strategy wrapper
- `tests/test_jax_predictor.py`
- `tests/test_strategy_jax_neural.py`

### JaxPredictor

**Architecture:** MLP (13 → 64 → 32 → 6) with softmax output.

**Input features:** Same 13 features as `CellTransitionModel` (terrain class, neighbor counts, distances, round-level context, position).

**Training data:** `distribution.npy` files from `data/replays/{round_id}/seed_{n}/`. Each is a (40, 40, 6) Monte Carlo probability distribution averaged across all replays for that seed. Train on all rounds except the last 2.

**Loss function:** Entropy-weighted KL divergence — the exact competition metric:
```python
def competition_loss(pred_logits, gt_distributions):
    q = jax.nn.softmax(pred_logits)
    p = gt_distributions
    kl = jnp.sum(p * jnp.log(jnp.clip(p, 1e-10) / jnp.clip(q, 1e-10)), axis=-1)
    ent = -jnp.sum(p * jnp.log(jnp.clip(p, 1e-10)), axis=-1)
    mask = ent > 0.01
    return jnp.where(mask, ent * kl, 0.0).sum() / jnp.maximum(mask.sum(), 1.0)
```

**Training loop:**
- Adam optimizer, lr=1e-3 with cosine decay
- Batch size: 4096 cells
- Epochs: 50 (early stopping on validation loss)
- Validation: last 2 rounds, scored with `weighted_kl_score()` from `core/scoring.py`

**Interface:**
```python
class JaxPredictor:
    def __init__(self, hidden_dims=(64, 32)):
        ...

    def fit(self, replay_dir, cache_path, exclude_rounds=None,
            validation_rounds=None, epochs=50, lr=1e-3):
        # Load distribution.npy files, extract features, train MLP

    def predict(self, initial_grid, round_features) -> np.ndarray:
        # Returns (40, 40, 6) probability distribution

    def save(self, path) / load(self, path):
        # Serialize/deserialize trained weights
```

### JaxNeuralStrategy

```python
class JaxNeuralStrategy(Strategy):
    name = "jax_neural"

    def recommended_for(self, map_analysis) -> float:
        return 0.5

    def query_budget(self) -> tuple[int, int]:
        return (5, self.detection_queries)

    def predict(self, round_id, initial_states, query_fn, budget):
        # 1. Regime detection (5-10 queries)
        # 2. Load/fit JaxPredictor on training data
        # 3. Predict per seed
        # 4. Post-process: enforce_floor + normalize
        # 5. Return PredictionResult
```

## Validation

- **Out-of-sample test:** Train on rounds[:-2], evaluate on last 2 rounds with `weighted_kl_score()`
- **Comparison:** Score the same 2 held-out rounds with v3+, XGBoost, and JAX — direct comparison
- **Diversity check:** Use `StrategyDiversityAnalyzer` to verify JAX produces uncorrelated errors

## Dependencies

- `jax`, `jaxlib` (already used in project — `run_autoresearch.sh`, `setup_gpu_vm.sh`)
- `equinox` or `flax` for MLP (check which is already used)
- `optax` for Adam optimizer

## Testing

- `tests/test_jax_predictor.py`: feature extraction shape, predict shape (unfitted fallback), fit+predict (slow, needs replays)
- `tests/test_strategy_jax_neural.py`: query_budget, recommended_for, predict_shape (slow)

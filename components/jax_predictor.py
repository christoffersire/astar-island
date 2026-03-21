"""JAX MLP predictor trained on entropy-weighted KL (competition metric).

Trains on Monte Carlo replay distributions (distribution.npy files)
directly optimizing the competition loss function.
"""
from __future__ import annotations

import json
import os

import numpy as np

from core.types import DIRS8, H, W, NUM_CLASSES, OCEAN, MOUNTAIN, PORT, SETTLEMENT

__all__ = ["JaxPredictor"]


class JaxPredictor:
    """MLP trained with the exact competition loss on replay distributions."""

    def __init__(self, hidden_dims=(64, 32), seed=42):
        self.hidden_dims = hidden_dims
        self.seed = seed
        self.params = None
        self.model_ = None
        self.fitted = False

    # ── fit ────────────────────────────────────────────────────────────────

    def fit(
        self,
        replay_dir: str = "data/replays",
        cache_path: str = "data/ground_truth/cache.json",
        exclude_rounds: list[str] | None = None,
        validation_rounds: list[str] | None = None,
        epochs: int = 50,
        lr: float = 1e-3,
        batch_size: int = 4096,
    ) -> None:
        """Train MLP on distribution.npy files.

        Args:
            replay_dir: Path to replay directory with distribution.npy files.
            cache_path: Path to ground truth cache (for round listing).
            exclude_rounds: Rounds to exclude from training.
            validation_rounds: Rounds for validation (last 2 recommended).
            epochs: Training epochs.
            lr: Learning rate.
            batch_size: Batch size for training.
        """
        try:
            import jax  # noqa: F401
            import jax.numpy as jnp  # noqa: F401
            import equinox as eqx  # noqa: F401
            import optax  # noqa: F401
        except ImportError:
            print("[jax_predictor] JAX/equinox/optax not installed, skipping fit")
            return

        X_train, y_train, X_val, y_val = self._load_training_data(
            replay_dir, exclude_rounds=exclude_rounds,
            validation_rounds=validation_rounds,
        )

        if len(X_train) == 0:
            print("[jax_predictor] No training data found, skipping fit")
            return

        self._train(X_train, y_train, X_val, y_val, epochs, lr, batch_size)

    # ── _load_training_data ───────────────────────────────────────────────

    def _load_training_data(
        self,
        replay_dir: str,
        exclude_rounds: list[str] | None = None,
        validation_rounds: list[str] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Load features + distribution targets from distribution.npy files.

        Returns:
            (X_train, y_train, X_val, y_val) where:
                X: (n_cells, 13) feature arrays
                y: (n_cells, 6) target distributions
        """
        from components.cell_transition_model import extract_cell_features_for_grid

        if not os.path.isdir(replay_dir):
            return (np.empty((0, 13)), np.empty((0, 6)),
                    np.empty((0, 13)), np.empty((0, 6)))

        round_dirs = sorted(
            d for d in os.listdir(replay_dir)
            if os.path.isdir(os.path.join(replay_dir, d))
        )

        train_X: list[np.ndarray] = []
        train_y: list[np.ndarray] = []
        val_X: list[np.ndarray] = []
        val_y: list[np.ndarray] = []

        for round_id in round_dirs:
            if exclude_rounds and round_id in exclude_rounds:
                continue

            is_val = validation_rounds and round_id in validation_rounds
            round_path = os.path.join(replay_dir, round_id)

            for seed_dir in sorted(os.listdir(round_path)):
                seed_path = os.path.join(round_path, seed_dir)
                if not seed_dir.startswith("seed_") or not os.path.isdir(seed_path):
                    continue

                dist_path = os.path.join(seed_path, "distribution.npy")
                if not os.path.exists(dist_path):
                    continue

                # Get initial grid from first replay
                replays = sorted(
                    f for f in os.listdir(seed_path) if f.endswith(".json")
                )
                if not replays:
                    continue
                with open(os.path.join(seed_path, replays[0])) as f:
                    replay = json.load(f)
                grid = np.array(replay["frames"][0]["grid"])

                # Round-level features
                n_ports = int(np.sum(grid == PORT))
                n_settlements = int(np.sum(grid == SETTLEMENT))
                n_coastal = 0
                for y_pos in range(H):
                    for x_pos in range(W):
                        if grid[y_pos, x_pos] == SETTLEMENT:
                            for dy, dx in DIRS8:
                                ny, nx = y_pos + dy, x_pos + dx
                                if 0 <= ny < H and 0 <= nx < W and grid[ny, nx] == OCEAN:
                                    n_coastal += 1
                                    break
                round_features = {
                    "n_ports": n_ports,
                    "n_settlements": n_settlements,
                    "n_coastal": n_coastal,
                }

                # Extract features
                features, mask = extract_cell_features_for_grid(grid, round_features)

                # Load distribution targets
                dist = np.load(dist_path)  # (40, 40, 6)
                targets = []
                for y_pos in range(H):
                    for x_pos in range(W):
                        if mask[y_pos, x_pos]:
                            targets.append(dist[y_pos, x_pos])
                targets_arr = np.array(targets) if targets else np.empty((0, NUM_CLASSES))

                if targets_arr.shape[0] != features.shape[0]:
                    continue

                if is_val:
                    val_X.append(features)
                    val_y.append(targets_arr)
                else:
                    train_X.append(features)
                    train_y.append(targets_arr)

        X_train = np.vstack(train_X) if train_X else np.empty((0, 13))
        y_train = np.vstack(train_y) if train_y else np.empty((0, 6))
        X_val = np.vstack(val_X) if val_X else np.empty((0, 13))
        y_val = np.vstack(val_y) if val_y else np.empty((0, 6))

        return X_train, y_train, X_val, y_val

    # ── _train ────────────────────────────────────────────────────────────

    def _train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int,
        lr: float,
        batch_size: int,
    ) -> None:
        """Run the JAX training loop with early stopping."""
        import jax
        import jax.numpy as jnp
        import equinox as eqx
        import optax

        key = jax.random.PRNGKey(self.seed)
        model = _MLP(X_train.shape[1], self.hidden_dims, NUM_CLASSES, key)
        optimizer = optax.adam(lr)
        opt_state = optimizer.init(eqx.filter(model, eqx.is_array))

        X_train_jax = jnp.array(X_train, dtype=jnp.float32)
        y_train_jax = jnp.array(y_train, dtype=jnp.float32)

        @eqx.filter_jit
        def step(model, opt_state, X_batch, y_batch):
            loss, grads = eqx.filter_value_and_grad(_competition_loss)(
                model, X_batch, y_batch
            )
            updates, opt_state_new = optimizer.update(
                grads, opt_state, eqx.filter(model, eqx.is_array)
            )
            model = eqx.apply_updates(model, updates)
            return model, opt_state_new, loss

        best_val_loss = float("inf")
        best_model = model
        patience = 10
        no_improve = 0

        n_samples = len(X_train)
        for epoch in range(epochs):
            # Shuffle
            key, subkey = jax.random.split(key)
            perm = jax.random.permutation(subkey, n_samples)
            X_shuffled = X_train_jax[perm]
            y_shuffled = y_train_jax[perm]

            # Mini-batch training
            epoch_loss = 0.0
            n_batches = 0
            for i in range(0, n_samples, batch_size):
                X_batch = X_shuffled[i : i + batch_size]
                y_batch = y_shuffled[i : i + batch_size]
                model, opt_state, loss = step(model, opt_state, X_batch, y_batch)
                epoch_loss += float(loss)
                n_batches += 1

            avg_loss = epoch_loss / max(n_batches, 1)

            # Validation
            if len(X_val) > 0:
                val_loss = float(
                    _competition_loss(
                        model,
                        jnp.array(X_val, dtype=jnp.float32),
                        jnp.array(y_val, dtype=jnp.float32),
                    )
                )
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_model = model
                    no_improve = 0
                else:
                    no_improve += 1

                if epoch % 10 == 0:
                    print(
                        f"[jax] Epoch {epoch}: "
                        f"train_loss={avg_loss:.4f} val_loss={val_loss:.4f}"
                    )

                if no_improve >= patience:
                    print(f"[jax] Early stopping at epoch {epoch}")
                    break
            else:
                best_model = model
                if epoch % 10 == 0:
                    print(f"[jax] Epoch {epoch}: train_loss={avg_loss:.4f}")

        self.model_ = best_model
        self.fitted = True

    # ── predict ───────────────────────────────────────────────────────────

    def predict(self, initial_grid, round_features) -> np.ndarray:
        """Returns (H, W, 6) probability distribution.

        Static cells: ocean -> class 0, mountain -> class 5.
        Dynamic cells: MLP output if fitted, uniform fallback otherwise.
        Floor at 0.005, renormalize.
        """
        from components.cell_transition_model import extract_cell_features_for_grid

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
            # Uniform fallback for dynamic cells
            for y in range(H):
                for x in range(W):
                    if mask[y, x]:
                        pred[y, x] = 1.0 / NUM_CLASSES
            # Ensure normalization for all cells
            pred /= pred.sum(axis=-1, keepdims=True)
            return pred

        import jax
        import jax.numpy as jnp

        X_jax = jnp.array(features, dtype=jnp.float32)
        logits = jax.vmap(self.model_)(X_jax)
        probs = np.array(jax.nn.softmax(logits))

        idx = 0
        for y in range(H):
            for x in range(W):
                if mask[y, x]:
                    pred[y, x] = probs[idx]
                    idx += 1

        # Floor at 0.005, renormalize
        pred = np.maximum(pred, 0.005)
        pred /= pred.sum(axis=-1, keepdims=True)
        return pred

    # ── save / load ───────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Serialize trained weights to disk."""
        import jax
        import equinox as eqx

        if not self.fitted or self.model_ is None:
            raise RuntimeError("Cannot save unfitted model")
        eqx.tree_serialise_leaves(path, self.model_)

    def load(self, path: str) -> None:
        """Load trained weights from disk."""
        import jax
        import equinox as eqx

        key = jax.random.PRNGKey(self.seed)
        # Create a template model with the same architecture
        template = _MLP(13, self.hidden_dims, NUM_CLASSES, key)
        self.model_ = eqx.tree_deserialise_leaves(path, template)
        self.fitted = True


# ── MLP Module ────────────────────────────────────────────────────────────────

def _make_mlp_module():
    """Lazily construct the MLP class so that equinox is only imported when needed."""
    import jax
    import jax.numpy as jnp
    import equinox as eqx

    class MLP(eqx.Module):
        layers: list

        def __init__(self, in_dim, hidden_dims, out_dim, key):
            keys = jax.random.split(key, len(hidden_dims) + 1)
            dims = [in_dim] + list(hidden_dims) + [out_dim]
            self.layers = []
            for i in range(len(dims) - 1):
                self.layers.append(eqx.nn.Linear(dims[i], dims[i + 1], key=keys[i]))

        def __call__(self, x):
            for layer in self.layers[:-1]:
                x = jax.nn.relu(layer(x))
            return self.layers[-1](x)  # raw logits

    return MLP


_MLP_cls = None


def _MLP(in_dim, hidden_dims, out_dim, key):
    """Create an MLP instance, lazily importing equinox."""
    global _MLP_cls
    if _MLP_cls is None:
        _MLP_cls = _make_mlp_module()
    return _MLP_cls(in_dim, hidden_dims, out_dim, key)


# ── Competition loss ──────────────────────────────────────────────────────────

def _competition_loss(model, X, y_true):
    """Entropy-weighted KL divergence — the exact competition metric."""
    import jax
    import jax.numpy as jnp

    logits = jax.vmap(model)(X)
    q = jax.nn.softmax(logits)
    p = y_true

    # KL(p || q)
    kl = jnp.sum(
        p * jnp.log(jnp.clip(p, 1e-10) / jnp.clip(q, 1e-10)), axis=-1
    )

    # Entropy of p (ground truth)
    ent = -jnp.sum(p * jnp.log(jnp.clip(p, 1e-10)), axis=-1)

    # Entropy-weighted mean KL
    mask = ent > 0.01
    weighted_kl = jnp.where(mask, ent * kl, 0.0).sum() / jnp.maximum(
        mask.sum(), 1.0
    )
    return weighted_kl

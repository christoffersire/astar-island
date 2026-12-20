"""Offline leave-one-round-out evaluation of the final XGBoost blend."""
import argparse

import numpy as np

from feature_predictor import build_terrain_baseline, extract_seeds, load_cache, weighted_kl_score
from feature_predictor_v2 import build_feature_lookup_v2
from solve_v6 import ensemble_predict, plan_viewports, predict_round


def sample_windows(gt, windows, rng):
    """Simulate independent cell outcomes. Class IDs 0–5 are valid terrain codes."""
    samples = []
    for x, y, w, h in windows:
        p = gt[y:y + h, x:x + w]
        cdf = p.cumsum(axis=-1)
        cdf[..., -1] = 1.0
        grid = (rng.random((h, w, 1)) >= cdf).sum(axis=-1)
        samples.append(dict(vx=x, vy=y, vw=w, vh=h, grid=grid.tolist()))
    return samples


def evaluate_fold(seeds, held_out, rng):
    training = [s for s in seeds if s["round_id"] != held_out]
    test = [s for s in seeds if s["round_id"] == held_out]
    if not training or len(test) != 5:
        raise ValueError("Expected training rounds and five held-out maps")

    # The cached replay model spans rounds. Rebuild the solver's feature-only
    # planning fallback here so the target cannot affect where we observe.
    model = dict(lookup=build_feature_lookup_v2(training),
                 baseline=build_terrain_baseline(training),
                 regime_lookups={}, regime_baselines={})
    states = [{"grid": s["initial_grid"]} for s in test]
    observations = []
    for state, target in zip(states, test):
        grid = state["grid"]
        prior = ensemble_predict(grid, model, ensemble_alpha=1.0)
        windows = plan_viewports(grid, 10, model_pred=prior)
        observations.append(sample_windows(target["ground_truth"], windows, rng))

    predictions, _ = predict_round(held_out, states, observations, training, require_xgb=True)
    for prediction in predictions:
        if (not np.isfinite(prediction).all() or (prediction < 0).any()
                or not np.allclose(prediction.sum(axis=-1), 1)):
            raise ValueError("Expected valid probability distributions")
    scores = [weighted_kl_score(s["ground_truth"], p)
              for s, p in zip(test, predictions, strict=True)]
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite score")
    return float(np.mean(scores))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Run every fold instead of the first")
    parser.add_argument("--seed", type=int, default=42, help="Observation sampling seed")
    args = parser.parse_args()
    seeds = extract_seeds(load_cache())
    rounds = sorted({s["round_id"] for s in seeds})
    if len(rounds) < 2:
        parser.error("Need at least two rounds")
    if not args.all:
        rounds = rounds[:1]
    print(f"Simulated observations, seed {args.seed}. Training XGBoost per fold.")
    scores = []
    for i, held_out in enumerate(rounds):
        rng = np.random.default_rng([args.seed, i])
        score = evaluate_fold(seeds, held_out, rng)
        print(f"Round {held_out}  {score:.4f}", flush=True)
        scores.append(score)
    print(f"Mean across {len(scores)} held-out round(s)  {np.mean(scores):.4f}")


if __name__ == "__main__":
    main()

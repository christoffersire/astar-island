"""Strategy diversity analysis — PCA and correlation on prediction errors."""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA

from core.types import H, W, NUM_CLASSES
from core.scoring import kl_divergence


def compute_per_cell_errors(predictions, ground_truth):
    """Per-cell KL divergence errors. Returns (H*W,) flattened."""
    kl = kl_divergence(ground_truth, predictions)
    return kl.flatten()


def compute_error_correlation(predictions, ground_truths):
    """Pairwise Pearson correlation of per-cell errors across strategies.

    predictions: {name: [pred_per_round]}
    ground_truths: [gt_per_round]
    Returns: (n_strategies, n_strategies) correlation matrix.
    """
    strategy_names = list(predictions.keys())
    error_vectors = []
    for name in strategy_names:
        errors = []
        for pred, gt in zip(predictions[name], ground_truths):
            errors.append(compute_per_cell_errors(pred, gt))
        error_vectors.append(np.concatenate(errors))
    error_matrix = np.array(error_vectors)
    return np.corrcoef(error_matrix)


def compute_pca_dimensions(error_matrix, threshold=0.95):
    """PCA on strategy error vectors.

    Returns n_effective_dimensions, explained_variance_ratios.
    """
    n_strategies = error_matrix.shape[0]
    pca = PCA(n_components=n_strategies)
    pca.fit(error_matrix.T)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    n_effective = int(np.searchsorted(cumulative, threshold) + 1)
    return {
        "n_effective_dimensions": min(n_effective, n_strategies),
        "explained_variance_ratios": pca.explained_variance_ratio_.tolist(),
        "cumulative_variance": cumulative.tolist(),
    }


class StrategyDiversityAnalyzer:
    def __init__(self):
        self.predictions = {}
        self.ground_truths = []
        self.round_ids = []
        self.scores = {}

    def collect_predictions(self, strategy_classes, cache_path="data/ground_truth/cache.json",
                            replay_dir="data/replays", budget=50, n_folds=None):
        """Run backtest collecting full predictions per strategy."""
        from components.feature_lookup import load_cache, extract_seeds
        from components.regime_detection import classify_round_regime
        from evaluation.backtest import make_mock_query_fn
        from core.scoring import weighted_kl_score

        cache = load_cache(cache_path)
        all_seeds = extract_seeds(cache)
        all_round_ids = sorted(set(s["round_id"] for s in all_seeds))
        if n_folds:
            all_round_ids = all_round_ids[:n_folds]

        self.round_ids = all_round_ids
        for rid in all_round_ids:
            test_seeds = [s for s in all_seeds if s["round_id"] == rid]
            gts = [s["ground_truth"] for s in test_seeds]
            self.ground_truths.append(np.mean(gts, axis=0))

        for strategy_cls in strategy_classes:
            name = strategy_cls.name if hasattr(strategy_cls, 'name') else strategy_cls.__name__
            preds, scores = [], []
            for rid in all_round_ids:
                train_ids = [r for r in all_round_ids if r != rid]
                test_seeds = [s for s in all_seeds if s["round_id"] == rid]
                strategy = strategy_cls(cache_path=cache_path, replay_dir=replay_dir, train_round_ids=train_ids)
                initial_states = [{"grid": s["initial_grid"]} for s in test_seeds]
                ground_truths_list = [s["ground_truth"] for s in test_seeds]
                initial_grids = [s["initial_grid"] for s in test_seeds]
                mock_fn = make_mock_query_fn(ground_truths_list, initial_grids)
                result = strategy.predict(rid, initial_states, mock_fn, budget)
                avg_pred = np.mean(result.predictions, axis=0)
                preds.append(avg_pred)
                seed_scores = [weighted_kl_score(gt, pred)
                               for gt, pred in zip(ground_truths_list, result.predictions)]
                scores.append(float(np.mean(seed_scores)))
            self.predictions[name] = preds
            self.scores[name] = scores

    def error_correlation_matrix(self):
        return compute_error_correlation(self.predictions, self.ground_truths)

    def pca_analysis(self):
        strategy_names = list(self.predictions.keys())
        error_vectors = []
        for name in strategy_names:
            errors = []
            for pred, gt in zip(self.predictions[name], self.ground_truths):
                errors.append(compute_per_cell_errors(pred, gt))
            error_vectors.append(np.concatenate(errors))
        result = compute_pca_dimensions(np.array(error_vectors))
        result["strategy_names"] = strategy_names
        return result

    def report(self):
        lines = ["# Strategy Diversity Report\n"]
        lines.append("## Backtest Scores")
        for name, scores in self.scores.items():
            lines.append(f"- **{name}**: mean={np.mean(scores):.1f}, worst={min(scores):.1f}")

        corr = self.error_correlation_matrix()
        names = list(self.predictions.keys())
        lines.append("\n## Error Correlation Matrix")
        header = "| |" + "|".join(f" {n[:12]} " for n in names) + "|"
        lines.append(header)
        lines.append("|" + "---|" * (len(names) + 1))
        for i, name in enumerate(names):
            row = f"| {name[:12]} |"
            for j in range(len(names)):
                row += f" {corr[i,j]:.2f} |"
            lines.append(row)

        pca = self.pca_analysis()
        lines.append(f"\n## PCA Analysis")
        lines.append(f"- Effective dimensions (95% variance): {pca['n_effective_dimensions']}")
        lines.append(f"- Explained variance: {[f'{v:.3f}' for v in pca['explained_variance_ratios']]}")

        lines.append("\n## Recommendations")
        for i, name_i in enumerate(names):
            max_corr = max(corr[i, j] for j in range(len(names)) if j != i)
            if max_corr > 0.85:
                lines.append(f"- **DROP** {name_i}: max correlation {max_corr:.2f} > 0.85")
            elif max_corr > 0.7:
                lines.append(f"- **WATCH** {name_i}: max correlation {max_corr:.2f} > 0.7")
            else:
                lines.append(f"- **KEEP** {name_i}: max correlation {max_corr:.2f} < 0.7")

        return "\n".join(lines)

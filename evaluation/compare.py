"""Head-to-head strategy comparison."""
from __future__ import annotations
from evaluation.backtest import BacktestResult


def compare_strategies(results: list[BacktestResult]) -> str:
    """Format head-to-head comparison table."""
    lines = []

    regimes = set()
    for r in results:
        regimes.update(r.per_regime.keys())
    regimes = sorted(regimes)

    header = f"{'Strategy':<20} {'Overall':>8} {'Worst':>8}"
    for regime in regimes:
        header += f" {regime:>10}"
    lines.append(header)
    lines.append("-" * len(header))

    for r in sorted(results, key=lambda x: x.overall_mean, reverse=True):
        row = f"{r.strategy_name:<20} {r.overall_mean:>8.1f} {r.worst_fold:>8.1f}"
        for regime in regimes:
            score = r.per_regime.get(regime, 0)
            row += f" {score:>10.1f}"
        lines.append(row)

    return "\n".join(lines)

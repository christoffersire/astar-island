# Autoresearch Experiment Agent — Program Instructions

## Objective

Maximize the **viewport-masked leave-one-round-out backtest score** with strong emphasis on
the worst-fold. A model that scores 90 on four rounds but collapses to 7 on one round is
worse than a model that scores 65 on every round.

## Metrics

| Metric | Priority | Target |
|---|---|---|
| `worst_fold` | PRIMARY | > 50 |
| `mean_score` | Secondary | > 70 |

An experiment is a **win** if it improves `worst_fold` without degrading `mean_score` by
more than 5 points. Ties on `worst_fold` are broken by `mean_score`.

## Evaluation Harness

Run experiments via:

```bash
python autoresearch/experiment.py
```

This script:
1. Loads `autoresearch/experiment_config.json`
2. Runs viewport-masked leave-one-round-out backtest
3. Appends results to `autoresearch/results.json`
4. Prints a summary to stdout

Do NOT modify `experiment.py` or the scoring functions. Only modify
`experiment_config.json` between runs.

## What You Can Modify

Edit `autoresearch/experiment_config.json`. Valid keys and ranges:

| Parameter | Type | Range | Notes |
|---|---|---|---|
| `prior_strength` | float | 1.0 – 100.0 | Strength of feature-lookup prior vs uniform; higher = trust prior more |
| `pool_weight` | float | 0.0 – 1.0 | Weight of pooled (all-round) prior vs per-round; 0.0 = pure per-round |
| `coverage_fraction` | float | 0.3 – 1.0 | Fraction of grid covered by stochastic viewports |
| `n_sim_runs` | int | 50 – 5000 | Monte Carlo runs for local simulator (ignored if sim disabled) |
| `min_floor` | float | 0.001 – 0.05 | Minimum probability floor before renormalization |
| `sim_params` | dict | — | Local simulator hidden params (see local_sim.DEFAULT_PARAMS) |

Example config:

```json
{
  "prior_strength": 10.0,
  "pool_weight": 0.0,
  "coverage_fraction": 0.7,
  "n_sim_runs": 200,
  "min_floor": 0.01,
  "sim_params": {}
}
```

## What You Cannot Modify

- `autoresearch/experiment.py` — evaluation harness
- `feature_predictor.py` — scoring functions (`weighted_kl_score`, etc.)
- `data/ground_truth_cache.json` — ground truth data
- `autoresearch/results.json` — results log (append-only, don't delete entries)

## Time Budget

Each experiment takes approximately 30–120 seconds depending on `n_sim_runs`.
Budget **5 minutes** maximum per config, after which the coordinator kills the process.

## Experiment Process

1. **Read** `autoresearch/results.json` to find the current best `worst_fold` score.
2. **Decide** on a config change:
   - 50% chance: fully random config within allowed ranges
   - 50% chance: mutate the best-found config (perturb one or two params ±20%)
3. **Write** the new config to `autoresearch/experiment_config.json`.
4. **Run** `python autoresearch/experiment.py` and wait for it to finish.
5. **Check** `autoresearch/results.json` for the new entry.
6. **Keep** if `worst_fold` improved (or tied with better `mean_score`), else discard.
7. Repeat from step 1.

## Regime Stratification

Pay special attention to the **collapse** regime (rounds where settlements die ~100%).
This is the source of catastrophic low scores. Look at the `regime_report` field in
results — if `collapse_mean` is low, focus mutations on params that affect the
collapse prediction: `prior_strength` (reduce to trust prior less) and `pool_weight`
(increase to blend in global prior).

## Tips

- Start with small `prior_strength` (5–15) to avoid overfit on the survival regime.
- `min_floor` of 0.005–0.01 often helps by smoothing degenerate predictions.
- `coverage_fraction` around 0.5–0.7 gives good regime signal without wasting budget.
- If `worst_fold < 20`, the collapse round is still catastrophic — try `pool_weight > 0.3`.

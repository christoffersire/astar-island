# Astar Island

You have one observation left. Do you look at the biggest settlement or the part of the map where the model is least certain?

In the [Astar Island challenge](https://app.ainm.no/docs/astar-island/overview), a simulator runs for 50 years on five 40 × 40 maps. Each query shows one possible outcome in a window up to 15 × 15 cells. The solver gets 50 queries across all five maps to estimate the probabilities of six terrain classes at every cell.

## Try the first decision offline

Run from the repository root with Python 3.13 in a virtual environment. The example uses synthetic data and needs no API token.

```sh
python -m pip install numpy==2.5.5 requests==2.34.2
python planner_demo.py
python -m unittest -v test_planner
```

The [example](planner_demo.py) puts nine settlements in the northwest. A simulated model is confident there but uncertain about a patch in the southeast. The priority changes when [the planner](solve_v6.py) sees the model’s uncertainty.

| Information available | Window origin (x, y) | Settlements inside | Uncertain cells inside |
| --- | --- | ---: | ---: |
| Starting terrain | (3, 3) | 9 | 0 |
| Starting terrain and model uncertainty | (24, 24) | 0 | 144 |

For subsequent queries, at least a quarter of each window must cover new ground. The [planner tests](test_planner.py) check that rule, the budget and map boundaries across 160 combinations.

## How the solver uses the observations

1. **Choose windows.** The planner scores areas by settlement density and uncertainty in the initial prediction. The live version can use a replay model for this first estimate.
2. **Estimate conditions.** The solver pools observations across the maps to estimate how often settlements survive and spread. Those rates help identify similar historical rounds.
3. **Combine two predictions.** One looks up how similar cells behaved in the closest rounds. Six XGBoost regressors learn from all training rounds using features including terrain, settlement clusters and the estimated rates. The lookup gets a separate rate correction. XGBoost already takes those rates as inputs, a distinction informed by Torbjorn’s `ensemble_blender.py`.
4. **Update the map.** The solver gives XGBoost more weight when the nearest historical match is weak, smooths the combined probabilities and incorporates observations at each cell.

## Evaluate the final blend offline

[The evaluator](evaluate_v6.py) and the solver both call `predict_round` in [solve_v6.py](solve_v6.py). The evaluator requires XGBoost to fit successfully. On macOS, XGBoost may need the OpenMP runtime installed separately.

```sh
python -m pip install -r requirements-eval.txt
python -m unittest -b -v test_planner test_evaluate
python evaluate_v6.py --seed 42
python evaluate_v6.py --all --seed 42
```

The first command after the tests evaluates one round. The last retrains for every round and prints each score and their mean. The local score uses entropy-weighted KL divergence, with higher scores indicating a closer match.

- **Split.** Each fold holds out all five maps from one round in `data/ground_truth_cache.json`. The other 21 rounds supply the planning lookup, nearest-round statistics and model training data. The evaluator skips the combined replay model because it could contain the held-out round.
- **Observation budget.** The planner chooses up to ten windows per map. Only then does the evaluator sample visible cells independently from the held-out distributions. It uses those distributions again to score the predictions.
- **Limits.** Independent samples omit the spatial correlations of a real simulator run. Leave-one-round-out evaluation can also train on later rounds. Interpret this as an offline experiment. It cannot establish a competition rank or reproduce the historical online setting.

## Other entry points

- [Legacy backtest](backtest_v6_fast.py) compares a lookup baseline with a lookup and optional Markov model. Its scores cover that earlier approach only.
- [Live solver](solve_v6.py) uses `AINM_TOKEN` when run directly. It calls the competition API, spends the available query budget and submits predictions. The offline examples avoid those actions.
- [Feature extraction](feature_predictor_v2.py), [scoring](feature_predictor.py) and [replay model builder](build_replay_model_v2.py) contain the underlying methods. Raw replay files are outside this repository.
- [Earlier experiments](archive/) include neural networks and simulation approaches. The neural networks overfit the available maps, and the local simulator struggled to reproduce where settlements spread.

#!/usr/bin/env python3
"""Debug V10 vs V9 prediction differences."""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from evaluation.backtest import make_mock_query_fn
from components.feature_lookup import load_cache, extract_seeds
from strategies.v10_validated import V10Strategy
from strategies.v9_continuous import V9Strategy
from core.scoring import weighted_kl_score

cache = load_cache()
seeds = extract_seeds(cache)

# Pick one round
all_round_ids = sorted(set(s["round_id"] for s in seeds))
test_round = all_round_ids[3]  # pick 4th round
print(f"Test round: {test_round[:8]}")

test_seeds = [s for s in seeds if s["round_id"] == test_round]
train_ids = [rid for rid in all_round_ids if rid != test_round]

initial_states = [{"grid": s["initial_grid"]} for s in test_seeds]
gts = [s["ground_truth"] for s in test_seeds]
grids = [s["initial_grid"] for s in test_seeds]
mock_fn9 = make_mock_query_fn(gts, grids, seed=42)
mock_fn10 = make_mock_query_fn(gts, grids, seed=42)

# V9
v9 = V9Strategy(train_round_ids=train_ids)
v9_result = v9.predict(test_round, initial_states, mock_fn9, 50)

# V10
v10 = V10Strategy(train_round_ids=train_ids)
v10_result = v10.predict(test_round, initial_states, mock_fn10, 50)

for i in range(len(test_seeds)):
    v9_pred = np.array(v9_result.predictions[i])
    v10_pred = np.array(v10_result.predictions[i])
    gt = np.array(gts[i])

    v9_score = weighted_kl_score(gt, v9_pred)
    v10_score = weighted_kl_score(gt, v10_pred)

    if i == 0:
        print(f"\nSeed {i}: V9={v9_score:.2f}, V10={v10_score:.2f}")
        print(f"V9 pred shape={v9_pred.shape}, sum range=[{v9_pred.sum(axis=-1).min():.4f}, {v9_pred.sum(axis=-1).max():.4f}]")
        print(f"V10 pred shape={v10_pred.shape}, sum range=[{v10_pred.sum(axis=-1).min():.4f}, {v10_pred.sum(axis=-1).max():.4f}]")
        print(f"V9 class means: {v9_pred.mean(axis=(0,1))}")
        print(f"V10 class means: {v10_pred.mean(axis=(0,1))}")

        v9_ent = (-v9_pred * np.log(v9_pred + 1e-10)).sum(axis=-1).mean()
        v10_ent = (-v10_pred * np.log(v10_pred + 1e-10)).sum(axis=-1).mean()
        print(f"V9 mean entropy: {v9_ent:.4f}")
        print(f"V10 mean entropy: {v10_ent:.4f}")

        # Find worst cells
        grid = np.array(grids[i])
        diffs = []
        for y in range(40):
            for x in range(40):
                if grid[y, x] not in [0, 4]:  # dynamic cells only
                    v9_kl = -np.sum(gt[y, x] * np.log(v9_pred[y, x] + 1e-10))
                    v10_kl = -np.sum(gt[y, x] * np.log(v10_pred[y, x] + 1e-10))
                    diffs.append((v10_kl - v9_kl, y, x))

        diffs.sort(reverse=True)
        print(f"\nTop 5 worst V10 cells (biggest KL increase vs V9):")
        for d, y, x in diffs[:5]:
            print(f"  ({y},{x}) init={grid[y,x]}: delta_KL={d:.4f}")
            print(f"    GT:  {gt[y,x]}")
            print(f"    V9:  {v9_pred[y,x]}")
            print(f"    V10: {v10_pred[y,x]}")

        print(f"\nTop 5 best V10 cells (biggest KL decrease vs V9):")
        for d, y, x in diffs[-5:]:
            print(f"  ({y},{x}) init={grid[y,x]}: delta_KL={d:.4f}")
            print(f"    GT:  {gt[y,x]}")
            print(f"    V9:  {v9_pred[y,x]}")
            print(f"    V10: {v10_pred[y,x]}")

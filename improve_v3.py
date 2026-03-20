#!/usr/bin/env python3
"""
Post-R4 improvements:
1. Retrain feature lookup with all 4 rounds (20 seeds)
2. Multi-axis regime adjustment
3. Try per-regime ML model
4. Cell-level error analysis of R4
"""

import json
import os
import numpy as np
import requests
from collections import defaultdict
from feature_predictor import (
    load_cache, extract_seeds, weighted_kl_score, entropy, kl_divergence,
    build_feature_lookup, build_terrain_baseline, predict_feature_lookup,
    NUM_CLASSES, W, H, MIN_PROB,
)
from regime_predictor import (
    classify_round_regime, detect_regime_from_observations,
    select_regime_detection_viewports, simulate_query_from_gt,
)
from regime_adjust import adjust_prior_to_regime, compute_prior_regime_stats

TOKEN = os.environ.get("AINM_TOKEN", "")
BASE = "https://api.ainm.no"


def main():
    cache = load_cache()
    seeds = extract_seeds(cache)
    rounds = defaultdict(list)
    for s in seeds:
        rounds[s["round_id"]].append(s)

    print(f"Total: {len(seeds)} seeds from {len(rounds)} rounds\n")

    # ── Item 4: Cell-level error analysis ────────────────────────────────────
    print("=" * 70)
    print("ITEM 4: R4 CELL-LEVEL ERROR ANALYSIS")
    print("=" * 70)

    r4_id = "8e839974-b13b-407b-a5e7-fc749d877195"
    session = requests.Session()
    session.headers["Authorization"] = f"Bearer {TOKEN}"

    classes = ['Empty', 'Settl', 'Port', 'Ruin', 'Forest', 'Mount']

    for seed_idx in range(2):
        a = session.get(f"{BASE}/astar-island/analysis/{r4_id}/{seed_idx}").json()
        pred = np.array(a['prediction'])
        gt = np.array(a['ground_truth'])
        grid = np.array(a['initial_grid'])

        kl = kl_divergence(gt, pred)

        print(f"\n  Seed {seed_idx} (score={a['score']:.2f}):")
        for code, name in [(11, 'Plains'), (1, 'Settlement'), (2, 'Port'), (4, 'Forest')]:
            mask = grid == code
            if mask.sum() == 0:
                continue
            gt_avg = gt[mask].mean(axis=0)
            pred_avg = pred[mask].mean(axis=0)
            avg_kl = kl[mask].mean()
            print(f"\n    {name} ({mask.sum()} cells, avg_kl={avg_kl:.4f}):")
            for i in range(6):
                if gt_avg[i] > 0.01 or pred_avg[i] > 0.01:
                    err = gt_avg[i] - pred_avg[i]
                    flag = " ←←" if abs(err) > 0.08 else " ←" if abs(err) > 0.04 else ""
                    print(f"      {classes[i]:8s}: gt={gt_avg[i]:.3f}  pred={pred_avg[i]:.3f}  err={err:+.3f}{flag}")

    # ── Item 1: Retrain with all 4 rounds ────────────────────────────────────
    print(f"\n\n{'='*70}")
    print("ITEM 1: RETRAIN WITH ALL 4 ROUNDS")
    print("=" * 70)

    # Round-held-out evaluation with regime-specific training
    for held_out in rounds:
        test_seeds = rounds[held_out]
        test_regime, test_surv = classify_round_regime(test_seeds)

        # Strategy A: same-regime training from other rounds
        same_regime_train = [s for rid, rs in rounds.items() if rid != held_out
                             for s in rs if classify_round_regime(rs)[0] == test_regime]
        # Strategy B: all other rounds
        all_train = [s for rid, rs in rounds.items() if rid != held_out for s in rs]

        scores_a, scores_b = [], []
        for seed in test_seeds:
            grid = seed["initial_grid"]
            gt = seed["ground_truth"]

            if same_regime_train:
                lookup_a = build_feature_lookup(same_regime_train)
                baseline_a = build_terrain_baseline(same_regime_train)
                pred_a = predict_feature_lookup(grid, lookup_a, baseline_a)
                scores_a.append(weighted_kl_score(gt, pred_a))

            lookup_b = build_feature_lookup(all_train)
            baseline_b = build_terrain_baseline(all_train)
            pred_b = predict_feature_lookup(grid, lookup_b, baseline_b)
            scores_b.append(weighted_kl_score(gt, pred_b))

        sa = f"{np.mean(scores_a):.2f}" if scores_a else "N/A"
        sb = f"{np.mean(scores_b):.2f}"
        print(f"  {held_out[:8]} ({test_regime}, surv={test_surv:.3f}): "
              f"same-regime={sa}  all-train={sb}  "
              f"train_same={len(same_regime_train)} train_all={len(all_train)}")

    # ── Item 2: Multi-axis regime adjustment ─────────────────────────────────
    print(f"\n\n{'='*70}")
    print("ITEM 2: MULTI-AXIS ADJUSTMENT (survival + expansion + forest)")
    print("=" * 70)

    for held_out in rounds:
        test_seeds = rounds[held_out]
        test_regime, test_surv = classify_round_regime(test_seeds)

        same_regime_train = [s for rid, rs in rounds.items() if rid != held_out
                             for s in rs if classify_round_regime(rs)[0] == test_regime]
        if not same_regime_train:
            same_regime_train = [s for rid, rs in rounds.items() if rid != held_out for s in rs]

        lookup = build_feature_lookup(same_regime_train)
        baseline = build_terrain_baseline(same_regime_train)

        prior_scores, adj_scores = [], []

        for run in range(15):
            rng = np.random.default_rng(run * 100 + 42)
            rp, ra = [], []

            for seed in test_seeds:
                grid = seed["initial_grid"]
                gt = seed["ground_truth"]
                prior = predict_feature_lookup(grid, lookup, baseline)
                rp.append(weighted_kl_score(gt, prior))

                # Use 5 detection queries
                viewports = select_regime_detection_viewports(grid, n_viewports=5)
                obs = []
                for vx, vy, vw, vh in viewports[:5]:
                    obs_grid = simulate_query_from_gt(gt, grid, vx, vy, vw, vh, rng)
                    obs.append({"vx": vx, "vy": vy, "vw": vw, "vh": vh, "grid": obs_grid})
                _, _, stats = detect_regime_from_observations(obs, grid)

                adjusted = adjust_prior_to_regime(prior, grid, stats)
                ra.append(weighted_kl_score(gt, adjusted))

            prior_scores.append(np.mean(rp))
            adj_scores.append(np.mean(ra))

        p = np.mean(prior_scores)
        a = np.mean(adj_scores)
        print(f"  {held_out[:8]} (surv={test_surv:.3f}): prior={p:.2f}  adjusted={a:.2f}  ({a-p:+.2f})")

    # ── Item 3: Per-regime ML model ──────────────────────────────────────────
    print(f"\n\n{'='*70}")
    print("ITEM 3: PER-REGIME ML MODEL vs FEATURE LOOKUP")
    print("=" * 70)

    try:
        from ml_predictor import extract_all_features, predict_from_model
        from train_model import train_lgb, prepare_data, evaluate_model, MultiClassModel

        for held_out in rounds:
            test_seeds = rounds[held_out]
            test_regime, _ = classify_round_regime(test_seeds)

            same_regime_train = [s for rid, rs in rounds.items() if rid != held_out
                                 for s in rs if classify_round_regime(rs)[0] == test_regime]
            if len(same_regime_train) < 5:
                print(f"  {held_out[:8]} ({test_regime}): too few same-regime seeds ({len(same_regime_train)}), skipping ML")
                continue

            X_train, y_train = prepare_data(same_regime_train)
            model = train_lgb(X_train, y_train)

            results = evaluate_model(model, test_seeds)
            print(f"  {held_out[:8]} ({test_regime}): ML={results['mean_score']:.2f}  "
                  f"per-seed={[f'{s:.1f}' for s in results['per_seed']]}")
    except Exception as e:
        print(f"  ML model error: {e}")


if __name__ == "__main__":
    main()

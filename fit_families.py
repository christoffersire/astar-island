#!/usr/bin/env python3
"""
Phase B: Fit simulator exemplars to each round's fingerprint.

Goal: Find macro-control settings that reproduce each round's observed
behavioral fingerprint. We don't care about "true" parameters — we care
about matching the 6 observable axes:
  1. Settlement survival rate
  2. Forest stability
  3. Forest colonized by settlements
  4. Plains expansion rate
  5. Settlement→forest conversion rate
  6. Ruin prevalence

Macro-controls (7 knobs that map to behavioral axes):
  - winter_severity: controls settlement death rate (axis 1)
  - raid_intensity: controls competitive collapse (axis 1, 6)
  - settlement_resilience: controls survival floor (axis 1)
  - expansion_pressure: controls spread onto plains/forest (axes 3, 4)
  - forest_reclaim_speed: controls forest regrowth (axes 2, 5)
  - ruin_persistence: controls ruin→empty decay (axis 6)
  - port_trade_strength: controls port survival and wealth (axis 1)
"""

import json
import time
import numpy as np
from collections import defaultdict

from local_sim import (
    monte_carlo, DEFAULT_PARAMS, run_simulation, map_to_class,
    OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN,
)
from feature_predictor import load_cache, extract_seeds, NUM_CLASSES, W, H

# ── Macro-controls → simulator parameters mapping ────────────────────────────

def macro_to_params(macro):
    """Convert 7 macro-controls to full simulator parameter dict."""
    p = dict(DEFAULT_PARAMS)

    ws = macro["winter_severity"]       # 0 = mild, 1 = harsh
    ri = macro["raid_intensity"]        # 0 = peaceful, 1 = violent
    sr = macro["settlement_resilience"] # 0 = fragile, 1 = tough
    ep = macro["expansion_pressure"]    # 0 = no expansion, 1 = aggressive
    fr = macro["forest_reclaim_speed"]  # 0 = no reclaim, 1 = fast reclaim
    rp = macro["ruin_persistence"]      # 0 = ruins vanish fast, 1 = ruins persist
    pt = macro["port_trade_strength"]   # 0 = no trade benefit, 1 = strong trade

    # Winter severity
    p["winter_food_loss_base"] = 0.3 + ws * 2.5       # 0.3 (mild) to 2.8 (harsh)
    p["winter_severity_std"] = 0.05 + ws * 0.4         # 0.05 to 0.45

    # Raid intensity
    p["raid_prob_base"] = 0.02 + ri * 0.20             # 0.02 to 0.22
    p["raid_desperation_bonus"] = 0.02 + ri * 0.25     # 0.02 to 0.27
    p["raid_loot_fraction"] = 0.05 + ri * 0.30         # 0.05 to 0.35

    # Settlement resilience (food production, initial food, collapse threshold)
    p["food_per_forest"] = 0.3 + sr * 2.0              # 0.3 to 2.3
    p["food_per_plains"] = 0.05 + sr * 0.5             # 0.05 to 0.55
    p["initial_food"] = 2.0 + sr * 8.0                 # 2.0 to 10.0
    p["collapse_threshold"] = -1.0 + (1 - sr) * 3.0    # -1.0 (tough) to 2.0 (fragile)

    # Expansion pressure
    p["expansion_prob"] = 0.01 + ep * 0.20             # 0.01 to 0.21
    p["expansion_food_threshold"] = 8.0 - ep * 6.0     # 8.0 (hard) to 2.0 (easy)
    p["expansion_range"] = 1 + int(ep * 4)             # 1 to 5

    # Forest reclaim speed
    p["reclaim_prob"] = 0.005 + fr * 0.15              # 0.005 to 0.155
    p["collapse_to_forest_prob"] = 0.05 + fr * 0.40    # 0.05 to 0.45
    p["collapse_to_plains_prob"] = 0.1 + (1 - fr) * 0.4  # higher when less forest reclaim

    # Ruin persistence
    p["ruin_decay_prob"] = 0.30 - rp * 0.28            # 0.30 (fast decay) to 0.02 (persistent)
    p["rebuild_prob"] = 0.02 + (1 - rp) * 0.15         # more rebuild when ruins don't persist

    # Port/trade strength
    p["port_wealth_threshold"] = 8.0 - pt * 6.0        # 8 (hard) to 2 (easy)
    p["trade_food_gain"] = 0.1 + pt * 1.5              # 0.1 to 1.6
    p["trade_wealth_gain"] = 0.1 + pt * 1.0            # 0.1 to 1.1
    p["rebuild_food_threshold"] = 6.0 - sr * 4.0        # depends on resilience

    # Population-scaled consumption (new mechanic)
    p["base_population"] = 5.0 + sr * 15.0              # 5 (scales fast) to 20 (scales slow)

    # Global stress (key for collapse worlds)
    p["global_stress_prob"] = max(0, (1 - sr) * ws * 0.3)  # 0 to 0.3, driven by winter+fragility
    p["global_stress_severity"] = 0.3 + ws * 0.5          # 0.3 to 0.8

    return p


# ── Fingerprint computation ──────────────────────────────────────────────────

def compute_fingerprint_from_gt(initial_grid, ground_truth):
    """Compute behavioral fingerprint from ground truth distributions."""
    grid = np.array(initial_grid)
    gt = np.array(ground_truth)

    fp = {}

    # Settlement survival
    sm = (grid == SETTLEMENT) | (grid == PORT)
    if sm.sum() > 0:
        fp["survival"] = float((gt[sm, 1] + gt[sm, 2]).mean())
        fp["settl_to_ruin"] = float(gt[sm, 3].mean())
        fp["settl_to_forest"] = float(gt[sm, 4].mean())
    else:
        fp["survival"] = 0.5
        fp["settl_to_ruin"] = 0.02
        fp["settl_to_forest"] = 0.15

    # Plains expansion
    pm = (grid == PLAINS) | (grid == EMPTY)
    if pm.sum() > 0:
        fp["expansion"] = float((gt[pm, 1] + gt[pm, 2]).mean())

    # Forest stability
    fm = grid == FOREST
    if fm.sum() > 0:
        fp["forest_stability"] = float(gt[fm, 4].mean())
        fp["forest_colonized"] = float((gt[fm, 1] + gt[fm, 2]).mean())

    # Ruin prevalence
    fp["ruin_total"] = float(gt[:, :, 3].sum() / (W * H))

    return fp


def compute_fingerprint_from_sim(initial_grid, params, n_runs=60):
    """Run simulator and compute fingerprint from Monte Carlo results."""
    grid_list = initial_grid
    grid = np.array(grid_list)
    prob = monte_carlo(grid_list, params, n_runs=n_runs)

    return compute_fingerprint_from_gt(grid_list, prob)


def fingerprint_distance(fp1, fp2):
    """Weighted distance between two fingerprints."""
    weights = {
        "survival": 3.0,       # most important axis
        "forest_stability": 2.0,
        "expansion": 2.0,
        "forest_colonized": 1.5,
        "settl_to_forest": 1.5,
        "settl_to_ruin": 1.0,
        "ruin_total": 0.5,
    }
    dist = 0.0
    for key, w in weights.items():
        v1 = fp1.get(key, 0)
        v2 = fp2.get(key, 0)
        dist += w * (v1 - v2) ** 2
    return dist


# ── Round target fingerprints (from Phase A analysis) ────────────────────────

ROUND_TARGETS = {
    "collapse": {
        "survival": 0.018,
        "settl_to_ruin": 0.004,
        "settl_to_forest": 0.297,
        "expansion": 0.002,
        "forest_stability": 0.971,
        "forest_colonized": 0.003,
        "ruin_total": 0.0005,
    },
    "survival_high_expansion": {  # R2
        "survival": 0.418,
        "settl_to_ruin": 0.034,
        "settl_to_forest": 0.168,
        "expansion": 0.205,
        "forest_stability": 0.663,
        "forest_colonized": 0.209,
        "ruin_total": 0.016,
    },
    "survival_moderate": {  # R1
        "survival": 0.425,
        "settl_to_ruin": 0.031,
        "settl_to_forest": 0.178,
        "expansion": 0.170,
        "forest_stability": 0.744,
        "forest_colonized": 0.174,
        "ruin_total": 0.011,
    },
}


# ── Fitting ──────────────────────────────────────────────────────────────────

def fit_exemplar(target_fp, initial_grids, target_name,
                 n_random=80, n_refine=60, mc_runs=40):
    """Find macro-controls whose simulator fingerprint best matches target."""
    rng = np.random.default_rng(42)

    # Use first grid for fast evaluation
    test_grid = initial_grids[0]

    best_macro = None
    best_dist = float('inf')
    best_fp = None

    start = time.time()
    print(f"\n  Fitting '{target_name}' (target: surv={target_fp['survival']:.3f}, "
          f"exp={target_fp['expansion']:.3f}, forest={target_fp['forest_stability']:.3f})")

    # Phase 1: Random search
    candidates = []
    for i in range(n_random):
        macro = {
            "winter_severity": float(rng.uniform(0, 1)),
            "raid_intensity": float(rng.uniform(0, 1)),
            "settlement_resilience": float(rng.uniform(0, 1)),
            "expansion_pressure": float(rng.uniform(0, 1)),
            "forest_reclaim_speed": float(rng.uniform(0, 1)),
            "ruin_persistence": float(rng.uniform(0, 1)),
            "port_trade_strength": float(rng.uniform(0, 1)),
        }
        params = macro_to_params(macro)
        fp = compute_fingerprint_from_sim(test_grid, params, n_runs=mc_runs)
        dist = fingerprint_distance(target_fp, fp)
        candidates.append((dist, macro, fp))

        if dist < best_dist:
            best_dist = dist
            best_macro = macro
            best_fp = fp
            print(f"    [{i+1}/{n_random}] dist={dist:.6f} surv={fp['survival']:.3f} "
                  f"exp={fp.get('expansion',0):.3f} forest={fp.get('forest_stability',0):.3f}")

    candidates.sort(key=lambda x: x[0])

    # Phase 2: Refine around top candidates
    print(f"  Refining around top 5...")
    for ref_i in range(n_refine):
        # Pick a parent from top 5
        parent_idx = ref_i % min(5, len(candidates))
        _, parent, _ = candidates[parent_idx]

        # Small mutation
        macro = {}
        for key in parent:
            delta = rng.normal(0, 0.08)
            macro[key] = float(np.clip(parent[key] + delta, 0, 1))

        params = macro_to_params(macro)
        fp = compute_fingerprint_from_sim(test_grid, params, n_runs=mc_runs)
        dist = fingerprint_distance(target_fp, fp)
        candidates.append((dist, macro, fp))

        if dist < best_dist:
            best_dist = dist
            best_macro = macro
            best_fp = fp
            print(f"    [refine {ref_i+1}] dist={dist:.6f} surv={fp['survival']:.3f} "
                  f"exp={fp.get('expansion',0):.3f} forest={fp.get('forest_stability',0):.3f}")

    candidates.sort(key=lambda x: x[0])

    # Phase 3: Validate best on more grids with more MC runs
    print(f"  Validating best on all grids with {mc_runs*2} MC runs...")
    best_macro = candidates[0][1]
    params = macro_to_params(best_macro)

    val_fps = []
    for grid in initial_grids[:3]:
        fp = compute_fingerprint_from_sim(grid, params, n_runs=mc_runs * 2)
        val_fps.append(fp)

    avg_fp = {}
    for key in val_fps[0]:
        avg_fp[key] = np.mean([fp[key] for fp in val_fps])

    final_dist = fingerprint_distance(target_fp, avg_fp)
    elapsed = time.time() - start

    print(f"\n  Result for '{target_name}' ({elapsed:.0f}s):")
    print(f"    Distance: {final_dist:.6f}")
    print(f"    {'Axis':25s} {'Target':>8s} {'Achieved':>8s} {'Error':>8s}")
    for key in ['survival', 'expansion', 'forest_stability', 'forest_colonized',
                'settl_to_forest', 'settl_to_ruin', 'ruin_total']:
        t = target_fp.get(key, 0)
        a = avg_fp.get(key, 0)
        print(f"    {key:25s} {t:8.4f} {a:8.4f} {abs(t-a):8.4f}")

    print(f"    Macro-controls:")
    for key, val in sorted(best_macro.items()):
        print(f"      {key:25s} = {val:.4f}")

    return best_macro, macro_to_params(best_macro), avg_fp, final_dist


def main():
    cache = load_cache()
    seeds = extract_seeds(cache)

    # Get initial grids from each round for validation
    rounds = defaultdict(list)
    for s in seeds:
        rounds[s["round_id"]].append(s)

    # Use grids from different rounds for fitting each target
    all_grids = [s["initial_grid"] for s in seeds]

    print("=" * 70)
    print("PHASE B: FIT SIMULATOR EXEMPLARS TO FINGERPRINT SPACE")
    print("=" * 70)

    families = {}
    for name, target in ROUND_TARGETS.items():
        macro, params, achieved_fp, dist = fit_exemplar(
            target, all_grids[:5], name,
            n_random=80, n_refine=60, mc_runs=40,
        )
        families[name] = {
            "macro": macro,
            "params": params,
            "target_fp": target,
            "achieved_fp": achieved_fp,
            "distance": dist,
        }

    # Save family bank
    # Convert params to serializable format
    bank = {}
    for name, fam in families.items():
        bank[name] = {
            "macro": fam["macro"],
            "params": {k: float(v) if isinstance(v, (int, float, np.floating)) else v
                      for k, v in fam["params"].items()},
            "target_fp": fam["target_fp"],
            "achieved_fp": fam["achieved_fp"],
            "distance": fam["distance"],
        }

    with open("family_bank.json", "w") as f:
        json.dump(bank, f, indent=2)
    print(f"\nSaved {len(bank)} families to family_bank.json")


if __name__ == "__main__":
    main()

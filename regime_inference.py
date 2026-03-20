#!/usr/bin/env python3
"""
Track B: Infer round-level regime from API query observations.

The key insight: hidden parameters are shared across all 5 seeds in a round.
A few viewport observations can reveal whether the round is:
- collapse-heavy (settlements die) vs survival-heavy
- expansion-active vs stagnant
- port/trade-friendly vs not
- forest-reclamation-heavy vs not

This module:
1. Selects which viewports to query (archetype library)
2. Extracts regime statistics from query results
3. Adjusts offline prior predictions based on inferred regime
"""

import numpy as np
from collections import defaultdict

# Terrain codes
OCEAN = 10
PLAINS = 11
EMPTY = 0
SETTLEMENT = 1
PORT = 2
RUIN = 3
FOREST = 4
MOUNTAIN = 5

W, H = 40, 40
NUM_CLASSES = 6

_DIRS8 = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]


def _neighbors8(x, y, w=W, h=H):
    for dy, dx in _DIRS8:
        nx, ny = x + dx, y + dy
        if 0 <= nx < w and 0 <= ny < h:
            yield nx, ny


# ── Archetype detection ──────────────────────────────────────────────────────

def classify_settlement_archetype(x, y, grid):
    """Classify a settlement by its local context."""
    adj_settlements = 0
    adj_forest = 0
    adj_ocean = 0
    for nx, ny in _neighbors8(x, y):
        c = grid[ny][nx]
        if c in (SETTLEMENT, PORT):
            adj_settlements += 1
        elif c == FOREST:
            adj_forest += 1
        elif c == OCEAN:
            adj_ocean += 1

    is_coastal = adj_ocean > 0
    is_port = grid[y][x] == PORT

    if adj_settlements == 0:
        if adj_forest >= 2:
            return "forest_adjacent_isolated"
        else:
            return "isolated_inland"
    elif adj_settlements >= 2:
        return "dense_cluster"
    elif is_coastal or is_port:
        return "coastal_port"
    else:
        return "sparse_inland"


def find_archetype_viewports(initial_grid):
    """Find viewport positions that cover each archetype.
    Returns list of (vx, vy, vw, vh, archetype, settlement_positions)."""
    grid = np.array(initial_grid)

    # Find all settlement/port positions and classify
    settlements_by_archetype = defaultdict(list)
    for y in range(H):
        for x in range(W):
            if grid[y, x] in (SETTLEMENT, PORT):
                arch = classify_settlement_archetype(x, y, initial_grid)
                settlements_by_archetype[arch].append((x, y))

    viewports = []

    # For each archetype, find the best 15x15 viewport covering those settlements
    for arch, positions in settlements_by_archetype.items():
        if not positions:
            continue
        # Center viewport on the centroid of this archetype's settlements
        cx = int(np.mean([p[0] for p in positions]))
        cy = int(np.mean([p[1] for p in positions]))
        vx = max(0, min(cx - 7, W - 15))
        vy = max(0, min(cy - 7, H - 15))
        vw = min(15, W - vx)
        vh = min(15, H - vy)

        # Count how many archetype settlements are in this viewport
        covered = [(x, y) for x, y in positions
                   if vx <= x < vx + vw and vy <= y < vy + vh]

        viewports.append({
            "vx": vx, "vy": vy, "vw": vw, "vh": vh,
            "archetype": arch,
            "settlement_positions": covered,
            "n_settlements": len(covered),
        })

    # Sort by number of settlements covered (most informative first)
    viewports.sort(key=lambda v: v["n_settlements"], reverse=True)
    return viewports


# ── Regime extraction from observations ──────────────────────────────────────

def extract_regime_stats(observations, initial_grid):
    """Extract regime statistics from a list of viewport observations.

    Each observation is a dict with:
        vx, vy, vw, vh: viewport bounds
        grid: observed terrain grid (list of lists)
        archetype: which archetype this viewport covers
        initial_settlements: list of (x,y) of initial settlements in viewport

    Returns dict of regime statistics with uncertainty.
    """
    grid_arr = np.array(initial_grid)

    # Track what happened to initial settlements across observations
    settlement_outcomes = []  # list of (initial_terrain, observed_terrain)
    all_observed_terrains = []

    for obs in observations:
        vx, vy = obs["vx"], obs["vy"]
        obs_grid = obs["grid"]

        for dy, row in enumerate(obs_grid):
            for dx, cell in enumerate(row):
                y, x = vy + dy, vx + dx
                if y >= H or x >= W:
                    continue
                initial = grid_arr[y, x]
                all_observed_terrains.append((initial, cell))

                if initial in (SETTLEMENT, PORT):
                    settlement_outcomes.append((initial, cell))

    # Compute regime statistics
    stats = {}

    # Settlement survival rate
    if settlement_outcomes:
        n_total = len(settlement_outcomes)
        n_survived = sum(1 for init, obs in settlement_outcomes
                        if obs in (SETTLEMENT, PORT))
        n_ruin = sum(1 for init, obs in settlement_outcomes if obs == RUIN)
        n_empty = sum(1 for init, obs in settlement_outcomes
                     if obs in (EMPTY, PLAINS, OCEAN))
        n_forest = sum(1 for init, obs in settlement_outcomes if obs == FOREST)

        stats["settlement_survival_rate"] = {
            "value": n_survived / n_total,
            "n_samples": n_total,
            "stderr": np.sqrt(n_survived/n_total * (1 - n_survived/n_total) / max(n_total, 1)),
        }
        stats["settlement_to_ruin_rate"] = {
            "value": n_ruin / n_total,
            "n_samples": n_total,
            "stderr": np.sqrt(max(n_ruin/n_total * (1 - n_ruin/n_total), 0.001) / max(n_total, 1)),
        }
        stats["settlement_to_empty_rate"] = {
            "value": n_empty / n_total,
            "n_samples": n_total,
            "stderr": np.sqrt(max(n_empty/n_total * (1 - n_empty/n_total), 0.001) / max(n_total, 1)),
        }
        stats["settlement_to_forest_rate"] = {
            "value": n_forest / n_total,
            "n_samples": n_total,
            "stderr": np.sqrt(max(n_forest/n_total * (1 - n_forest/n_total), 0.001) / max(n_total, 1)),
        }

    # Plains expansion (did new settlements appear on plains?)
    plains_obs = [(init, obs) for init, obs in all_observed_terrains
                  if init in (PLAINS, EMPTY)]
    if plains_obs:
        n_plains = len(plains_obs)
        n_new_settlements = sum(1 for init, obs in plains_obs
                               if obs in (SETTLEMENT, PORT))
        stats["plains_to_settlement_rate"] = {
            "value": n_new_settlements / n_plains,
            "n_samples": n_plains,
            "stderr": np.sqrt(max(n_new_settlements/n_plains * (1 - n_new_settlements/n_plains), 0.001) / max(n_plains, 1)),
        }

    # Forest stability
    forest_obs = [(init, obs) for init, obs in all_observed_terrains
                  if init == FOREST]
    if forest_obs:
        n_forest_total = len(forest_obs)
        n_forest_stayed = sum(1 for init, obs in forest_obs if obs == FOREST)
        stats["forest_stability"] = {
            "value": n_forest_stayed / n_forest_total,
            "n_samples": n_forest_total,
            "stderr": np.sqrt(max(n_forest_stayed/n_forest_total * (1 - n_forest_stayed/n_forest_total), 0.001) / max(n_forest_total, 1)),
        }

    return stats


# ── Historical regime baselines ──────────────────────────────────────────────

def compute_historical_baselines(cache):
    """Compute per-round regime stats from cached ground truth.
    Returns dict of stat_name -> {mean, std, per_round_values}."""
    from feature_predictor import extract_seeds

    seeds = extract_seeds(cache)
    round_ids = list(set(s["round_id"] for s in seeds))

    # For each round, compute the "true" regime stats from ground truth
    per_round_stats = defaultdict(list)

    for rid in round_ids:
        round_seeds = [s for s in seeds if s["round_id"] == rid]

        for seed in round_seeds:
            grid = np.array(seed["initial_grid"])
            gt = seed["ground_truth"]

            for y in range(H):
                for x in range(W):
                    probs = gt[y, x]
                    if grid[y, x] in (SETTLEMENT, PORT):
                        per_round_stats[f"{rid}_settl_survival"].append(probs[1] + probs[2])
                        per_round_stats[f"{rid}_settl_to_empty"].append(probs[0])
                        per_round_stats[f"{rid}_settl_to_forest"].append(probs[4])
                        per_round_stats[f"{rid}_settl_to_ruin"].append(probs[3])

                    elif grid[y, x] in (PLAINS, EMPTY):
                        per_round_stats[f"{rid}_plains_to_settl"].append(probs[1] + probs[2])

                    elif grid[y, x] == FOREST:
                        per_round_stats[f"{rid}_forest_stability"].append(probs[4])

    # Aggregate per-round means
    baselines = {}
    stat_names = ["settl_survival", "settl_to_empty", "settl_to_forest",
                  "settl_to_ruin", "plains_to_settl", "forest_stability"]

    for stat in stat_names:
        round_means = []
        for rid in round_ids:
            key = f"{rid}_{stat}"
            if key in per_round_stats:
                round_means.append(np.mean(per_round_stats[key]))

        if round_means:
            baselines[stat] = {
                "mean": np.mean(round_means),
                "std": np.std(round_means) if len(round_means) > 1 else 0.15,
                "per_round": dict(zip(round_ids, round_means)),
                "n_rounds": len(round_means),
            }

    return baselines


# ── Gated regime conditioning ────────────────────────────────────────────────

MAX_SHIFT = 0.15  # per-cell cap
MIN_CONFIDENCE_SAMPLES = 3  # minimum samples for any update
THRESHOLD_SIGMA = 0.8  # update only if outside this many sigma


def apply_regime_conditioning(pred, initial_grid, regime_stats, baselines):
    """Apply gated regime adjustments to offline prior predictions.

    Five gates:
    1. Threshold: regime stat must be outside historical mean ± threshold_sigma * std
    2. Confidence: must have enough samples and low enough stderr
    3. Per-cell cap: no shift > MAX_SHIFT
    4. Regime-sensitivity: only update cells that are regime-sensitive
    5. Validation: (checked externally via replay harness)

    Returns adjusted prediction tensor.
    """
    grid = np.array(initial_grid)
    adjusted = pred.copy()

    # Map regime stats to adjustments
    adjustments = _compute_adjustments(regime_stats, baselines, grid)

    for y in range(H):
        for x in range(W):
            terrain = grid[y, x]

            # Gate 4: only update regime-sensitive cells
            if terrain in (OCEAN, MOUNTAIN):
                continue  # static, never changes

            cell_adj = np.zeros(NUM_CLASSES)

            for adj_name, adj_info in adjustments.items():
                if not adj_info["pass_gates"]:
                    continue

                # Check if this cell is sensitive to this adjustment
                if not _is_sensitive(terrain, adj_name, x, y, grid):
                    continue

                cell_adj += adj_info["delta"]

            # Gate 3: cap per-cell shift
            cell_adj = np.clip(cell_adj, -MAX_SHIFT, MAX_SHIFT)

            if np.abs(cell_adj).sum() > 0.001:
                adjusted[y, x] += cell_adj

    # Re-normalize
    adjusted = np.maximum(adjusted, 0.01)
    adjusted /= adjusted.sum(axis=-1, keepdims=True)
    return adjusted


def _compute_adjustments(regime_stats, baselines, grid):
    """Compute per-stat adjustments with gate checks."""
    adjustments = {}

    # Settlement survival regime
    stat_key = "settlement_survival_rate"
    baseline_key = "settl_survival"
    if stat_key in regime_stats and baseline_key in baselines:
        observed = regime_stats[stat_key]["value"]
        n_samples = regime_stats[stat_key]["n_samples"]
        stderr = regime_stats[stat_key]["stderr"]
        hist_mean = baselines[baseline_key]["mean"]
        hist_std = baselines[baseline_key]["std"]

        delta_sigma = (observed - hist_mean) / max(hist_std, 0.05)

        # Gate 1: threshold
        pass_threshold = abs(delta_sigma) > THRESHOLD_SIGMA
        # Gate 2: confidence
        pass_confidence = n_samples >= MIN_CONFIDENCE_SAMPLES and stderr < 0.25

        # Scale shift by confidence (shrink toward zero when uncertain)
        confidence_scale = min(1.0, n_samples / 10.0) * max(0, 1.0 - stderr * 2)

        if observed < hist_mean:
            # Collapse-heavy: shift settlement prob down, empty/forest up
            shift_magnitude = min(abs(delta_sigma) * 0.05, MAX_SHIFT) * confidence_scale
            delta = np.array([shift_magnitude * 0.6, -shift_magnitude, 0,
                             0, shift_magnitude * 0.4, 0])
        else:
            # Survival-heavy: shift settlement prob up, empty down
            shift_magnitude = min(abs(delta_sigma) * 0.05, MAX_SHIFT) * confidence_scale
            delta = np.array([-shift_magnitude * 0.7, shift_magnitude * 0.7, 0,
                             0, 0, 0])

        adjustments["survival"] = {
            "delta": delta,
            "pass_gates": pass_threshold and pass_confidence,
            "observed": observed,
            "hist_mean": hist_mean,
            "delta_sigma": delta_sigma,
            "confidence_scale": confidence_scale,
        }

    # Forest stability regime
    stat_key = "forest_stability"
    baseline_key = "forest_stability"
    if stat_key in regime_stats and baseline_key in baselines:
        observed = regime_stats[stat_key]["value"]
        n_samples = regime_stats[stat_key]["n_samples"]
        stderr = regime_stats[stat_key]["stderr"]
        hist_mean = baselines[baseline_key]["mean"]
        hist_std = baselines[baseline_key]["std"]

        delta_sigma = (observed - hist_mean) / max(hist_std, 0.05)
        pass_threshold = abs(delta_sigma) > THRESHOLD_SIGMA
        pass_confidence = n_samples >= 10 and stderr < 0.15
        confidence_scale = min(1.0, n_samples / 30.0)

        if observed > hist_mean:
            # Forest more stable than usual
            shift_magnitude = min(abs(delta_sigma) * 0.03, MAX_SHIFT) * confidence_scale
            delta = np.array([-shift_magnitude * 0.5, -shift_magnitude * 0.3, 0,
                             0, shift_magnitude * 0.8, 0])
        else:
            delta = np.array([shift_magnitude * 0.5, shift_magnitude * 0.3, 0,
                             0, -shift_magnitude * 0.8, 0])

        adjustments["forest"] = {
            "delta": delta,
            "pass_gates": pass_threshold and pass_confidence,
            "observed": observed,
            "hist_mean": hist_mean,
            "delta_sigma": delta_sigma,
            "confidence_scale": confidence_scale,
        }

    # Plains expansion regime
    stat_key = "plains_to_settlement_rate"
    baseline_key = "plains_to_settl"
    if stat_key in regime_stats and baseline_key in baselines:
        observed = regime_stats[stat_key]["value"]
        n_samples = regime_stats[stat_key]["n_samples"]
        stderr = regime_stats[stat_key]["stderr"]
        hist_mean = baselines[baseline_key]["mean"]
        hist_std = baselines[baseline_key]["std"]

        delta_sigma = (observed - hist_mean) / max(hist_std, 0.05)
        pass_threshold = abs(delta_sigma) > THRESHOLD_SIGMA
        pass_confidence = n_samples >= 20 and stderr < 0.10
        confidence_scale = min(1.0, n_samples / 50.0)

        shift_magnitude = min(abs(delta_sigma) * 0.03, MAX_SHIFT) * confidence_scale
        if observed < hist_mean:
            delta = np.array([shift_magnitude, -shift_magnitude, 0, 0, 0, 0])
        else:
            delta = np.array([-shift_magnitude, shift_magnitude, 0, 0, 0, 0])

        adjustments["expansion"] = {
            "delta": delta,
            "pass_gates": pass_threshold and pass_confidence,
            "observed": observed,
            "hist_mean": hist_mean,
            "delta_sigma": delta_sigma,
            "confidence_scale": confidence_scale,
        }

    return adjustments


def _is_sensitive(terrain, adjustment_name, x, y, grid):
    """Gate 4: Is this cell sensitive to this type of regime adjustment?"""
    if adjustment_name == "survival":
        # Settlement survival affects: settlements, ports, and their neighbors
        if terrain in (SETTLEMENT, PORT):
            return True
        # Also plains/forest near settlements
        for nx, ny in _neighbors8(x, y):
            if grid[ny][nx] in (SETTLEMENT, PORT):
                return True
        return False

    elif adjustment_name == "forest":
        return terrain == FOREST or terrain in (PLAINS, EMPTY)

    elif adjustment_name == "expansion":
        return terrain in (PLAINS, EMPTY)

    return False

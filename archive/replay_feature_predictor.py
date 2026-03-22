#!/usr/bin/env python3
"""
Replay-powered feature predictor — learns per-cell transition probabilities
from harvested replay data, conditioned on regime.

Key improvement over feature_predictor.py:
- Uses replay data (100-500 runs per seed) instead of sparse ground truth cache
- Each replay run contributes individual cell outcomes (not averaged distributions)
- This gives us ~1750+ cell-level data points per regime per feature bin
- Regime conditioning: separate lookup tables for collapse vs survival vs high-expansion

Features per cell:
- terrain type (settlement, port, forest, plains, ocean, mountain, etc.)
- adjacent settlement count (binned: 0, 1, 2, 3+)
- adjacent forest count (binned: 0, 1, 2, 3, 4+)
- coastal flag (any adjacent ocean)
- adjacent mountain count (binned: 0, 1, 2+)
- settlement cluster size (binned: 1, 2-3, 4+)
"""

import json
import os
import numpy as np
from collections import defaultdict
from glob import glob

NUM_CLASSES = 6
MIN_PROB = 0.01
W, H = 40, 40

# Terrain codes
OCEAN = 10
PLAINS = 11
EMPTY = 0
SETTLEMENT = 1
PORT = 2
RUIN = 3
FOREST = 4
MOUNTAIN = 5

_DIRS8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def map_to_class(v):
    if v in (EMPTY, OCEAN, PLAINS):
        return 0
    return {SETTLEMENT: 1, PORT: 2, RUIN: 3, FOREST: 4, MOUNTAIN: 5}.get(v, 0)


def _neighbors(x, y, w=W, h=H):
    for dy, dx in _DIRS8:
        nx, ny = x + dx, y + dy
        if 0 <= nx < w and 0 <= ny < h:
            yield nx, ny


def normalize_pred(pred):
    pred = np.maximum(pred, MIN_PROB)
    pred /= pred.sum(axis=-1, keepdims=True)
    return pred


# ── Feature extraction ──────────────────────────────────────────────────────

def extract_cell_features(x, y, grid):
    """Extract features for a single cell from the initial grid."""
    terrain = grid[y][x]

    adj_settlement = 0
    adj_forest = 0
    adj_ocean = 0
    adj_mountain = 0
    adj_plains = 0

    for nx, ny in _neighbors(x, y):
        c = grid[ny][nx]
        if c in (SETTLEMENT, PORT):
            adj_settlement += 1
        elif c == FOREST:
            adj_forest += 1
        elif c == OCEAN:
            adj_ocean += 1
        elif c == MOUNTAIN:
            adj_mountain += 1
        elif c in (PLAINS, EMPTY):
            adj_plains += 1

    coastal = 1 if adj_ocean > 0 else 0
    adj_mountain_bin = min(adj_mountain, 2)  # 0, 1, 2+
    adj_settlement_bin = min(adj_settlement, 3)  # 0, 1, 2, 3+
    adj_forest_bin = min(adj_forest, 4)  # 0, 1, 2, 3, 4+

    return (terrain, adj_settlement_bin, adj_forest_bin, coastal, adj_mountain_bin)


def extract_cell_features_simple(x, y, grid):
    """Simpler feature set for fallback when full features are too sparse."""
    terrain = grid[y][x]

    adj_settlement = 0
    adj_forest = 0
    adj_ocean = 0

    for nx, ny in _neighbors(x, y):
        c = grid[ny][nx]
        if c in (SETTLEMENT, PORT):
            adj_settlement += 1
        elif c == FOREST:
            adj_forest += 1
        elif c == OCEAN:
            adj_ocean += 1

    coastal = 1 if adj_ocean > 0 else 0
    adj_settlement_bin = min(adj_settlement, 3)
    adj_forest_bin = min(adj_forest, 4)

    return (terrain, adj_settlement_bin, adj_forest_bin, coastal)


# ── Regime classification from replays ──────────────────────────────────────

def classify_regime_from_replays(initial_grid, replay_runs):
    """Classify regime from replay data for a single seed.
    Returns (regime_label, survival_rate, expansion_rate)."""
    grid = initial_grid

    # Find initial settlement positions
    initial_positions = set()
    for y in range(H):
        for x in range(W):
            if grid[y][x] in (SETTLEMENT, PORT):
                initial_positions.add((x, y))

    n_initial = len(initial_positions)
    if n_initial == 0:
        return "empty", 0.0, 0.0

    survival_rates = []
    expansion_counts = []

    for run in replay_runs:
        final_frame = run["frames"][-1]
        final_grid = final_frame["grid"]

        n_survived = 0
        n_new = 0
        for y in range(H):
            for x in range(W):
                cls = map_to_class(final_grid[y][x])
                if cls in (1, 2):  # settlement or port
                    if (x, y) in initial_positions:
                        n_survived += 1
                    else:
                        n_new += 1

        survival_rates.append(n_survived / n_initial)
        expansion_counts.append(n_new)

    avg_survival = np.mean(survival_rates)
    avg_expansion = np.mean(expansion_counts)

    if avg_survival < 0.10:
        regime = "collapse"
    elif avg_expansion > n_initial * 0.5:
        regime = "high_expansion"
    else:
        regime = "survival"

    return regime, avg_survival, avg_expansion


# ── Build lookup from replays ───────────────────────────────────────────────

def load_replays_for_seed(replay_dir):
    """Load all replay JSON files from a seed directory."""
    runs = []
    for path in sorted(glob(os.path.join(replay_dir, "run_*.json"))):
        with open(path) as f:
            runs.append(json.load(f))
    return runs


def build_replay_lookup(replay_root="data/replays", ground_truth_cache_path="data/ground_truth_cache.json"):
    """Build regime-conditioned feature lookup tables from replay data.

    Returns dict with:
    - regime_lookups: {regime: {feature_key: probability_distribution}}
    - regime_baselines: {regime: {terrain_code: probability_distribution}}
    - fallback_lookup, fallback_baseline: trained on all data
    - regime_stats: per-seed regime classifications
    """
    # Load ground truth cache to get initial grids (replays also have them in frame 0)
    all_counts = defaultdict(lambda: np.zeros(NUM_CLASSES))
    all_terrain_counts = defaultdict(lambda: np.zeros(NUM_CLASSES))
    all_feature_n = defaultdict(int)
    all_terrain_n = defaultdict(int)

    regime_counts = defaultdict(lambda: defaultdict(lambda: np.zeros(NUM_CLASSES)))
    regime_terrain_counts = defaultdict(lambda: defaultdict(lambda: np.zeros(NUM_CLASSES)))
    regime_feature_n = defaultdict(lambda: defaultdict(int))
    regime_terrain_n = defaultdict(lambda: defaultdict(int))

    regime_stats = []
    total_runs = 0

    for round_dir in sorted(glob(os.path.join(replay_root, "*"))):
        if not os.path.isdir(round_dir):
            continue
        round_prefix = os.path.basename(round_dir)

        for seed_dir in sorted(glob(os.path.join(round_dir, "seed_*"))):
            seed_idx = int(os.path.basename(seed_dir).split("_")[1])
            runs = load_replays_for_seed(seed_dir)
            if not runs:
                continue

            initial_grid = runs[0]["frames"][0]["grid"]
            regime, survival, expansion = classify_regime_from_replays(initial_grid, runs)

            regime_stats.append({
                "round": round_prefix,
                "seed": seed_idx,
                "regime": regime,
                "survival": round(survival, 3),
                "expansion": round(expansion, 1),
                "n_runs": len(runs),
            })

            # Process each replay run
            for run in runs:
                final_grid = run["frames"][-1]["grid"]

                for y in range(H):
                    for x in range(W):
                        cls = map_to_class(final_grid[y][x])
                        feature_key = extract_cell_features(x, y, initial_grid)
                        terrain = initial_grid[y][x]

                        # Global accumulators
                        all_counts[feature_key][cls] += 1
                        all_feature_n[feature_key] += 1
                        all_terrain_counts[terrain][cls] += 1
                        all_terrain_n[terrain] += 1

                        # Per-regime accumulators
                        regime_counts[regime][feature_key][cls] += 1
                        regime_feature_n[regime][feature_key] += 1
                        regime_terrain_counts[regime][terrain][cls] += 1
                        regime_terrain_n[regime][terrain] += 1

                total_runs += 1

    # Convert counts to probability distributions
    def counts_to_lookup(counts_dict, n_dict):
        lookup = {}
        for key in counts_dict:
            if n_dict[key] > 0:
                dist = counts_dict[key] / n_dict[key]
                lookup[key] = dist
        return lookup

    # Build per-regime lookups
    regime_lookups = {}
    regime_baselines = {}
    for regime in regime_counts:
        regime_lookups[regime] = counts_to_lookup(
            regime_counts[regime], regime_feature_n[regime]
        )
        regime_baselines[regime] = counts_to_lookup(
            regime_terrain_counts[regime], regime_terrain_n[regime]
        )

    fallback_lookup = counts_to_lookup(all_counts, all_feature_n)
    fallback_baseline = counts_to_lookup(all_terrain_counts, all_terrain_n)

    print(f"Built replay lookup from {total_runs} runs across {len(regime_stats)} seeds")
    for regime in sorted(regime_lookups.keys()):
        n_keys = len(regime_lookups[regime])
        n_seeds = sum(1 for s in regime_stats if s["regime"] == regime)
        print(f"  {regime}: {n_keys} feature keys, {n_seeds} seeds")
    print(f"  fallback: {len(fallback_lookup)} feature keys")

    return {
        "regime_lookups": regime_lookups,
        "regime_baselines": regime_baselines,
        "fallback_lookup": fallback_lookup,
        "fallback_baseline": fallback_baseline,
        "regime_stats": regime_stats,
    }


# ── Prediction ──────────────────────────────────────────────────────────────

def predict_from_replay_lookup(initial_grid, lookup, baseline):
    """Predict using feature lookup with hierarchical fallback."""
    grid = initial_grid
    pred = np.zeros((H, W, NUM_CLASSES))

    for y in range(H):
        for x in range(W):
            key = extract_cell_features(x, y, grid)

            if key in lookup:
                pred[y, x] = lookup[key]
            else:
                # Fallback 1: drop mountain adjacency
                terrain, adj_s, adj_f, coastal, adj_m = key
                fb1 = (terrain, adj_s, adj_f, coastal, 0)
                if fb1 in lookup:
                    pred[y, x] = lookup[fb1]
                else:
                    # Fallback 2: drop coastal
                    fb2 = (terrain, adj_s, adj_f, 0, 0)
                    if fb2 in lookup:
                        pred[y, x] = lookup[fb2]
                    else:
                        # Fallback 3: drop forest adjacency
                        fb3 = (terrain, adj_s, 0, 0, 0)
                        if fb3 in lookup:
                            pred[y, x] = lookup[fb3]
                        else:
                            # Fallback 4: terrain baseline
                            t = grid[y][x]
                            if t in baseline:
                                pred[y, x] = baseline[t]
                            else:
                                pred[y, x] = 1.0 / NUM_CLASSES

    return normalize_pred(pred)


def predict_with_regime(initial_grid, model, regime, confidence):
    """Predict using regime-conditioned model with confidence-based blending."""
    regime_lookups = model["regime_lookups"]
    regime_baselines = model["regime_baselines"]

    if regime in regime_lookups and confidence >= 0.5:
        # High confidence: use regime-specific lookup
        pred = predict_from_replay_lookup(
            initial_grid, regime_lookups[regime], regime_baselines[regime]
        )
    elif regime in regime_lookups and confidence >= 0.2:
        # Medium confidence: blend regime-specific with fallback
        regime_pred = predict_from_replay_lookup(
            initial_grid, regime_lookups[regime], regime_baselines[regime]
        )
        fallback_pred = predict_from_replay_lookup(
            initial_grid, model["fallback_lookup"], model["fallback_baseline"]
        )
        pred = confidence * regime_pred + (1 - confidence) * fallback_pred
        pred = normalize_pred(pred)
    else:
        # Low confidence: use fallback
        pred = predict_from_replay_lookup(
            initial_grid, model["fallback_lookup"], model["fallback_baseline"]
        )

    return pred


# ── Scoring ─────────────────────────────────────────────────────────────────

def entropy(p):
    p_safe = np.maximum(p, 1e-10)
    return -np.sum(p_safe * np.log(p_safe), axis=-1)


def kl_divergence(p, q):
    p_safe = np.maximum(p, 1e-10)
    q_safe = np.maximum(q, 1e-10)
    return np.sum(p_safe * np.log(p_safe / q_safe), axis=-1)


def weighted_kl_score(ground_truth, prediction):
    kl = kl_divergence(ground_truth, prediction)
    ent = entropy(ground_truth)
    mask = ent > 0.01
    if mask.sum() == 0:
        return 100.0
    weighted_kl = np.average(kl[mask], weights=ent[mask])
    return max(0, min(100, 100 * np.exp(-3 * weighted_kl)))


# ── Evaluation ──────────────────────────────────────────────────────────────

def evaluate_leave_one_round_out(replay_root="data/replays",
                                  ground_truth_cache_path="data/ground_truth_cache.json"):
    """Leave-one-round-out cross-validation using replay data."""
    # Load ground truth for scoring
    with open(ground_truth_cache_path) as f:
        cache = json.load(f)

    gt_by_key = {}
    for rnd in cache["rounds"]:
        for seed in rnd["seeds"]:
            if seed.get("ground_truth") is None:
                continue
            key = (rnd["round_id"][:8], seed["seed_index"])
            gt_by_key[key] = np.array(seed["ground_truth"])

    # Discover all round prefixes
    round_prefixes = sorted([
        os.path.basename(d) for d in glob(os.path.join(replay_root, "*"))
        if os.path.isdir(d)
    ])

    print(f"Found {len(round_prefixes)} rounds in replay data")
    print(f"Ground truth available for: {len(gt_by_key)} seeds")
    print()

    all_scores = []

    for held_out in round_prefixes:
        # Check if we have ground truth for this round
        has_gt = any(k[0] == held_out for k in gt_by_key)
        if not has_gt:
            print(f"  Skipping {held_out} — no ground truth available")
            continue

        print(f"  Held out: {held_out}")

        # Build model from all OTHER rounds
        train_counts = defaultdict(lambda: np.zeros(NUM_CLASSES))
        train_terrain_counts = defaultdict(lambda: np.zeros(NUM_CLASSES))
        train_feature_n = defaultdict(int)
        train_terrain_n = defaultdict(int)

        regime_counts = defaultdict(lambda: defaultdict(lambda: np.zeros(NUM_CLASSES)))
        regime_terrain_counts = defaultdict(lambda: defaultdict(lambda: np.zeros(NUM_CLASSES)))
        regime_feature_n = defaultdict(lambda: defaultdict(int))
        regime_terrain_n = defaultdict(lambda: defaultdict(int))

        # Also detect regime for the held-out round
        held_out_regimes = {}

        for round_dir in sorted(glob(os.path.join(replay_root, "*"))):
            if not os.path.isdir(round_dir):
                continue
            round_prefix = os.path.basename(round_dir)

            for seed_dir in sorted(glob(os.path.join(round_dir, "seed_*"))):
                seed_idx = int(os.path.basename(seed_dir).split("_")[1])
                runs = load_replays_for_seed(seed_dir)
                if not runs:
                    continue

                initial_grid = runs[0]["frames"][0]["grid"]
                regime, survival, expansion = classify_regime_from_replays(initial_grid, runs)

                if round_prefix == held_out:
                    held_out_regimes[seed_idx] = (regime, survival)
                    continue  # Don't train on held-out data

                for run in runs:
                    final_grid = run["frames"][-1]["grid"]
                    for y in range(H):
                        for x in range(W):
                            cls = map_to_class(final_grid[y][x])
                            feature_key = extract_cell_features(x, y, initial_grid)
                            terrain = initial_grid[y][x]

                            train_counts[feature_key][cls] += 1
                            train_feature_n[feature_key] += 1
                            train_terrain_counts[terrain][cls] += 1
                            train_terrain_n[terrain] += 1

                            regime_counts[regime][feature_key][cls] += 1
                            regime_feature_n[regime][feature_key] += 1
                            regime_terrain_counts[regime][terrain][cls] += 1
                            regime_terrain_n[regime][terrain] += 1

        # Build lookups
        def counts_to_lookup(counts_dict, n_dict):
            lookup = {}
            for key in counts_dict:
                if n_dict[key] > 0:
                    lookup[key] = counts_dict[key] / n_dict[key]
            return lookup

        model = {
            "regime_lookups": {},
            "regime_baselines": {},
            "fallback_lookup": counts_to_lookup(train_counts, train_feature_n),
            "fallback_baseline": counts_to_lookup(train_terrain_counts, train_terrain_n),
        }
        for regime in regime_counts:
            model["regime_lookups"][regime] = counts_to_lookup(
                regime_counts[regime], regime_feature_n[regime]
            )
            model["regime_baselines"][regime] = counts_to_lookup(
                regime_terrain_counts[regime], regime_terrain_n[regime]
            )

        # Score held-out seeds
        seed_scores = []
        for seed_idx in range(5):
            key = (held_out, seed_idx)
            if key not in gt_by_key:
                continue

            gt = gt_by_key[key]
            # Get initial grid from replay
            seed_dir = os.path.join(replay_root, held_out, f"seed_{seed_idx}")
            runs = load_replays_for_seed(seed_dir)
            if not runs:
                continue
            initial_grid = runs[0]["frames"][0]["grid"]

            regime, survival = held_out_regimes.get(seed_idx, ("survival", 0.4))

            # Predict with regime
            pred = predict_with_regime(initial_grid, model, regime, confidence=0.8)
            score = weighted_kl_score(gt, pred)
            seed_scores.append(score)

            # Also score without regime (fallback only)
            pred_fallback = predict_from_replay_lookup(
                initial_grid, model["fallback_lookup"], model["fallback_baseline"]
            )
            score_fallback = weighted_kl_score(gt, pred_fallback)

            print(f"    seed {seed_idx}: regime={regime} surv={survival:.3f} "
                  f"| regime_score={score:.2f} fallback={score_fallback:.2f}")

        if seed_scores:
            avg = np.mean(seed_scores)
            all_scores.append(avg)
            print(f"    Round avg: {avg:.2f}")
        print()

    if all_scores:
        print(f"Overall avg: {np.mean(all_scores):.2f}")


# ── Serialization ───────────────────────────────────────────────────────────

def save_model(model, path="data/replay_model.json"):
    """Save the model to JSON for use by the solver."""
    serializable = {
        "regime_stats": model["regime_stats"],
    }

    def lookup_to_json(lookup):
        return {str(k): v.tolist() for k, v in lookup.items()}

    serializable["fallback_lookup"] = lookup_to_json(model["fallback_lookup"])
    serializable["fallback_baseline"] = lookup_to_json(model["fallback_baseline"])
    serializable["regime_lookups"] = {
        regime: lookup_to_json(lk)
        for regime, lk in model["regime_lookups"].items()
    }
    serializable["regime_baselines"] = {
        regime: lookup_to_json(lk)
        for regime, lk in model["regime_baselines"].items()
    }

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(serializable, f)
    size_mb = os.path.getsize(path) / 1024 / 1024
    print(f"Model saved to {path} ({size_mb:.1f} MB)")


def load_model(path="data/replay_model.json"):
    """Load a saved model from JSON."""
    with open(path) as f:
        data = json.load(f)

    def json_to_lookup(d):
        return {eval(k): np.array(v) for k, v in d.items()}

    model = {
        "regime_stats": data["regime_stats"],
        "fallback_lookup": json_to_lookup(data["fallback_lookup"]),
        "fallback_baseline": json_to_lookup(data["fallback_baseline"]),
        "regime_lookups": {
            regime: json_to_lookup(lk)
            for regime, lk in data["regime_lookups"].items()
        },
        "regime_baselines": {
            regime: json_to_lookup(lk)
            for regime, lk in data["regime_baselines"].items()
        },
    }
    return model


# ── Main ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "eval":
        print("=" * 60)
        print("REPLAY FEATURE PREDICTOR — Leave-One-Round-Out Evaluation")
        print("=" * 60)
        print()
        evaluate_leave_one_round_out()
    elif len(sys.argv) > 1 and sys.argv[1] == "build":
        print("=" * 60)
        print("REPLAY FEATURE PREDICTOR — Building Model")
        print("=" * 60)
        print()
        model = build_replay_lookup()
        save_model(model)
        print("\nRegime stats:")
        for s in model["regime_stats"]:
            print(f"  {s['round']}/seed_{s['seed']}: {s['regime']} "
                  f"surv={s['survival']:.3f} exp={s['expansion']:.1f} "
                  f"({s['n_runs']} runs)")
    else:
        print("Usage:")
        print("  python replay_feature_predictor.py build   — build and save model")
        print("  python replay_feature_predictor.py eval    — leave-one-round-out evaluation")

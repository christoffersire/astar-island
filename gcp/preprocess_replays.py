#!/usr/bin/env python3
"""
Preprocess replay JSON files into compact numpy arrays for fast loading.

Produces three outputs per round:
  A) transitions.npz      — Markov transition count matrices grouped by context key
  B) seed_{N}_year50.npy   — Year-50 terrain class grids (pseudo ground truths)
  C) parameters.json       — Settlement survival_rate and wealth_port per replay

Usage:
    # Single round:
    python gcp/preprocess_replays.py --round-id <uuid>

    # All rounds:
    python gcp/preprocess_replays.py --all

    # Parallel workers within a round:
    python gcp/preprocess_replays.py --all --n-workers 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

# ---------------------------------------------------------------------------
# Add project root to sys.path so we can import core/components
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from core.types import (
    OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN,
    W, H, NUM_CLASSES, TERRAIN_TO_CLASS, DIRS8,
)


# ---------------------------------------------------------------------------
# Context key functions — must match exactly what MarkovPredictor and
# feature_lookup use, so we compute BOTH context key types from one pass.
# ---------------------------------------------------------------------------

def _cell_context_markov(grid, x, y):
    """Compute Markov context key for a cell (matches markov_predictor._cell_context).

    Returns None for static cells (OCEAN, MOUNTAIN).
    Key: (terrain_class, settlement_bucket, forest_bucket, is_coastal)
    where terrain_class = TERRAIN_TO_CLASS[terrain], forest_bucket capped at 3.
    """
    terrain = grid[y][x]
    if terrain in (OCEAN, MOUNTAIN):
        return None

    n_settl = 0
    n_forest = 0
    n_ocean = 0
    for dy, dx in DIRS8:
        nx, ny = x + dx, y + dy
        if 0 <= nx < W and 0 <= ny < H:
            nb = grid[ny][nx]
            if nb in (SETTLEMENT, PORT):
                n_settl += 1
            elif nb == FOREST:
                n_forest += 1
            elif nb == OCEAN:
                n_ocean += 1

    terrain_cls = TERRAIN_TO_CLASS.get(terrain, 0)
    is_coastal = int(n_ocean > 0)
    settl_bucket = min(n_settl, 3)    # 0, 1, 2, 3+
    forest_bucket = min(n_forest, 3)  # 0, 1, 2, 3+

    return (terrain_cls, settl_bucket, forest_bucket, is_coastal)


# ---------------------------------------------------------------------------
# A) Transition matrix extraction
# ---------------------------------------------------------------------------

def extract_transitions_from_replay(replay):
    """Extract per-cell Markov transitions from one replay.

    Returns:
        transition_counts: dict { context_key: (6, 6) ndarray of counts }
        direct_counts: dict { context_key: (6,) ndarray of year-50 class counts }
    """
    frames = replay["frames"]
    if len(frames) < 2:
        return {}, {}

    initial_grid = frames[0]["grid"]
    transition_counts = defaultdict(lambda: np.zeros((NUM_CLASSES, NUM_CLASSES)))
    direct_counts = defaultdict(lambda: np.zeros(NUM_CLASSES))

    # Precompute context keys for all cells (based on initial grid)
    ctx_grid = [[None] * W for _ in range(H)]
    for y in range(H):
        for x in range(W):
            ctx_grid[y][x] = _cell_context_markov(initial_grid, x, y)

    # Extract transitions from consecutive frame pairs
    for t in range(len(frames) - 1):
        grid_t = frames[t]["grid"]
        grid_t1 = frames[t + 1]["grid"]
        for y in range(H):
            row_t = grid_t[y]
            row_t1 = grid_t1[y]
            for x in range(W):
                ctx = ctx_grid[y][x]
                if ctx is None:
                    continue
                cls_t = TERRAIN_TO_CLASS.get(row_t[x], 0)
                cls_t1 = TERRAIN_TO_CLASS.get(row_t1[x], 0)
                transition_counts[ctx][cls_t, cls_t1] += 1

    # Direct year-0 -> year-50 counts
    grid_50 = frames[-1]["grid"]
    for y in range(H):
        row_50 = grid_50[y]
        for x in range(W):
            ctx = ctx_grid[y][x]
            if ctx is None:
                continue
            cls_50 = TERRAIN_TO_CLASS.get(row_50[x], 0)
            direct_counts[ctx][cls_50] += 1

    # Convert defaultdicts to regular dicts
    return dict(transition_counts), dict(direct_counts)


# ---------------------------------------------------------------------------
# B) Year-50 pseudo ground truth extraction
# ---------------------------------------------------------------------------

def extract_year50_grid(replay):
    """Extract year-50 terrain class grid from replay.

    Returns:
        (40, 40) ndarray of class indices [0..5]
    """
    frames = replay["frames"]
    grid_50 = frames[-1]["grid"]
    result = np.zeros((H, W), dtype=np.int8)
    for y in range(H):
        row = grid_50[y]
        for x in range(W):
            result[y, x] = TERRAIN_TO_CLASS.get(row[x], 0)
    return result


# ---------------------------------------------------------------------------
# C) Settlement parameter extraction
# ---------------------------------------------------------------------------

def extract_parameters_from_replay(replay):
    """Extract settlement survival_rate and wealth_port from one replay.

    Returns:
        dict with keys: survival_rate, wealth_port (float or None)
    """
    frames = replay["frames"]
    if len(frames) < 2:
        return {"survival_rate": None, "wealth_port": None}

    initial_settlements = frames[0]["settlements"]
    if not initial_settlements:
        return {"survival_rate": None, "wealth_port": None}

    # Build per-settlement trajectories (inlined from parameter_extractor.py)
    trajectories = []
    for s in initial_settlements:
        traj = {
            "x": s["x"], "y": s["y"],
            "population": [], "food": [], "wealth": [],
            "defense": [], "alive": [], "has_port": [],
        }
        trajectories.append(traj)

    for frame in frames:
        frame_settl = {(s["x"], s["y"]): s for s in frame["settlements"]}
        for traj in trajectories:
            key = (traj["x"], traj["y"])
            if key in frame_settl:
                s = frame_settl[key]
                traj["population"].append(s["population"])
                traj["food"].append(s["food"])
                traj["wealth"].append(s["wealth"])
                traj["defense"].append(s["defense"])
                traj["alive"].append(s["alive"])
                traj["has_port"].append(s["has_port"])
            else:
                traj["population"].append(0)
                traj["food"].append(0)
                traj["wealth"].append(0)
                traj["defense"].append(0)
                traj["alive"].append(False)
                traj["has_port"].append(False)

    # Survival rate: fraction alive at last frame
    n_alive = sum(1 for t in trajectories if t["alive"][-1])
    survival_rate = n_alive / len(trajectories)

    # Wealth at port settlements
    wealth_ports = []
    for t in trajectories:
        if t["has_port"] and len(t["has_port"]) > 0 and t["has_port"][0]:
            w0 = t["wealth"][0]
            w_final = t["wealth"][-1]
            n_years = len(t["wealth"]) - 1
            if n_years > 0:
                wealth_ports.append((w_final - w0) / n_years)

    wealth_port = float(np.mean(wealth_ports)) if wealth_ports else None

    return {"survival_rate": survival_rate, "wealth_port": wealth_port}


# ---------------------------------------------------------------------------
# Per-seed worker: process all replays for one seed directory
# ---------------------------------------------------------------------------

def process_seed(seed_path, max_replays=None):
    """Process all replay files in one seed directory.

    Args:
        seed_path: Path to seed_N directory containing replay_*.json files.
        max_replays: Maximum number of replays to process (None = all).

    Returns:
        dict with keys:
            transitions: dict { ctx_key: (6,6) ndarray }
            direct_counts: dict { ctx_key: (6,) ndarray }
            year50_grids: list of (40,40) ndarray
            parameters: list of dicts with survival_rate, wealth_port
            n_replays: int
            n_errors: int
    """
    replay_files = sorted(f for f in os.listdir(seed_path) if f.endswith(".json"))
    if max_replays is not None:
        replay_files = replay_files[:max_replays]

    all_transitions = defaultdict(lambda: np.zeros((NUM_CLASSES, NUM_CLASSES)))
    all_direct_counts = defaultdict(lambda: np.zeros(NUM_CLASSES))
    year50_grids = []
    parameters = []
    n_errors = 0

    for fname in replay_files:
        fpath = os.path.join(seed_path, fname)
        try:
            with open(fpath) as f:
                replay = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            print(f"  [WARN] Skipping corrupt file {fpath}: {e}", flush=True)
            n_errors += 1
            continue

        if not replay.get("frames") or len(replay["frames"]) < 2:
            print(f"  [WARN] Skipping incomplete replay {fpath}: "
                  f"{len(replay.get('frames', []))} frames", flush=True)
            n_errors += 1
            continue

        # A) Transitions
        trans, direct = extract_transitions_from_replay(replay)
        for ctx, counts in trans.items():
            all_transitions[ctx] += counts
        for ctx, counts in direct.items():
            all_direct_counts[ctx] += counts

        # B) Year-50 grid
        year50_grids.append(extract_year50_grid(replay))

        # C) Parameters
        params = extract_parameters_from_replay(replay)
        parameters.append(params)

    return {
        "transitions": dict(all_transitions),
        "direct_counts": dict(all_direct_counts),
        "year50_grids": year50_grids,
        "parameters": parameters,
        "n_replays": len(replay_files) - n_errors,
        "n_errors": n_errors,
    }


# ---------------------------------------------------------------------------
# Per-round processing
# ---------------------------------------------------------------------------

def _ctx_key_to_str(ctx):
    """Convert context tuple to string for npz key storage."""
    return "_".join(str(v) for v in ctx)


def _str_to_ctx_key(s):
    """Convert string back to context tuple."""
    return tuple(int(v) for v in s.split("_"))


def process_round(round_id, replay_dir, output_dir, n_workers=1, max_replays=None):
    """Process all seeds for one round and save preprocessed output.

    Args:
        round_id: UUID string identifying the round.
        replay_dir: Base replay directory (contains round subdirs).
        output_dir: Base output directory for preprocessed data.
        n_workers: Number of parallel workers for processing seeds.
        max_replays: Max replays per seed (None = all).
    """
    round_path = os.path.join(replay_dir, round_id)
    if not os.path.isdir(round_path):
        print(f"[SKIP] Round dir not found: {round_path}", flush=True)
        return

    out_path = os.path.join(output_dir, round_id)
    os.makedirs(out_path, exist_ok=True)

    seed_dirs = sorted(
        d for d in os.listdir(round_path)
        if d.startswith("seed_") and os.path.isdir(os.path.join(round_path, d))
    )
    if not seed_dirs:
        print(f"[SKIP] No seed dirs in {round_path}", flush=True)
        return

    print(f"[ROUND] {round_id}: {len(seed_dirs)} seeds", flush=True)
    t0 = time.time()

    # Aggregate across all seeds
    round_transitions = defaultdict(lambda: np.zeros((NUM_CLASSES, NUM_CLASSES)))
    round_direct_counts = defaultdict(lambda: np.zeros(NUM_CLASSES))
    all_parameters = []
    total_replays = 0
    total_errors = 0

    # Process seeds — use multiprocessing if n_workers > 1
    seed_args = [
        (os.path.join(round_path, sd), max_replays)
        for sd in seed_dirs
    ]

    if n_workers > 1 and len(seed_dirs) > 1:
        with ProcessPoolExecutor(max_workers=min(n_workers, len(seed_dirs))) as pool:
            futures = {
                pool.submit(process_seed, sp, mr): sd
                for (sp, mr), sd in zip(seed_args, seed_dirs)
            }
            for future in as_completed(futures):
                sd = futures[future]
                try:
                    result = future.result()
                except Exception as e:
                    print(f"  [ERROR] Seed {sd} failed: {e}", flush=True)
                    traceback.print_exc()
                    continue
                _merge_seed_result(
                    result, sd, out_path,
                    round_transitions, round_direct_counts,
                    all_parameters,
                )
                total_replays += result["n_replays"]
                total_errors += result["n_errors"]
                print(f"  [SEED] {sd}: {result['n_replays']} replays, "
                      f"{result['n_errors']} errors", flush=True)
    else:
        for (sp, mr), sd in zip(seed_args, seed_dirs):
            try:
                result = process_seed(sp, mr)
            except Exception as e:
                print(f"  [ERROR] Seed {sd} failed: {e}", flush=True)
                traceback.print_exc()
                continue
            _merge_seed_result(
                result, sd, out_path,
                round_transitions, round_direct_counts,
                all_parameters,
            )
            total_replays += result["n_replays"]
            total_errors += result["n_errors"]
            print(f"  [SEED] {sd}: {result['n_replays']} replays, "
                  f"{result['n_errors']} errors", flush=True)

    # Save A) transition matrices as npz
    _save_transitions(round_transitions, round_direct_counts, out_path)

    # Save E) transitions_by_regime — regime-conditioned transition matrices
    _save_transitions_by_regime(
        round_id, replay_dir, out_path, all_parameters, n_workers, max_replays
    )

    # Save C) parameters as JSON
    _save_parameters(all_parameters, out_path)

    elapsed = time.time() - t0
    print(f"[DONE] {round_id}: {total_replays} replays processed in {elapsed:.1f}s "
          f"({total_errors} errors)", flush=True)


def _merge_seed_result(result, seed_name, out_path,
                       round_transitions, round_direct_counts,
                       all_parameters):
    """Merge one seed's results into round-level aggregates and save per-seed files."""
    # Merge transitions
    for ctx, counts in result["transitions"].items():
        round_transitions[ctx] += counts
    for ctx, counts in result["direct_counts"].items():
        round_direct_counts[ctx] += counts

    # Save B) year-50 grids per seed
    if result["year50_grids"]:
        year50_stack = np.stack(result["year50_grids"], axis=0)  # (n_replays, 40, 40)
        npy_path = os.path.join(out_path, f"{seed_name}_year50.npy")
        np.save(npy_path, year50_stack)

        # Save D) avg_gt — averaged pseudo ground truth distribution
        n_replays = year50_stack.shape[0]
        avg_gt = np.zeros((H, W, NUM_CLASSES), dtype=np.float32)
        for cls in range(NUM_CLASSES):
            avg_gt[:, :, cls] = (year50_stack == cls).mean(axis=0)
        avg_gt_path = os.path.join(out_path, f"avg_gt_{seed_name}.npy")
        np.save(avg_gt_path, avg_gt)

    # Collect parameters
    all_parameters.extend(result["parameters"])


def _save_transitions(transitions, direct_counts, out_path):
    """Save transition and direct count matrices to npz.

    File format:
        transitions.npz contains:
          - trans_{terrain}_{settl}_{forest}_{coastal}: (6, 6) float64 array
          - direct_{terrain}_{settl}_{forest}_{coastal}: (6,) float64 array
          - _context_keys_json: 1D uint8 array encoding JSON list of context key tuples
    """
    npz_data = {}
    context_keys = []

    for ctx, counts in sorted(transitions.items()):
        key_str = _ctx_key_to_str(ctx)
        npz_data[f"trans_{key_str}"] = counts
        context_keys.append(list(ctx))

    for ctx, counts in sorted(direct_counts.items()):
        key_str = _ctx_key_to_str(ctx)
        npz_data[f"direct_{key_str}"] = counts

    # Store context keys as a JSON string encoded into a uint8 byte array
    keys_json = json.dumps(context_keys)
    npz_data["_context_keys_json"] = np.frombuffer(
        keys_json.encode("utf-8"), dtype=np.uint8
    )

    npz_path = os.path.join(out_path, "transitions.npz")
    np.savez_compressed(npz_path, **npz_data)
    print(f"  Saved {npz_path} ({len(transitions)} context keys)", flush=True)


def _save_transitions_by_regime(round_id, replay_dir, out_path, all_parameters,
                                n_workers=1, max_replays=None):
    """Build and save regime-conditioned transition matrices.

    Each replay is classified as "survival" (survival_rate > 0.10) or "collapse".
    Transition keys are prefixed with the regime: "survival_{ctx}" or "collapse_{ctx}".
    """
    round_path = os.path.join(replay_dir, round_id)
    seed_dirs = sorted(
        d for d in os.listdir(round_path)
        if d.startswith("seed_") and os.path.isdir(os.path.join(round_path, d))
    )

    regime_transitions = defaultdict(lambda: np.zeros((NUM_CLASSES, NUM_CLASSES)))
    param_idx = 0

    for sd in seed_dirs:
        seed_path = os.path.join(round_path, sd)
        replay_files = sorted(f for f in os.listdir(seed_path) if f.endswith(".json"))
        if max_replays is not None:
            replay_files = replay_files[:max_replays]

        for fname in replay_files:
            fpath = os.path.join(seed_path, fname)
            try:
                with open(fpath) as f:
                    replay = json.load(f)
            except (json.JSONDecodeError, OSError):
                param_idx += 1
                continue

            if not replay.get("frames") or len(replay["frames"]) < 2:
                param_idx += 1
                continue

            # Determine regime from parameters
            if param_idx < len(all_parameters) and all_parameters[param_idx]["survival_rate"] is not None:
                survival_rate = all_parameters[param_idx]["survival_rate"]
            else:
                # Compute inline if params not available
                params = extract_parameters_from_replay(replay)
                survival_rate = params["survival_rate"] or 0.0

            regime = "survival" if survival_rate > 0.10 else "collapse"
            param_idx += 1

            # Extract transitions and prefix with regime
            trans, _ = extract_transitions_from_replay(replay)
            for ctx, counts in trans.items():
                regime_key = (regime,) + ctx
                regime_transitions[regime_key] += counts

    # Save as npz with regime-prefixed keys
    npz_data = {}
    for regime_ctx, counts in sorted(regime_transitions.items()):
        regime = regime_ctx[0]
        ctx = regime_ctx[1:]
        key_str = f"{regime}_{_ctx_key_to_str(ctx)}"
        npz_data[key_str] = counts

    npz_path = os.path.join(out_path, "transitions_by_regime.npz")
    np.savez_compressed(npz_path, **npz_data)
    n_survival = sum(1 for k in regime_transitions if k[0] == "survival")
    n_collapse = sum(1 for k in regime_transitions if k[0] == "collapse")
    print(f"  Saved {npz_path} (survival: {n_survival}, collapse: {n_collapse} keys)",
          flush=True)


def _save_parameters(all_parameters, out_path):
    """Save aggregated parameters to JSON.

    Output format matches what ParameterExtractor.from_json expects:
        {
            "per_replay": [{"survival_rate": float, "wealth_port": float|null}, ...],
            "summary": {
                "survival_rate": float,  // mean across replays
                "wealth_port": float     // mean across replays with port data
            }
        }
    """
    # Compute summary statistics
    surv_rates = [p["survival_rate"] for p in all_parameters
                  if p["survival_rate"] is not None]
    wealth_ports = [p["wealth_port"] for p in all_parameters
                    if p["wealth_port"] is not None]

    summary = {
        "survival_rate": float(np.mean(surv_rates)) if surv_rates else None,
        "wealth_port": float(np.mean(wealth_ports)) if wealth_ports else None,
        "n_replays": len(all_parameters),
        "n_with_survival": len(surv_rates),
        "n_with_wealth": len(wealth_ports),
    }

    output = {
        "per_replay": all_parameters,
        "summary": summary,
    }

    json_path = os.path.join(out_path, "parameters.json")
    with open(json_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"  Saved {json_path} ({len(all_parameters)} replays)", flush=True)


# ---------------------------------------------------------------------------
# Loading utilities (for consumers: MarkovPredictor, ParameterExtractor, etc.)
# ---------------------------------------------------------------------------

def load_transitions(round_id, preprocessed_dir="data/preprocessed"):
    """Load preprocessed transition matrices for one round.

    Returns:
        transition_counts: dict { (terrain_cls, settl_bucket, forest_bucket, coastal): (6,6) ndarray }
        direct_counts: dict { (terrain_cls, settl_bucket, forest_bucket, coastal): (6,) ndarray }
    """
    npz_path = os.path.join(preprocessed_dir, round_id, "transitions.npz")
    data = np.load(npz_path)

    transition_counts = {}
    direct_counts = {}

    for key in data.files:
        if key.startswith("trans_"):
            ctx_str = key[len("trans_"):]
            ctx = _str_to_ctx_key(ctx_str)
            transition_counts[ctx] = data[key]
        elif key.startswith("direct_"):
            ctx_str = key[len("direct_"):]
            ctx = _str_to_ctx_key(ctx_str)
            direct_counts[ctx] = data[key]

    data.close()
    return transition_counts, direct_counts


def load_year50_grids(round_id, preprocessed_dir="data/preprocessed"):
    """Load year-50 pseudo ground truth grids for all seeds of a round.

    Returns:
        dict { "seed_N": (n_replays, 40, 40) ndarray of class indices }
    """
    round_dir = os.path.join(preprocessed_dir, round_id)
    grids = {}
    for fname in sorted(os.listdir(round_dir)):
        if fname.endswith("_year50.npy"):
            seed_name = fname.replace("_year50.npy", "")
            grids[seed_name] = np.load(os.path.join(round_dir, fname))
    return grids


def load_avg_gt(round_id, seed_index, preprocessed_dir="data/preprocessed"):
    """Load averaged pseudo ground truth for one seed.

    Returns:
        (40, 40, 6) float32 ndarray — probability distribution per cell.
    """
    path = os.path.join(preprocessed_dir, round_id, f"avg_gt_seed_{seed_index}.npy")
    return np.load(path)


def load_transitions_by_regime(round_id, preprocessed_dir="data/preprocessed"):
    """Load regime-conditioned transition matrices for one round.

    Returns:
        dict { ("survival"|"collapse", terrain_cls, settl, forest, coastal): (6,6) ndarray }
    """
    npz_path = os.path.join(preprocessed_dir, round_id, "transitions_by_regime.npz")
    data = np.load(npz_path)

    result = {}
    for key in data.files:
        # Key format: "survival_1_0_2_1" or "collapse_0_1_0_0"
        parts = key.split("_", 1)
        regime = parts[0]
        ctx = _str_to_ctx_key(parts[1])
        result[(regime,) + ctx] = data[key]

    data.close()
    return result


def load_parameters(round_id, preprocessed_dir="data/preprocessed"):
    """Load preprocessed settlement parameters for one round.

    Returns:
        dict with "per_replay" list and "summary" dict.
    """
    json_path = os.path.join(preprocessed_dir, round_id, "parameters.json")
    with open(json_path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Preprocess replay JSONs into compact numpy arrays."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--round-id", type=str,
                       help="Process a single round by UUID.")
    group.add_argument("--all", action="store_true",
                       help="Process all rounds found in replay directory.")

    parser.add_argument("--replay-dir", type=str, default="data/replays",
                        help="Base directory containing replay round subdirs.")
    parser.add_argument("--output-dir", type=str, default="data/preprocessed",
                        help="Base output directory for preprocessed data.")
    parser.add_argument("--n-workers", type=int, default=1,
                        help="Number of parallel workers per round for seed-level parallelism.")
    parser.add_argument("--max-replays", type=int, default=None,
                        help="Maximum replays per seed (for testing). Default: all.")

    args = parser.parse_args()

    # Resolve paths relative to project root
    replay_dir = os.path.join(PROJECT_ROOT, args.replay_dir)
    output_dir = os.path.join(PROJECT_ROOT, args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    if args.round_id:
        round_ids = [args.round_id]
    else:
        if not os.path.isdir(replay_dir):
            print(f"[ERROR] Replay directory not found: {replay_dir}", flush=True)
            sys.exit(1)
        round_ids = sorted(
            d for d in os.listdir(replay_dir)
            if os.path.isdir(os.path.join(replay_dir, d))
        )
        print(f"[INFO] Found {len(round_ids)} rounds to process", flush=True)

    t_start = time.time()
    for i, round_id in enumerate(round_ids, 1):
        print(f"\n{'='*60}", flush=True)
        print(f"  Processing round {i}/{len(round_ids)}: {round_id}", flush=True)
        print(f"{'='*60}", flush=True)
        process_round(
            round_id=round_id,
            replay_dir=replay_dir,
            output_dir=output_dir,
            n_workers=args.n_workers,
            max_replays=args.max_replays,
        )

    total_elapsed = time.time() - t_start
    print(f"\n[ALL DONE] {len(round_ids)} rounds in {total_elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()

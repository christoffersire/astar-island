#!/usr/bin/env python3
"""
Replay calibration: fetch server replay frames and compare against our local sim.

Standalone diagnostic — does NOT modify solve.py, local_sim.py, or any core logic.

Usage:
    export AINM_TOKEN="your_token"
    python3 analyze_replay.py              # all completed rounds
    python3 analyze_replay.py <round_id>  # specific round only
"""

import json
import os
import sys
import time
import numpy as np
import requests

from local_sim import run_simulation, map_to_class, DEFAULT_PARAMS

TOKEN = os.environ.get("AINM_TOKEN", "")
BASE = "https://api.ainm.no"

session = requests.Session()
session.headers["Authorization"] = f"Bearer {TOKEN}"

CLASS_NAMES = ["Empty/Ocean/Plains", "Settlement", "Port", "Ruin", "Forest", "Mountain"]

# Map raw grid values → class index (same as local_sim.map_to_class)
def grid_to_class_matrix(grid):
    H, W = len(grid), len(grid[0])
    out = np.zeros((H, W), dtype=np.int32)
    for y in range(H):
        for x in range(W):
            out[y, x] = map_to_class(grid[y][x])
    return out


def fetch_completed_rounds():
    resp = session.get(f"{BASE}/astar-island/rounds")
    resp.raise_for_status()
    all_rounds = resp.json()
    return [r for r in all_rounds if r["status"] == "completed"]


def fetch_round_detail(round_id):
    resp = session.get(f"{BASE}/astar-island/rounds/{round_id}")
    resp.raise_for_status()
    return resp.json()


def fetch_replay(round_id, seed_index, retries=3):
    for attempt in range(retries):
        try:
            resp = session.post(f"{BASE}/astar-island/replay", json={
                "round_id": round_id,
                "seed_index": seed_index,
            })
            if resp.status_code == 429:
                wait = 2 ** attempt
                print(f"    Rate limited, waiting {wait}s...")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()
        except requests.HTTPError as e:
            print(f"    HTTP error: {e}")
            return None
    return None


def compare_grids(server_grid, local_grid, label=""):
    """Compare two grids cell-by-cell. Both should be raw grid value lists."""
    sv = grid_to_class_matrix(server_grid)
    lv = grid_to_class_matrix(local_grid)

    total = sv.size
    match = (sv == lv).sum()
    accuracy = match / total * 100

    print(f"  {label} accuracy: {match}/{total} ({accuracy:.1f}%)")

    # Per-class breakdown
    for cls in range(6):
        mask = sv == cls
        if mask.sum() == 0:
            continue
        cls_acc = (lv[mask] == cls).mean() * 100
        print(f"    Class {cls} ({CLASS_NAMES[cls]}): {cls_acc:.1f}% "
              f"({mask.sum()} server cells)")

    # Show cells that differ
    diff_mask = sv != lv
    if diff_mask.sum() > 0:
        diff_coords = np.argwhere(diff_mask)
        print(f"  Differing cells: {diff_mask.sum()}")
        # Show up to 10 worst mismatches
        shown = 0
        for y, x in diff_coords[:10]:
            print(f"    ({x:2d},{y:2d}): server={sv[y,x]} ({CLASS_NAMES[sv[y,x]]}), "
                  f"local={lv[y,x]} ({CLASS_NAMES[lv[y,x]]})")
            shown += 1
        if diff_mask.sum() > 10:
            print(f"    ... and {diff_mask.sum() - 10} more")

    return accuracy


def analyze_frame_evolution(frames):
    """Show how the server's simulation evolved step by step."""
    print(f"  Server simulation: {len(frames)} frames "
          f"(step {frames[0]['step']} → {frames[-1]['step']})")

    f0_grid = np.array(frames[0]['grid'])
    fl_grid = np.array(frames[-1]['grid'])

    changed = (f0_grid != fl_grid).sum()
    print(f"  Total cell changes over full sim: {changed}/{f0_grid.size} "
          f"({100*changed/f0_grid.size:.1f}%)")

    # Show transitions
    CLASS_CODES = {0: 'Emp', 1: 'Set', 2: 'Por', 3: 'Run',
                   4: 'For', 5: 'Mtn', 10: 'Ocn', 11: 'Pln'}
    val_counts_0 = {}
    val_counts_l = {}
    for v in [0, 1, 2, 3, 4, 5, 10, 11]:
        val_counts_0[v] = (f0_grid == v).sum()
        val_counts_l[v] = (fl_grid == v).sum()

    print("  Grid value transitions (frame0 → frame50):")
    for v in [1, 2, 3, 4, 10, 11]:
        c0, cl = val_counts_0[v], val_counts_l[v]
        if c0 > 0 or cl > 0:
            delta = cl - c0
            marker = f"  ({delta:+d})" if delta != 0 else ""
            print(f"    {v:2d} {CLASS_CODES.get(v,'?'):3s}: {c0:4d} → {cl:4d}{marker}")

    # Settlement data from frames
    if 'settlements' in frames[0]:
        s0 = frames[0]['settlements']
        sl = frames[-1]['settlements']
        alive0 = sum(1 for s in s0 if s.get('alive', True))
        alivel = sum(1 for s in sl if s.get('alive', True))
        print(f"  Settlements: {alive0} alive at step 0 → {alivel} alive at step 50")

        # Show population changes
        pop0 = sum(s.get('population', 0) for s in s0 if s.get('alive', True))
        popl = sum(s.get('population', 0) for s in sl if s.get('alive', True))
        print(f"  Total population: {pop0:.1f} → {popl:.1f}")


def analyze_seed(round_id, seed_index, initial_grid, params=None):
    """Full analysis for one seed: fetch replay, run local sim, compare."""
    if params is None:
        params = DEFAULT_PARAMS

    print(f"\n  [Seed {seed_index}]")
    replay = fetch_replay(round_id, seed_index)
    if replay is None:
        print("    Could not fetch replay.")
        return None

    frames = replay['frames']
    sim_seed = replay['sim_seed']
    print(f"    Server sim_seed: {sim_seed}")

    # Analyze server's own evolution
    analyze_frame_evolution(frames)

    server_initial = frames[0]['grid']
    server_final   = frames[-1]['grid']

    # Run our local sim with server's exact sim_seed
    print(f"\n    Running local sim with server's sim_seed ({sim_seed})...")
    local_final_exact = run_simulation(initial_grid, params, rng_seed=sim_seed)

    print(f"    === Comparison: local sim (server seed) vs server final ===")
    acc_exact = compare_grids(server_final, local_final_exact,
                               label="Local(server seed) vs Server")

    # Also run with seed 0 to see typical variance
    print(f"\n    Running local sim with seed 0 (typical run)...")
    local_final_0 = run_simulation(initial_grid, params, rng_seed=0)
    print(f"    === Comparison: local sim (seed 0) vs server final ===")
    acc_0 = compare_grids(server_final, local_final_0,
                           label="Local(seed 0) vs Server")

    # Check if server initial == our initial
    our_initial = list(list(row) for row in initial_grid)
    init_match = (np.array(server_initial) == np.array(our_initial)).all()
    print(f"\n    Initial grid match (server vs our detail): {init_match}")
    if not init_match:
        diff = (np.array(server_initial) != np.array(our_initial)).sum()
        print(f"    WARNING: {diff} cells differ in initial grid!")

    time.sleep(1.5)  # be gentle with rate limits
    return {"seed": seed_index, "sim_seed": sim_seed,
            "acc_exact_seed": acc_exact, "acc_seed0": acc_0}


def analyze_round(round_id, round_name, params=None):
    print(f"\n{'='*65}")
    print(f"Round: {round_name}  ({round_id})")
    print(f"{'='*65}")

    detail = fetch_round_detail(round_id)
    initial_states = detail.get("initial_states", [])
    print(f"Seeds: {len(initial_states)}")

    results = []
    for seed_idx in range(len(initial_states)):
        raw_state = initial_states[seed_idx]
        initial_grid = raw_state["grid"] if isinstance(raw_state, dict) else raw_state
        r = analyze_seed(round_id, seed_idx, initial_grid, params)
        if r:
            results.append(r)

    if results:
        avg_exact = np.mean([r["acc_exact_seed"] for r in results])
        avg_0     = np.mean([r["acc_seed0"]      for r in results])
        print(f"\n  ROUND SUMMARY ({round_name}):")
        print(f"    Avg accuracy — local(server seed): {avg_exact:.1f}%")
        print(f"    Avg accuracy — local(seed 0):      {avg_0:.1f}%")
        print(f"    Gap from server seed to seed 0:    {avg_exact - avg_0:+.1f}%")

    return results


def main():
    if not TOKEN:
        print("ERROR: Set AINM_TOKEN environment variable")
        print("  export AINM_TOKEN='your_jwt_token'")
        sys.exit(1)

    # Load params — use optimized if available, else defaults
    params = DEFAULT_PARAMS.copy()
    for path in ("optimized_params_v2.json", "optimized_params.json", "params.json"):
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
            if "params" in data:
                params = data["params"]
                print(f"Using params from {path} (score: {data.get('score', '?')})")
            break

    # Determine which rounds to analyze
    if len(sys.argv) > 1:
        # Specific round ID passed as argument
        target_id = sys.argv[1]
        rounds = fetch_completed_rounds()
        match = [r for r in rounds if r["id"] == target_id]
        if not match:
            # Try treating it as round number
            match = [r for r in rounds if str(r.get("round_number")) == target_id]
        if not match:
            print(f"Round '{target_id}' not found or not completed.")
            print("Available completed rounds:")
            for r in fetch_completed_rounds():
                print(f"  {r['round_number']} | {r['id']} | {r['event_date']}")
            sys.exit(1)
        to_analyze = match
    else:
        print("Fetching all completed rounds...")
        to_analyze = fetch_completed_rounds()
        print(f"Found {len(to_analyze)} completed rounds.")

    all_results = {}
    for r in to_analyze:
        name = f"Round {r['round_number']}"
        results = analyze_round(r["id"], name, params=params)
        all_results[r["id"]] = results

    # Final summary
    print(f"\n{'='*65}")
    print("OVERALL SUMMARY")
    print(f"{'='*65}")
    for round_id, results in all_results.items():
        if not results:
            continue
        avg_exact = np.mean([r["acc_exact_seed"] for r in results])
        avg_0     = np.mean([r["acc_seed0"]      for r in results])
        print(f"  {round_id[:8]}... | exact seed: {avg_exact:.1f}% | seed0: {avg_0:.1f}%")

    print("\nDone. Key question: if local(server seed) is close to 100%, our")
    print("mechanics match the server. If not, we have a calibration gap.")
    print("If local(server seed) >> local(seed0), variance is the main issue.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Fetch ground truth data for all completed rounds and cache locally.
Uses only GET endpoints — no simulation queries.
"""

import json
import os
import sys
import requests

TOKEN = os.environ.get("AINM_TOKEN", "")
BASE = "https://api.ainm.no"

session = requests.Session()
session.headers["Authorization"] = f"Bearer {TOKEN}"


def main():
    # 1. Get all rounds
    resp = session.get(f"{BASE}/astar-island/rounds")
    resp.raise_for_status()
    all_rounds = resp.json()

    # Filter to completed rounds only
    completed = [r for r in all_rounds if r.get("status") == "completed"]
    print(f"Found {len(completed)} completed round(s) out of {len(all_rounds)} total.")

    cache = {"rounds": []}
    total_seeds = 0

    for rnd in completed:
        round_id = rnd["id"]
        print(f"\nProcessing round {round_id} ...")

        # 2. Get round detail for initial_states
        detail_resp = session.get(f"{BASE}/astar-island/rounds/{round_id}")
        detail_resp.raise_for_status()
        detail = detail_resp.json()

        initial_states = detail.get("initial_states", [])
        num_seeds = len(initial_states)
        print(f"  {num_seeds} seed(s)")

        round_entry = {"round_id": round_id, "seeds": []}

        for seed_idx in range(num_seeds):
            # 3. Get ground truth analysis
            analysis_resp = session.get(
                f"{BASE}/astar-island/analysis/{round_id}/{seed_idx}"
            )
            if analysis_resp.status_code == 404:
                print(f"  Seed {seed_idx}: no analysis available, skipping.")
                continue
            analysis_resp.raise_for_status()
            analysis = analysis_resp.json()

            ground_truth = analysis.get("ground_truth")
            if ground_truth is None:
                # Try alternative key names
                for key in ("probabilities", "truth", "data"):
                    if key in analysis:
                        ground_truth = analysis[key]
                        break

            # Extract the grid array from the initial state dict
            raw_state = initial_states[seed_idx] if seed_idx < len(initial_states) else None
            if isinstance(raw_state, dict) and "grid" in raw_state:
                initial_grid = raw_state["grid"]
            else:
                initial_grid = raw_state

            seed_entry = {
                "seed_index": seed_idx,
                "initial_grid": initial_grid,
                "ground_truth": ground_truth,
            }
            round_entry["seeds"].append(seed_entry)
            total_seeds += 1
            print(f"  Seed {seed_idx}: OK")

        cache["rounds"].append(round_entry)

    # 4. Save to file
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "ground_truth_cache.json")
    with open(out_path, "w") as f:
        json.dump(cache, f)

    file_size = os.path.getsize(out_path)
    print(f"\nDone. Cached {len(cache['rounds'])} round(s), {total_seeds} seed(s).")
    print(f"File: {out_path}")
    print(f"Size: {file_size:,} bytes ({file_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

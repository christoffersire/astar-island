#!/usr/bin/env python3
"""
Harvest replay data at scale for all completed round/seed pairs.
Saves each replay to disk immediately. Skips already-collected runs.
Rate-limit aware with exponential backoff.
"""

import json
import os
import time
import requests

TOKEN = os.environ.get("AINM_TOKEN", "")
BASE = "https://api.ainm.no"

session = requests.Session()
session.headers["Authorization"] = f"Bearer {TOKEN}"


def get_completed_rounds():
    resp = session.get(f"{BASE}/astar-island/rounds")
    resp.raise_for_status()
    return [r for r in resp.json() if r.get("status") == "completed"]


def call_replay(round_id, seed_index):
    for attempt in range(10):
        resp = session.post(f"{BASE}/astar-island/replay", json={
            "round_id": round_id,
            "seed_index": seed_index,
        })
        if resp.status_code == 429:
            wait = min(2 ** attempt, 30)
            time.sleep(wait)
            continue
        resp.raise_for_status()
        return resp.json()
    resp.raise_for_status()


def count_existing(replay_dir):
    if not os.path.exists(replay_dir):
        return 0
    return len([f for f in os.listdir(replay_dir) if f.endswith(".json")])


def harvest(target_per_seed=500):
    rounds = get_completed_rounds()
    print(f"Found {len(rounds)} completed rounds")

    total_collected = 0
    total_needed = 0

    for rnd in rounds:
        rid = rnd["id"]
        n_seeds = rnd.get("seeds_count", 5)

        for seed_idx in range(n_seeds):
            replay_dir = os.path.join("data", "replays", rid[:8], f"seed_{seed_idx}")
            os.makedirs(replay_dir, exist_ok=True)

            existing = count_existing(replay_dir)
            needed = max(0, target_per_seed - existing)
            total_needed += needed
            total_collected += existing

            if needed == 0:
                print(f"  {rid[:8]} seed {seed_idx}: {existing}/{target_per_seed} (done)")
                continue

            print(f"  {rid[:8]} seed {seed_idx}: {existing}/{target_per_seed} "
                  f"(need {needed} more)...", flush=True)

            start_time = time.time()
            for i in range(needed):
                run_idx = existing + i
                save_path = os.path.join(replay_dir, f"run_{run_idx:03d}.json")

                if os.path.exists(save_path):
                    continue

                replay = call_replay(rid, seed_idx)
                with open(save_path, "w") as f:
                    json.dump(replay, f)

                total_collected += 1
                elapsed = time.time() - start_time
                rate = (i + 1) / elapsed if elapsed > 0 else 0

                if (i + 1) % 50 == 0 or i == needed - 1:
                    print(f"    {run_idx + 1}/{target_per_seed} "
                          f"({rate:.1f} runs/s, {elapsed:.0f}s)", flush=True)

                time.sleep(0.3)

    print(f"\nTotal replays on disk: {total_collected}")
    print(f"Target was {target_per_seed} per seed × {len(rounds) * 5} seeds "
          f"= {target_per_seed * len(rounds) * 5}")


if __name__ == "__main__":
    import sys
    target = int(sys.argv[1]) if len(sys.argv) > 1 else 500
    harvest(target_per_seed=target)

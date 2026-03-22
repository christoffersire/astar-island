#!/usr/bin/env python3
"""
Fetch replay data from the /replay endpoint for all completed rounds.

Each replay gives us 51 frames (year 0-50) of the full 40x40 grid
plus settlement stats — completely free, no query budget cost.

Multiple calls per round/seed yield different sim_seeds (stochastic outcomes).

Usage:
    export AINM_TOKEN="your_jwt_token"
    python fetch_replays.py                    # 10 replays per seed (default)
    python fetch_replays.py --n-replays 50     # 50 replays per seed
    python fetch_replays.py --round fd3c92ff   # specific round only
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import requests

TOKEN = os.environ.get("AINM_TOKEN", "")
BASE = "https://api.ainm.no"
OUTPUT_DIR = os.path.join("data", "replays")
GCS_BUCKET = os.environ.get("GCS_BUCKET", "astar-island-data")

session = requests.Session()
session.headers["Authorization"] = f"Bearer {TOKEN}"

# Lazy-init GCS client for immediate uploads
_gcs_bucket = None

def _upload_to_gcs(local_path, gcs_path):
    """Upload a file to GCS immediately. Lazy-inits the client."""
    global _gcs_bucket
    if _gcs_bucket is None:
        from google.cloud import storage
        project = os.environ.get("GOOGLE_CLOUD_PROJECT")
        client = storage.Client(project=project)
        _gcs_bucket = client.bucket(GCS_BUCKET)
    blob = _gcs_bucket.blob(gcs_path)
    blob.upload_from_filename(local_path)


def get_completed_rounds():
    """Get list of completed round IDs."""
    resp = session.get(f"{BASE}/astar-island/rounds")
    resp.raise_for_status()
    return [r for r in resp.json() if r.get("status") == "completed"]


def fetch_one_replay(round_id, seed_index):
    """Fetch a single replay. Returns dict or None on failure."""
    for attempt in range(3):
        resp = session.post(f"{BASE}/astar-island/replay", json={
            "round_id": round_id,
            "seed_index": seed_index,
        })
        if resp.status_code == 429:
            time.sleep(2 ** attempt)
            continue
        if resp.status_code != 200:
            return None
        data = resp.json()
        if data.get("frames") and len(data["frames"]) > 0:
            return data
        # Empty response — rate limited or transient error
        time.sleep(1)
    return None


def replay_to_final_grid_classes(replay):
    """Convert final frame's grid to class indices (matching ground truth format)."""
    TERRAIN_TO_CLASS = {0: 0, 10: 0, 11: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}
    final_frame = replay["frames"][-1]
    grid = final_frame["grid"]
    h, w = len(grid), len(grid[0])
    classes = np.zeros((h, w), dtype=int)
    for y in range(h):
        for x in range(w):
            classes[y, x] = TERRAIN_TO_CLASS.get(grid[y][x], 0)
    return classes


def replays_to_distribution(replays):
    """Convert multiple replays into a probability distribution (H, W, 6).

    This is our own Monte Carlo ground truth estimate from replay data.
    """
    n = len(replays)
    if n == 0:
        return None
    h = replays[0]["height"]
    w = replays[0]["width"]
    counts = np.zeros((h, w, 6), dtype=np.float64)

    for replay in replays:
        classes = replay_to_final_grid_classes(replay)
        for cls in range(6):
            counts[:, :, cls] += (classes == cls)

    return counts / n


def extract_settlement_trajectories(replay):
    """Extract per-settlement time series from replay frames.

    Returns list of dicts, one per initial settlement, with arrays
    for population, food, wealth, defense over 51 steps.
    """
    frames = replay["frames"]
    initial_settlements = frames[0]["settlements"]

    trajectories = []
    for s in initial_settlements:
        traj = {
            "x": s["x"], "y": s["y"], "owner_id": s["owner_id"],
            "population": [], "food": [], "wealth": [],
            "defense": [], "alive": [], "has_port": [],
        }
        trajectories.append(traj)

    for frame in frames:
        # Match settlements by position (x, y)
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
                # Settlement no longer exists at this position
                traj["population"].append(0)
                traj["food"].append(0)
                traj["wealth"].append(0)
                traj["defense"].append(0)
                traj["alive"].append(False)
                traj["has_port"].append(False)

    return trajectories


def main():
    parser = argparse.ArgumentParser(description="Fetch replay data from /replay endpoint")
    parser.add_argument("--n-replays", type=int, default=10,
                        help="Number of replays per seed (default: 10)")
    parser.add_argument("--round", type=str, default=None,
                        help="Specific round ID prefix (default: all completed)")
    parser.add_argument("--seeds", type=int, default=5,
                        help="Number of seeds per round (default: 5)")
    parser.add_argument("--delay", type=float, default=0.5,
                        help="Delay between API calls in seconds (default: 0.5)")
    parser.add_argument("--upload", action="store_true",
                        help="Upload replays to GCS after fetching")
    args = parser.parse_args()

    if not TOKEN:
        print("ERROR: Set AINM_TOKEN environment variable")
        print("  Get it from browser cookies at app.ainm.no (access_token)")
        sys.exit(1)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Get rounds
    print("Fetching completed rounds...")
    completed = get_completed_rounds()
    print(f"Found {len(completed)} completed rounds")

    if args.round:
        completed = [r for r in completed if r["id"].startswith(args.round)]
        if not completed:
            print(f"No round matching '{args.round}'")
            sys.exit(1)

    total_replays = 0
    total_failed = 0

    for rnd in completed:
        round_id = rnd["id"]
        round_dir = os.path.join(OUTPUT_DIR, round_id)
        os.makedirs(round_dir, exist_ok=True)

        print(f"\nRound {round_id[:8]}...")

        for seed_idx in range(args.seeds):
            seed_dir = os.path.join(round_dir, f"seed_{seed_idx}")
            os.makedirs(seed_dir, exist_ok=True)

            # Check how many we already have
            existing = len([f for f in os.listdir(seed_dir) if f.endswith(".json")])
            needed = args.n_replays - existing
            if needed <= 0:
                print(f"  Seed {seed_idx}: already have {existing}/{args.n_replays}")
                total_replays += existing
                continue

            print(f"  Seed {seed_idx}: fetching {needed} replays "
                  f"({existing} existing)...", end="", flush=True)

            fetched = 0
            for i in range(needed):
                replay = fetch_one_replay(round_id, seed_idx)
                if replay is None:
                    total_failed += 1
                    print("x", end="", flush=True)
                else:
                    sim_seed = replay.get("sim_seed", f"unknown_{existing + fetched}")
                    fname = f"replay_{sim_seed}.json"
                    local_path = os.path.join(seed_dir, fname)
                    with open(local_path, "w") as f:
                        json.dump(replay, f)
                    # Upload to GCS immediately if --upload
                    if args.upload:
                        try:
                            gcs_path = f"replays/{round_id}/seed_{seed_idx}/{fname}"
                            _upload_to_gcs(local_path, gcs_path)
                        except Exception:
                            pass  # non-fatal, will retry in batch
                    fetched += 1
                    total_replays += 1
                    print(".", end="", flush=True)
                time.sleep(args.delay)

            print(f" {fetched}/{needed}")

    # Build distributions from replays
    print(f"\n{'='*60}")
    print(f"Fetched {total_replays} replays total ({total_failed} failed)")
    print(f"Building probability distributions from replays...")

    for rnd in completed:
        round_id = rnd["id"]
        round_dir = os.path.join(OUTPUT_DIR, round_id)

        for seed_idx in range(args.seeds):
            seed_dir = os.path.join(round_dir, f"seed_{seed_idx}")
            replay_files = [f for f in os.listdir(seed_dir) if f.endswith(".json")]

            if not replay_files:
                continue

            replays = []
            for fname in replay_files:
                with open(os.path.join(seed_dir, fname)) as f:
                    replays.append(json.load(f))

            dist = replays_to_distribution(replays)
            if dist is not None:
                np.save(os.path.join(seed_dir, "distribution.npy"), dist)

            print(f"  {round_id[:8]} seed {seed_idx}: "
                  f"{len(replays)} replays → distribution.npy")

    if args.upload:
        print(f"\nUploading to GCS bucket: {os.environ.get('GCS_BUCKET', 'astar-island-data')}...")
        try:
            from gcs_data import upload_replays as gcs_upload
            for rnd in completed:
                round_id = rnd["id"]
                print(f"  Uploading {round_id[:8]}...")
                gcs_upload(round_id)
        except ImportError:
            print("WARNING: gcs_data module not found. Install google-cloud-storage.", file=sys.stderr)
        except Exception as e:
            print(f"WARNING: GCS upload failed: {e}", file=sys.stderr)

    print("\nDone!")


if __name__ == "__main__":
    main()

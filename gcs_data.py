#!/usr/bin/env python3
"""
GCS data storage for Astar Island competition data.

SDK layer for programmatic use + CLI for manual sync.

Usage (CLI):
    python gcs_data.py push replays --round <id>
    python gcs_data.py pull all
    python gcs_data.py list replays
"""
import getpass
import json
import os
import socket
import sys
from datetime import datetime, timezone

from google.cloud import storage
from google.api_core import retry

# ---------------------------------------------------------------------------
# Path mapping: (gcs_prefix, local_prefix)
# Order matters — first match wins.
# ---------------------------------------------------------------------------
PATH_MAPPINGS = [
    ("replays/",       "data/replays/"),
    ("runs/",          "data/runs/"),
    ("ground_truth/",  "data/"),
    # Note: configs/ is NOT a prefix mapping — config files use exact match
    # via CONFIG_FILES to avoid a catch-all that maps any unknown path.
    ("autoresearch/",  "autoresearch/"),
]

# Config files that live at project root
CONFIG_FILES = [
    ("configs/optimized_params_v2.json", "optimized_params_v2.json"),
    ("configs/calibrated_priors.json",   "calibrated_priors.json"),
    ("configs/family_bank.json",         "family_bank.json"),
]

BUCKET_NAME = os.environ.get("GCS_BUCKET", "astar-island-data")

# Retry config for transient errors
RETRY = retry.Retry(deadline=60, maximum=3)


def _get_client():
    """Get a GCS client using default credentials."""
    project = os.environ.get("GOOGLE_CLOUD_PROJECT")
    return storage.Client(project=project)


def _get_bucket(client=None):
    """Get the configured bucket."""
    client = client or _get_client()
    return client.bucket(BUCKET_NAME)


def local_to_gcs(local_path):
    """Convert a local path to its GCS object path."""
    # Normalize path separators and remove leading ./
    local_path = local_path.replace(os.sep, "/")
    if local_path.startswith("./"):
        local_path = local_path[2:]

    # Config files: exact match
    for gcs_path, loc_path in CONFIG_FILES:
        if local_path == loc_path:
            return gcs_path

    # Ground truth special case
    if local_path == "data/ground_truth_cache.json":
        return "ground_truth/ground_truth_cache.json"

    # Prefix-based mapping
    for gcs_prefix, local_prefix in PATH_MAPPINGS:
        local_prefix_clean = local_prefix.lstrip("./")
        if local_path.startswith(local_prefix_clean):
            remainder = local_path[len(local_prefix_clean):]
            return gcs_prefix + remainder

    return local_path


def gcs_to_local(gcs_path):
    """Convert a GCS object path to its local path."""
    # Config files: exact match
    for gcs_p, loc_p in CONFIG_FILES:
        if gcs_path == gcs_p:
            return loc_p

    # Ground truth special case
    if gcs_path == "ground_truth/ground_truth_cache.json":
        return "data/ground_truth_cache.json"

    # Prefix-based mapping
    for gcs_prefix, local_prefix in PATH_MAPPINGS:
        if gcs_path.startswith(gcs_prefix):
            remainder = gcs_path[len(gcs_prefix):]
            local_prefix_clean = local_prefix.lstrip("./")
            return local_prefix_clean + remainder

    return gcs_path


def _uploader_id():
    """Return a string identifying who is uploading."""
    return f"{getpass.getuser()}@{socket.gethostname()}"


def upload_file(local_path, gcs_path=None, metadata=None):
    """Upload a single file to GCS.

    Args:
        local_path: Path to local file.
        gcs_path: GCS object path. If None, derived from local_path.
        metadata: Optional dict of custom metadata.

    Returns:
        GCS blob name on success, None on skip/failure.
    """
    if not os.path.exists(local_path):
        print(f"  SKIP (missing): {local_path}", file=sys.stderr)
        return None

    if gcs_path is None:
        gcs_path = local_to_gcs(local_path)

    bucket = _get_bucket()
    blob = bucket.blob(gcs_path)

    if metadata:
        blob.metadata = metadata

    blob.upload_from_filename(local_path, retry=RETRY)
    return gcs_path


def download_file(gcs_path, local_path=None):
    """Download a single file from GCS.

    Args:
        gcs_path: GCS object path.
        local_path: Local destination. If None, derived from gcs_path.

    Returns:
        Local path on success.
    """
    if local_path is None:
        local_path = gcs_to_local(gcs_path)

    os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)

    bucket = _get_bucket()
    blob = bucket.blob(gcs_path)
    blob.download_to_filename(local_path, retry=RETRY)
    return local_path


def upload_replays(round_id, seed_index=None):
    """Upload replay files for a round (optionally a specific seed) to GCS.

    Automatically sets metadata from replay content.

    Returns:
        dict with 'uploaded' count and 'failed' count.
    """
    base = os.path.join("data", "replays", round_id)
    if not os.path.exists(base):
        print(f"  SKIP (missing): {base}", file=sys.stderr)
        return {"uploaded": 0, "failed": 0}

    seeds = [f"seed_{seed_index}"] if seed_index is not None else sorted(
        d for d in os.listdir(base) if d.startswith("seed_")
    )

    uploaded, failed = 0, 0
    uploader = _uploader_id()

    for seed_dir_name in seeds:
        seed_dir = os.path.join(base, seed_dir_name)
        if not os.path.isdir(seed_dir):
            continue

        for fname in sorted(os.listdir(seed_dir)):
            local_path = os.path.join(seed_dir, fname)
            gcs_path = local_to_gcs(local_path)

            metadata = {
                "round_id": round_id,
                "seed_index": seed_dir_name.split("_")[1],
                "uploaded_by": uploader,
                "uploaded_at": datetime.now(timezone.utc).isoformat(),
            }

            # Extract sim_seed from replay JSON filename
            if fname.startswith("replay_") and fname.endswith(".json"):
                sim_seed = fname.replace("replay_", "").replace(".json", "")
                metadata["sim_seed"] = sim_seed

            try:
                upload_file(local_path, gcs_path, metadata=metadata)
                uploaded += 1
                print(f"  {gcs_path}")
            except Exception as e:
                failed += 1
                print(f"  FAIL {gcs_path}: {e}", file=sys.stderr)

    return {"uploaded": uploaded, "failed": failed}


def download_replays(round_id, seed_index=None):
    """Download replay files for a round from GCS.

    Returns:
        dict with 'downloaded' count.
    """
    prefix = f"replays/{round_id}/"
    if seed_index is not None:
        prefix += f"seed_{seed_index}/"

    client = _get_client()
    blobs = client.list_blobs(BUCKET_NAME, prefix=prefix)

    downloaded = 0
    for blob in blobs:
        local_path = gcs_to_local(blob.name)
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        blob.download_to_filename(local_path, retry=RETRY)
        downloaded += 1
        print(f"  {blob.name} -> {local_path}")

    return {"downloaded": downloaded}


def list_replays(round_id=None, seed_index=None):
    """List available replays in the bucket.

    Returns:
        List of dicts with 'name' and 'metadata' keys.
    """
    prefix = "replays/"
    if round_id:
        prefix += f"{round_id}/"
        if seed_index is not None:
            prefix += f"seed_{seed_index}/"

    client = _get_client()
    blobs = client.list_blobs(BUCKET_NAME, prefix=prefix)

    results = []
    for blob in blobs:
        results.append({
            "name": blob.name,
            "size": blob.size,
            "updated": str(blob.updated),
            "metadata": blob.metadata or {},
        })
    return results


def sync_configs(direction):
    """Push or pull config files.

    Args:
        direction: "push" or "pull"

    Returns:
        dict with 'synced' count and 'skipped' count.
    """
    synced, skipped = 0, 0

    if direction == "push":
        for gcs_path, local_path in CONFIG_FILES:
            result = upload_file(local_path, gcs_path)
            if result:
                synced += 1
                print(f"  {local_path} -> gs://{BUCKET_NAME}/{gcs_path}")
            else:
                skipped += 1
        # Also push ground truth cache
        gt_local = "data/ground_truth_cache.json"
        result = upload_file(gt_local, "ground_truth/ground_truth_cache.json")
        if result:
            synced += 1
            print(f"  {gt_local} -> gs://{BUCKET_NAME}/ground_truth/ground_truth_cache.json")
        else:
            skipped += 1

    elif direction == "pull":
        for gcs_path, local_path in CONFIG_FILES:
            try:
                download_file(gcs_path, local_path)
                synced += 1
                print(f"  gs://{BUCKET_NAME}/{gcs_path} -> {local_path}")
            except Exception:
                skipped += 1
        # Also pull ground truth cache
        try:
            download_file("ground_truth/ground_truth_cache.json", "data/ground_truth_cache.json")
            synced += 1
        except Exception:
            skipped += 1

    return {"synced": synced, "skipped": skipped}


def sync_runs(direction):
    """Push or pull prediction run outputs.

    Returns:
        dict with 'synced' count.
    """
    synced = 0

    if direction == "push":
        runs_dir = os.path.join("data", "runs")
        if not os.path.exists(runs_dir):
            return {"synced": 0}
        for round_id in sorted(os.listdir(runs_dir)):
            round_dir = os.path.join(runs_dir, round_id)
            if not os.path.isdir(round_dir):
                continue
            for fname in sorted(os.listdir(round_dir)):
                local_path = os.path.join(round_dir, fname)
                gcs_path = f"runs/{round_id}/{fname}"
                result = upload_file(local_path, gcs_path)
                if result:
                    synced += 1
                    print(f"  {local_path} -> gs://{BUCKET_NAME}/{gcs_path}")

    elif direction == "pull":
        client = _get_client()
        blobs = client.list_blobs(BUCKET_NAME, prefix="runs/")
        for blob in blobs:
            local_path = gcs_to_local(blob.name)
            os.makedirs(os.path.dirname(local_path), exist_ok=True)
            blob.download_to_filename(local_path, retry=RETRY)
            synced += 1
            print(f"  gs://{BUCKET_NAME}/{blob.name} -> {local_path}")

    return {"synced": synced}


def sync_autoresearch(direction):
    """Push or pull autoresearch results.

    Only syncs results.json, not code files.

    Returns:
        dict with 'synced' count.
    """
    local_path = os.path.join("autoresearch", "results.json")
    gcs_path = "autoresearch/results.json"

    if direction == "push":
        result = upload_file(local_path, gcs_path)
        if result:
            print(f"  {local_path} -> gs://{BUCKET_NAME}/{gcs_path}")
            return {"synced": 1}
        return {"synced": 0}

    elif direction == "pull":
        try:
            download_file(gcs_path, local_path)
            print(f"  gs://{BUCKET_NAME}/{gcs_path} -> {local_path}")
            return {"synced": 1}
        except Exception:
            print(f"  SKIP: {gcs_path} not found in bucket", file=sys.stderr)
            return {"synced": 0}

    return {"synced": 0}


def sync_all(direction):
    """Sync all data categories.

    Args:
        direction: "push" or "pull"

    Returns:
        dict summarizing results per category.
    """
    results = {}

    print(f"\n--- Configs ---")
    results["configs"] = sync_configs(direction)

    print(f"\n--- Runs ---")
    results["runs"] = sync_runs(direction)

    print(f"\n--- Autoresearch ---")
    results["autoresearch"] = sync_autoresearch(direction)

    print(f"\n--- Replays ---")
    if direction == "push":
        replays_dir = os.path.join("data", "replays")
        total_uploaded, total_failed = 0, 0
        if os.path.exists(replays_dir):
            for round_id in sorted(os.listdir(replays_dir)):
                if not os.path.isdir(os.path.join(replays_dir, round_id)):
                    continue
                print(f"  Round {round_id[:8]}...")
                r = upload_replays(round_id)
                total_uploaded += r["uploaded"]
                total_failed += r["failed"]
        results["replays"] = {"uploaded": total_uploaded, "failed": total_failed}
    elif direction == "pull":
        # Get unique round_ids from blob names and use download_replays
        client = _get_client()
        round_ids = set()
        for blob in client.list_blobs(BUCKET_NAME, prefix="replays/"):
            parts = blob.name.split("/")
            if len(parts) >= 2:
                round_ids.add(parts[1])
        total_downloaded = 0
        for round_id in sorted(round_ids):
            print(f"  Round {round_id[:8]}...")
            r = download_replays(round_id)
            total_downloaded += r["downloaded"]
        results["replays"] = {"downloaded": total_downloaded}

    print(f"\n--- Summary ---")
    for category, stats in results.items():
        print(f"  {category}: {stats}")

    return results


def build_parser():
    """Build the argparse parser for CLI usage."""
    import argparse
    parser = argparse.ArgumentParser(
        description="Sync Astar Island data with GCS bucket"
    )
    parser.add_argument("direction", choices=["push", "pull", "list"],
                        help="push/pull data or list available data")
    parser.add_argument("category", choices=["replays", "configs", "runs",
                                              "autoresearch", "all"],
                        help="Data category to sync")
    parser.add_argument("--round", type=str, default=None,
                        help="Specific round ID (for replays/runs)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Specific seed index (for replays)")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    print(f"GCS bucket: gs://{BUCKET_NAME}")

    if args.direction == "list":
        if args.category == "replays":
            results = list_replays(round_id=args.round, seed_index=args.seed)
            # Group by round
            rounds = {}
            for r in results:
                parts = r["name"].split("/")
                rid = parts[1] if len(parts) > 1 else "unknown"
                rounds.setdefault(rid, []).append(r)
            for rid, blobs in sorted(rounds.items()):
                print(f"  {rid}: {len(blobs)} files")
            print(f"Total: {len(results)} files")
        else:
            print(f"list not supported for '{args.category}' — use 'replays'")
        return

    if args.category == "all":
        sync_all(args.direction)
    elif args.category == "replays":
        if args.direction == "push":
            if args.round:
                upload_replays(args.round, seed_index=args.seed)
            else:
                replays_dir = os.path.join("data", "replays")
                if os.path.exists(replays_dir):
                    for round_id in sorted(os.listdir(replays_dir)):
                        if os.path.isdir(os.path.join(replays_dir, round_id)):
                            print(f"Round {round_id[:8]}...")
                            upload_replays(round_id, seed_index=args.seed)
        elif args.direction == "pull":
            if args.round:
                download_replays(args.round, seed_index=args.seed)
            else:
                # Pull all replays
                client = _get_client()
                blobs = client.list_blobs(BUCKET_NAME, prefix="replays/")
                for blob in blobs:
                    local_path = gcs_to_local(blob.name)
                    os.makedirs(os.path.dirname(local_path), exist_ok=True)
                    blob.download_to_filename(local_path, retry=RETRY)
                    print(f"  {blob.name} -> {local_path}")
    elif args.category == "configs":
        sync_configs(args.direction)
    elif args.category == "runs":
        sync_runs(args.direction)
    elif args.category == "autoresearch":
        sync_autoresearch(args.direction)


if __name__ == "__main__":
    main()

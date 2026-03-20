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
    return storage.Client()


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

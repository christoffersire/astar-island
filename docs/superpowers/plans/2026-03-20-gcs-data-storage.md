# GCS Data Storage Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Store all competition data in a GCS bucket with Python SDK + CLI for bidirectional sync between local machines, teammates, and GCP VMs.

**Architecture:** Single `gcs_data.py` module at project root provides SDK functions and an argparse CLI. A path mapping constant translates between local paths and GCS prefixes. A `gcp/setup_gcs.sh` script handles one-time bucket creation and IAM setup.

**Tech Stack:** `google-cloud-storage` Python SDK, `gsutil` CLI (for setup script), argparse

**Spec:** `docs/superpowers/specs/2026-03-20-gcs-data-storage-design.md`

---

### Task 1: Add dependency and setup script

**Files:**
- Modify: `requirements_tracks.txt`
- Create: `gcp/setup_gcs.sh`

- [ ] **Step 1: Add google-cloud-storage to requirements**

In `requirements_tracks.txt`, append:

```
google-cloud-storage>=2.14
```

- [ ] **Step 2: Create `gcp/setup_gcs.sh`**

```bash
#!/bin/bash
# One-time GCS bucket setup for Astar Island data.
# Usage: bash gcp/setup_gcs.sh <project-id> [teammate1@gmail.com ...]
set -euo pipefail

PROJECT_ID="${1:?Usage: $0 <project-id> [teammate@gmail.com ...]}"
shift
BUCKET_NAME="${GCS_BUCKET:-astar-island-data}"
LOCATION="europe-north1"

echo "Creating bucket gs://${BUCKET_NAME} in ${LOCATION}..."
gcloud storage buckets create "gs://${BUCKET_NAME}" \
    --project="$PROJECT_ID" \
    --location="$LOCATION" \
    --uniform-bucket-level-access \
    2>/dev/null || echo "Bucket already exists or name taken."

echo "Enabling object versioning..."
gcloud storage buckets update "gs://${BUCKET_NAME}" --versioning

echo "Setting lifecycle rule (delete non-current versions after 30 days)..."
cat > /tmp/lifecycle.json <<'LIFECYCLE'
{
  "rule": [
    {
      "action": {"type": "Delete"},
      "condition": {"isLive": false, "daysSinceNoncurrentTime": 30}
    }
  ]
}
LIFECYCLE
gcloud storage buckets update "gs://${BUCKET_NAME}" --lifecycle-file=/tmp/lifecycle.json
rm /tmp/lifecycle.json

# Grant compute service account objectAdmin on the bucket
SA=$(gcloud iam service-accounts list --project="$PROJECT_ID" \
    --filter="displayName:Compute Engine default" \
    --format="value(email)" | head -1)
if [ -n "$SA" ]; then
    echo "Granting objectAdmin to compute SA: $SA"
    gcloud storage buckets add-iam-policy-binding "gs://${BUCKET_NAME}" \
        --member="serviceAccount:$SA" \
        --role="roles/storage.objectAdmin"
fi

# Grant teammate access
for email in "$@"; do
    echo "Granting objectUser to $email"
    gcloud storage buckets add-iam-policy-binding "gs://${BUCKET_NAME}" \
        --member="user:$email" \
        --role="roles/storage.objectUser"
done

echo ""
echo "Done! Bucket gs://${BUCKET_NAME} is ready."
echo "Set GCS_BUCKET=${BUCKET_NAME} in your environment if using a non-default name."
```

- [ ] **Step 3: Make setup script executable**

Run: `chmod +x gcp/setup_gcs.sh`

- [ ] **Step 4: Commit**

```bash
git add requirements_tracks.txt gcp/setup_gcs.sh
git commit -m "feat: add GCS bucket setup script and google-cloud-storage dependency"
```

---

### Task 2: Core SDK — path mapping, client, upload/download

**Files:**
- Create: `gcs_data.py`
- Create: `tests/test_gcs_data.py`

- [ ] **Step 1: Write tests for path mapping and core functions**

```python
"""Tests for gcs_data module — path mapping, upload, download."""
import os
import json
import tempfile
import unittest
from unittest.mock import MagicMock, patch, PropertyMock

# Test path mapping (no GCS connection needed)
from gcs_data import local_to_gcs, gcs_to_local, PATH_MAPPINGS


class TestPathMapping(unittest.TestCase):
    def test_replay_local_to_gcs(self):
        local = "data/replays/abc-123/seed_0/replay_999.json"
        self.assertEqual(local_to_gcs(local), "replays/abc-123/seed_0/replay_999.json")

    def test_replay_gcs_to_local(self):
        gcs = "replays/abc-123/seed_0/replay_999.json"
        self.assertEqual(gcs_to_local(gcs), "data/replays/abc-123/seed_0/replay_999.json")

    def test_ground_truth_local_to_gcs(self):
        local = "data/ground_truth_cache.json"
        self.assertEqual(local_to_gcs(local), "ground_truth/ground_truth_cache.json")

    def test_config_local_to_gcs(self):
        local = "optimized_params_v2.json"
        self.assertEqual(local_to_gcs(local), "configs/optimized_params_v2.json")

    def test_config_gcs_to_local(self):
        gcs = "configs/family_bank.json"
        self.assertEqual(gcs_to_local(gcs), "family_bank.json")

    def test_runs_local_to_gcs(self):
        local = "data/runs/abc-123/seed_0.npy"
        self.assertEqual(local_to_gcs(local), "runs/abc-123/seed_0.npy")

    def test_autoresearch_local_to_gcs(self):
        local = "autoresearch/results.json"
        self.assertEqual(local_to_gcs(local), "autoresearch/results.json")


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_gcs_data.py -v`
Expected: FAIL — `gcs_data` module doesn't exist yet

- [ ] **Step 3: Implement path mapping and core upload/download**

Create `gcs_data.py`:

```python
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
    ("ground_truth/",  "data/"),
    ("runs/",          "data/runs/"),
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_gcs_data.py -v`
Expected: All path mapping tests PASS

- [ ] **Step 5: Commit**

```bash
git add gcs_data.py tests/test_gcs_data.py
git commit -m "feat: add gcs_data module with path mapping and upload/download"
```

---

### Task 3: Replay sync functions

**Files:**
- Modify: `gcs_data.py`
- Modify: `tests/test_gcs_data.py`

- [ ] **Step 1: Write tests for replay functions**

Append to `tests/test_gcs_data.py`:

```python
class TestUploadFile(unittest.TestCase):
    @patch("gcs_data._get_bucket")
    def test_upload_file_calls_blob_upload(self, mock_get_bucket):
        """upload_file should call blob.upload_from_filename with retry."""
        mock_blob = MagicMock()
        mock_get_bucket.return_value.blob.return_value = mock_blob

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            f.write(b'{"test": true}')
            tmp_path = f.name

        try:
            from gcs_data import upload_file, RETRY
            result = upload_file(tmp_path, "configs/test.json", metadata={"key": "val"})
            self.assertEqual(result, "configs/test.json")
            mock_blob.upload_from_filename.assert_called_once_with(tmp_path, retry=RETRY)
            self.assertEqual(mock_blob.metadata, {"key": "val"})
        finally:
            os.unlink(tmp_path)

    @patch("gcs_data._get_bucket")
    def test_upload_file_skips_missing(self, mock_get_bucket):
        """upload_file should return None for missing files."""
        from gcs_data import upload_file
        result = upload_file("/nonexistent/file.json", "test.json")
        self.assertIsNone(result)
        mock_get_bucket.return_value.blob.return_value.upload_from_filename.assert_not_called()


class TestDownloadFile(unittest.TestCase):
    @patch("gcs_data._get_bucket")
    def test_download_file_creates_parent_dirs(self, mock_get_bucket):
        """download_file should create parent directories."""
        mock_blob = MagicMock()
        mock_get_bucket.return_value.blob.return_value = mock_blob

        with tempfile.TemporaryDirectory() as tmpdir:
            local_path = os.path.join(tmpdir, "sub", "dir", "file.json")
            from gcs_data import download_file
            result = download_file("configs/test.json", local_path)
            self.assertEqual(result, local_path)
            self.assertTrue(os.path.isdir(os.path.join(tmpdir, "sub", "dir")))
            mock_blob.download_to_filename.assert_called_once()


class TestUploadReplays(unittest.TestCase):
    @patch("gcs_data.upload_file")
    def test_upload_replays_sets_metadata(self, mock_upload):
        """upload_replays should set round_id, seed_index, sim_seed metadata."""
        mock_upload.return_value = "replays/test-round/seed_0/replay_42.json"

        with tempfile.TemporaryDirectory() as tmpdir:
            round_id = "test-round-123"
            seed_dir = os.path.join(tmpdir, "seed_0")
            os.makedirs(seed_dir)
            with open(os.path.join(seed_dir, "replay_42.json"), "w") as f:
                json.dump({"test": True}, f)

            with patch("gcs_data.os.path.join", side_effect=os.path.join), \
                 patch("gcs_data.os.path.exists", return_value=True), \
                 patch("gcs_data.os.listdir") as mock_listdir, \
                 patch("gcs_data.os.path.isdir", return_value=True):
                mock_listdir.side_effect = [["seed_0"], ["replay_42.json"]]

                from gcs_data import upload_replays
                result = upload_replays(round_id)
                self.assertEqual(result["uploaded"], 1)
                self.assertEqual(result["failed"], 0)

                # Verify metadata was passed
                call_args = mock_upload.call_args
                metadata = call_args[1].get("metadata") or call_args[0][2]
                self.assertEqual(metadata["round_id"], round_id)
                self.assertEqual(metadata["sim_seed"], "42")


class TestListReplays(unittest.TestCase):
    @patch("gcs_data._get_client")
    def test_list_replays_filters_by_round(self, mock_get_client):
        """list_replays should query with round_id prefix."""
        mock_blob = MagicMock()
        mock_blob.name = "replays/abc-123/seed_0/replay_1.json"
        mock_blob.size = 1000
        mock_blob.updated = "2026-03-20"
        mock_blob.metadata = {"round_id": "abc-123"}

        client = MagicMock()
        mock_get_client.return_value = client
        client.list_blobs.return_value = [mock_blob]

        from gcs_data import list_replays
        results = list_replays(round_id="abc-123")
        client.list_blobs.assert_called_once()
        # Verify prefix includes round_id
        call_args = client.list_blobs.call_args
        self.assertIn("abc-123", call_args[1].get("prefix", call_args[0][1] if len(call_args[0]) > 1 else ""))
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["name"], "replays/abc-123/seed_0/replay_1.json")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_gcs_data.py::TestListReplays -v`
Expected: FAIL — functions don't exist yet

- [ ] **Step 3: Implement replay sync functions**

Append to `gcs_data.py` (before the `if __name__` block, which doesn't exist yet):

```python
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
```

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/test_gcs_data.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add gcs_data.py tests/test_gcs_data.py
git commit -m "feat: add replay upload/download/list functions to gcs_data"
```

---

### Task 4: Config, runs, autoresearch sync + sync_all

**Files:**
- Modify: `gcs_data.py`
- Modify: `tests/test_gcs_data.py`

- [ ] **Step 1: Write tests for sync functions**

Append to `tests/test_gcs_data.py`:

```python
class TestSyncConfigs(unittest.TestCase):
    def test_config_files_list_matches_spec(self):
        """CONFIG_FILES should contain the three files from the spec."""
        from gcs_data import CONFIG_FILES
        gcs_names = [gcs for gcs, _ in CONFIG_FILES]
        self.assertIn("configs/optimized_params_v2.json", gcs_names)
        self.assertIn("configs/calibrated_priors.json", gcs_names)
        self.assertIn("configs/family_bank.json", gcs_names)

    @patch("gcs_data.upload_file")
    def test_sync_configs_push_calls_upload_for_each(self, mock_upload):
        """sync_configs push should attempt to upload each config file."""
        mock_upload.return_value = "uploaded"
        from gcs_data import sync_configs, CONFIG_FILES
        result = sync_configs("push")
        # CONFIG_FILES (3) + ground_truth_cache (1) = 4 calls
        self.assertEqual(mock_upload.call_count, len(CONFIG_FILES) + 1)
        self.assertGreaterEqual(result["synced"], 1)

    @patch("gcs_data.download_file")
    def test_sync_configs_pull_calls_download(self, mock_download):
        """sync_configs pull should download each config file."""
        mock_download.return_value = "downloaded"
        from gcs_data import sync_configs, CONFIG_FILES
        result = sync_configs("pull")
        # CONFIG_FILES (3) + ground_truth_cache (1) = 4 calls
        self.assertEqual(mock_download.call_count, len(CONFIG_FILES) + 1)


class TestSyncRuns(unittest.TestCase):
    @patch("gcs_data.upload_file")
    @patch("gcs_data.os.listdir")
    @patch("gcs_data.os.path.isdir", return_value=True)
    @patch("gcs_data.os.path.exists", return_value=True)
    def test_sync_runs_push(self, mock_exists, mock_isdir, mock_listdir, mock_upload):
        """sync_runs push should upload all .npy files."""
        mock_listdir.side_effect = [["round-abc"], ["seed_0.npy", "seed_1.npy"]]
        mock_upload.return_value = "uploaded"
        from gcs_data import sync_runs
        result = sync_runs("push")
        self.assertEqual(result["synced"], 2)


class TestSyncAutoresearch(unittest.TestCase):
    @patch("gcs_data.upload_file")
    def test_sync_autoresearch_push(self, mock_upload):
        """sync_autoresearch push should upload results.json."""
        mock_upload.return_value = "uploaded"
        from gcs_data import sync_autoresearch
        result = sync_autoresearch("push")
        self.assertEqual(result["synced"], 1)
        mock_upload.assert_called_once()

    @patch("gcs_data.download_file", side_effect=Exception("not found"))
    def test_sync_autoresearch_pull_missing(self, mock_download):
        """sync_autoresearch pull should handle missing file gracefully."""
        from gcs_data import sync_autoresearch
        result = sync_autoresearch("pull")
        self.assertEqual(result["synced"], 0)


class TestSyncAll(unittest.TestCase):
    @patch("gcs_data.sync_configs")
    @patch("gcs_data.sync_runs")
    @patch("gcs_data.sync_autoresearch")
    @patch("gcs_data.os.path.exists", return_value=False)
    def test_sync_all_push_calls_all_categories(self, mock_exists, mock_auto, mock_runs, mock_configs):
        """sync_all push should call sync on configs, runs, autoresearch."""
        mock_configs.return_value = {"synced": 3, "skipped": 0}
        mock_runs.return_value = {"synced": 0}
        mock_auto.return_value = {"synced": 1}

        from gcs_data import sync_all
        result = sync_all("push")
        mock_configs.assert_called_once_with("push")
        mock_runs.assert_called_once_with("push")
        mock_auto.assert_called_once_with("push")
        self.assertIn("configs", result)
        self.assertIn("runs", result)
        self.assertIn("autoresearch", result)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_gcs_data.py::TestSyncConfigs -v`
Expected: PASS (CONFIG_FILES already defined). Run `TestSyncAll` — FAIL (functions missing).

- [ ] **Step 3: Implement sync functions**

Append to `gcs_data.py`:

```python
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
        # List all round prefixes and download each
        client = _get_client()
        blobs = list(client.list_blobs(BUCKET_NAME, prefix="replays/", delimiter="/"))
        # Get unique round_ids from blob prefixes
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
```

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/test_gcs_data.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add gcs_data.py tests/test_gcs_data.py
git commit -m "feat: add sync_configs, sync_runs, sync_autoresearch, sync_all"
```

---

### Task 5: CLI layer

**Files:**
- Modify: `gcs_data.py`
- Modify: `tests/test_gcs_data.py`

- [ ] **Step 1: Write test for CLI argument parsing**

Append to `tests/test_gcs_data.py`:

```python
class TestCLI(unittest.TestCase):
    def test_parse_push_replays(self):
        from gcs_data import build_parser
        parser = build_parser()
        args = parser.parse_args(["push", "replays", "--round", "abc-123"])
        self.assertEqual(args.direction, "push")
        self.assertEqual(args.category, "replays")
        self.assertEqual(args.round, "abc-123")

    def test_parse_pull_all(self):
        from gcs_data import build_parser
        parser = build_parser()
        args = parser.parse_args(["pull", "all"])
        self.assertEqual(args.direction, "pull")
        self.assertEqual(args.category, "all")

    def test_parse_list_replays(self):
        from gcs_data import build_parser
        parser = build_parser()
        args = parser.parse_args(["list", "replays", "--round", "abc-123"])
        self.assertEqual(args.direction, "list")
        self.assertEqual(args.category, "replays")
        self.assertEqual(args.round, "abc-123")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_gcs_data.py::TestCLI -v`
Expected: FAIL — `build_parser` doesn't exist

- [ ] **Step 3: Implement CLI**

Append to `gcs_data.py`:

```python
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
```

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/test_gcs_data.py -v`
Expected: All PASS

- [ ] **Step 5: Commit**

```bash
git add gcs_data.py tests/test_gcs_data.py
git commit -m "feat: add CLI layer to gcs_data (push/pull/list commands)"
```

---

### Task 6: Integrate with fetch_replays.py

**Files:**
- Modify: `fetch_replays.py`

- [ ] **Step 1: Add `--upload` flag to argparse**

In `fetch_replays.py`, in the `main()` function, after line 146 (`args.delay` argument), add:

```python
    parser.add_argument("--upload", action="store_true",
                        help="Upload replays to GCS after fetching")
```

- [ ] **Step 2: Add upload call after distribution building**

After line 233 (the `np.save` call for `distribution.npy`), add the upload logic. At the end of `main()`, before `print("\nDone!")` (line 238), add:

```python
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
```

- [ ] **Step 3: Test the flag parses without error**

Run: `python fetch_replays.py --help`
Expected: Shows `--upload` in the help output

- [ ] **Step 4: Commit**

```bash
git add fetch_replays.py
git commit -m "feat: add --upload flag to fetch_replays.py for GCS sync"
```

---

### Task 7: Update deploy_and_run_tracks.sh

**Files:**
- Modify: `gcp/deploy_and_run_tracks.sh`

- [ ] **Step 1: Add data/autoresearch to scp exclude list**

In `gcp/deploy_and_run_tracks.sh`, change line 49 from:

```bash
    --exclude='*.pyc,__pycache__,.claude,.git,.idea' \
```

to:

```bash
    --exclude='*.pyc,__pycache__,.claude,.git,.idea,data,autoresearch/results.json' \
```

- [ ] **Step 2: Change pip install to use requirements file**

Change line 41 from:

```bash
        pip install numpy scipy scikit-learn catboost shap lightgbm requests
```

to:

```bash
        pip install -r ~/astar-island/requirements_tracks.txt
```

Note: The requirements file won't be on the VM at this point during first-time setup. Fix by splitting: install base deps first, then after scp, install from requirements. Update the install block to:

```bash
        pip install --upgrade pip numpy requests
    "
fi

echo ""
echo "Uploading code..."
# Upload the project (exclude large dirs, data, worktrees, etc.)
gcloud compute scp --recurse \
    --exclude='*.pyc,__pycache__,.claude,.git,.idea,data,autoresearch/results.json' \
    "$(dirname "$0")/.." "$VM_NAME":~/astar-island/ \
    --zone="$ZONE" --project="$PROJECT_ID"

echo "Installing full dependencies from requirements..."
gcloud compute ssh "$VM_NAME" --zone="$ZONE" --project="$PROJECT_ID" --command="
    source ~/venv/bin/activate
    pip install -r ~/astar-island/requirements_tracks.txt
"
```

- [ ] **Step 3: Add GCS data pull after code upload**

After the scp and pip install blocks, before launching tracks, add:

```bash
echo "Pulling data from GCS..."
gcloud compute ssh "$VM_NAME" --zone="$ZONE" --project="$PROJECT_ID" --command="
    cd ~/astar-island
    source ~/venv/bin/activate
    python gcs_data.py pull all
"
```

- [ ] **Step 4: Add results push after completion instructions**

In the "To download results" echo block at the end, add an alternative:

```bash
echo "To push results to GCS from VM:"
echo "  gcloud compute ssh $VM_NAME --zone=$ZONE --project=$PROJECT_ID -- 'cd ~/astar-island && source ~/venv/bin/activate && python gcs_data.py push runs && python gcs_data.py push configs'"
```

- [ ] **Step 5: Commit**

```bash
git add gcp/deploy_and_run_tracks.sh
git commit -m "feat: update deploy script to use GCS for data sync instead of scp"
```

---

### Task 8: Write documentation

**Files:**
- Create: `docs/gcs-data.md`

- [ ] **Step 1: Create `docs/gcs-data.md`**

```markdown
# GCS Data Storage

Competition data is stored in a GCS bucket for sharing between teammates and GCP VMs.

## Quick Start

### First-time setup

1. Authenticate with GCP:
   ```bash
   gcloud auth application-default login
   ```

2. Create the bucket (one person does this once):
   ```bash
   bash gcp/setup_gcs.sh <your-gcp-project-id> teammate@gmail.com
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements_tracks.txt
   ```

### Pull all data

```bash
python gcs_data.py pull all
```

### Push after fetching replays

```bash
python fetch_replays.py --n-replays 100 --upload
# or manually:
python gcs_data.py push replays
```

## CLI Reference

```bash
# Push/pull by category
python gcs_data.py push replays                    # push all replays
python gcs_data.py push replays --round <id>       # push one round
python gcs_data.py pull replays --round <id>       # pull one round
python gcs_data.py push runs                       # push predictions
python gcs_data.py pull runs                       # pull predictions
python gcs_data.py push configs                    # push config files
python gcs_data.py pull configs                    # pull config files
python gcs_data.py push autoresearch               # push experiment results
python gcs_data.py pull autoresearch               # pull experiment results
python gcs_data.py push all                        # push everything
python gcs_data.py pull all                        # pull everything

# List available data
python gcs_data.py list replays                    # list all replays
python gcs_data.py list replays --round <id>       # list replays for a round
```

## Bucket Structure

```
gs://astar-island-data/
  replays/{round_id}/seed_{n}/replay_{sim_seed}.json
  replays/{round_id}/seed_{n}/distribution.npy
  ground_truth/ground_truth_cache.json
  runs/{round_id}/seed_{n}.npy
  configs/optimized_params_v2.json
  configs/calibrated_priors.json
  configs/family_bank.json
  autoresearch/results.json
```

## Path Mapping

GCS paths map to local paths as follows:

| GCS path | Local path |
|----------|------------|
| `replays/...` | `data/replays/...` |
| `ground_truth/ground_truth_cache.json` | `data/ground_truth_cache.json` |
| `runs/{round_id}/seed_{n}.npy` | `data/runs/{round_id}/seed_{n}.npy` |
| `configs/optimized_params_v2.json` | `./optimized_params_v2.json` |
| `configs/calibrated_priors.json` | `./calibrated_priors.json` |
| `configs/family_bank.json` | `./family_bank.json` |
| `autoresearch/results.json` | `./autoresearch/results.json` |

## SDK Usage

```python
from gcs_data import upload_replays, download_replays, list_replays
from gcs_data import sync_configs, sync_runs, sync_all

# Upload replays for a specific round
upload_replays("36e581f1-73f8-453f-ab98-cbe3052b701b")

# Download replays for a round, seed 0 only
download_replays("36e581f1-73f8-453f-ab98-cbe3052b701b", seed_index=0)

# List what's in the bucket
replays = list_replays(round_id="36e581f1")

# Sync config files
sync_configs("pull")

# Sync everything
sync_all("pull")
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `GCS_BUCKET` | `astar-island-data` | Bucket name |

## On GCP VMs

VMs authenticate automatically via their service account (set up by `setup_gcs.sh`). After deploying code with `deploy_and_run_tracks.sh`, data is pulled from GCS automatically.

## Adding New Data Categories

1. Add the path mapping to `PATH_MAPPINGS` or a specific entry in `gcs_data.py`
2. Add a `sync_<category>` function if needed
3. Wire it into `sync_all` and the CLI parser
4. Update this doc
```

- [ ] **Step 2: Commit**

```bash
git add docs/gcs-data.md
git commit -m "docs: add GCS data storage documentation"
```

---

### Task 9: End-to-end smoke test

**Files:**
- No new files

- [ ] **Step 1: Verify CLI help works**

Run: `python gcs_data.py --help`
Expected: Shows push/pull/list commands with categories

- [ ] **Step 2: Verify path mapping tests pass**

Run: `python -m pytest tests/test_gcs_data.py -v`
Expected: All tests PASS

- [ ] **Step 3: Verify fetch_replays --upload flag parses**

Run: `python fetch_replays.py --help | grep upload`
Expected: Shows `--upload` option

- [ ] **Step 4: Verify setup script is executable**

Run: `ls -la gcp/setup_gcs.sh`
Expected: Shows executable permissions

- [ ] **Step 5: Final commit with all changes**

```bash
git status
# If any uncommitted changes remain, stage specific files:
git add gcs_data.py tests/test_gcs_data.py gcp/ docs/ requirements_tracks.txt fetch_replays.py
git commit -m "chore: final cleanup for GCS data storage"
```

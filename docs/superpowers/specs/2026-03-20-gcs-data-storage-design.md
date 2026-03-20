# GCS Data Storage for Astar Island

**Date:** 2026-03-20
**Status:** Approved

## Problem

Competition data (3.6 GB replays, ground truth, configs, predictions) lives only on local machines. It's gitignored, can't be shared between teammates, and gets manually `scp`'d to GCP VMs. This is fragile and doesn't scale.

## Solution

A single GCS bucket with structured prefixes, object metadata, and a Python module (`gcs_data.py`) providing both SDK functions and a CLI for bidirectional sync.

## Bucket

**Name:** Configurable via `GCS_BUCKET` env var. Default: `astar-island-data`. Falls back to `{project_id}-astar-island-data` if taken.

**Location:** `europe-north1` (same region as CPU VM).

**Versioning:** Enabled. Protects config files from accidental overwrites.

### Prefix structure

```
replays/{round_id}/seed_{n}/replay_{sim_seed}.json
replays/{round_id}/seed_{n}/distribution.npy
ground_truth/ground_truth_cache.json
runs/{round_id}/seed_{n}.npy
configs/optimized_params_v2.json
configs/calibrated_priors.json
configs/family_bank.json
autoresearch/results.json
```

### Object metadata (on replay files)

| Key           | Value                  |
|---------------|------------------------|
| `round_id`    | UUID of the round      |
| `seed_index`  | 0-4                    |
| `sim_seed`    | Simulation seed        |
| `uploaded_by` | Machine/user identifier|
| `uploaded_at` | ISO 8601 timestamp     |

### Local mirror

The local `data/` directory mirrors the bucket structure. Small config files also remain in git. Heavy replay data is gitignored and bucket-only.

## Python module: `gcs_data.py`

Single file at project root. Two layers.

### SDK layer (for programmatic use)

```python
upload_file(local_path, gcs_path, metadata=None)
download_file(gcs_path, local_path)
upload_replays(round_id, seed_index=None)
download_replays(round_id, seed_index=None)
list_replays(round_id=None, seed_index=None)
sync_configs()
sync_all(direction="push" | "pull")
```

- `upload_replays` / `download_replays` — operate on all replays for a round, or a specific seed. `upload_replays` automatically sets metadata from the file content.
- `list_replays` — returns available replays filtered by round/seed. Reads metadata.
- `sync_configs` — pushes or pulls all config files (`optimized_params_v2.json`, `calibrated_priors.json`, `family_bank.json`).
- `sync_all` — full bidirectional sync of all data categories.

### CLI layer (for manual use and VM scripts)

```bash
python gcs_data.py push replays                    # push all replays
python gcs_data.py push replays --round <id>       # push one round
python gcs_data.py pull replays --round <id>       # pull one round
python gcs_data.py pull all                        # pull everything
python gcs_data.py push configs                    # push config files
python gcs_data.py list replays                    # list available replays
python gcs_data.py list replays --round <id>       # list replays for a round
```

### Auth

Uses `google.auth.default()`:
- **Locally:** works with `gcloud auth application-default login`
- **On GCP VMs:** uses the VM's default service account (already has `--scopes=cloud-platform`)

Bucket name from `GCS_BUCKET` env var, defaulting to `astar-island-data`.

### Dependencies

Adds `google-cloud-storage` to `requirements_tracks.txt`.

## Integration with existing scripts

### `fetch_replays.py`

After fetching replays and computing `distribution.npy`, auto-upload to GCS when `--upload` flag is passed:

```python
from gcs_data import upload_replays
upload_replays(round_id, seed_index)
```

Opt-in only. No upload without the flag.

### `gcp/deploy_and_run_tracks.sh`

Replace `gcloud compute scp` data transfers with:

```bash
python gcs_data.py pull all
```

at VM startup. Results pushed back after completion with:

```bash
python gcs_data.py push runs
python gcs_data.py push configs
```

### No changes to pipeline or predictors

`pipeline.py`, `bayesian_predictor.py`, `markov_predictor.py`, etc. continue reading from local `data/`. The bucket is a sync layer, not a runtime dependency.

## GCS setup script: `gcp/setup_gcs.sh`

Handles one-time infrastructure setup:

1. Creates the bucket in `europe-north1`
2. Enables object versioning
3. Grants the default compute service account `roles/storage.admin`
4. Accepts teammate email arguments to grant `roles/storage.objectUser`

Usage:

```bash
bash gcp/setup_gcs.sh [teammate1@gmail.com teammate2@gmail.com ...]
```

## Conflict handling

- **Replays:** No conflicts. Sim seeds are unique, files are append-only.
- **Distributions:** Deterministic given the same replays. Safe to overwrite.
- **Runs:** Per-round, written once per submission.
- **Configs:** Object versioning protects against accidental overwrites. Last write wins, but previous versions are recoverable.

## Documentation

`docs/gcs-data.md` covering:

- Bucket structure and conventions
- Setup instructions for new teammates and VMs
- CLI usage examples
- How to add new data categories

## Files to create/modify

| File | Action |
|------|--------|
| `gcs_data.py` | Create — SDK + CLI module |
| `gcp/setup_gcs.sh` | Create — bucket setup script |
| `docs/gcs-data.md` | Create — user documentation |
| `requirements_tracks.txt` | Modify — add `google-cloud-storage` |
| `fetch_replays.py` | Modify — add `--upload` flag |
| `gcp/deploy_and_run_tracks.sh` | Modify — replace `scp` with GCS pull/push |

# GCS Data Storage for Astar Island

**Date:** 2026-03-20
**Status:** Approved

## Problem

Competition data (3.6 GB replays, ground truth, configs, predictions) lives only on local machines. It's gitignored, can't be shared between teammates, and gets manually `scp`'d to GCP VMs. This is fragile and doesn't scale.

## Solution

A single GCS bucket with structured prefixes, object metadata, and a Python module (`gcs_data.py`) providing both SDK functions and a CLI for bidirectional sync.

## Bucket

**Name:** Configurable via `GCS_BUCKET` env var. Default: `astar-island-data`. Only `gcp/setup_gcs.sh` creates the bucket — `gcs_data.py` never creates buckets.

**Location:** `europe-north1` (same region as CPU VM).

**Versioning:** Enabled. Protects config files from accidental overwrites.

**Lifecycle rule:** Delete non-current object versions after 30 days to control storage costs.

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

### Local-to-GCS path mapping

Config files live at the project root locally but under `configs/` in GCS. The mapping is:

| GCS path | Local path |
|----------|------------|
| `replays/...` | `data/replays/...` |
| `ground_truth/ground_truth_cache.json` | `data/ground_truth_cache.json` |
| `runs/{round_id}/seed_{n}.npy` | `data/runs/{round_id}/seed_{n}.npy` |
| `configs/optimized_params_v2.json` | `./optimized_params_v2.json` (project root) |
| `configs/calibrated_priors.json` | `./calibrated_priors.json` (project root) |
| `configs/family_bank.json` | `./family_bank.json` (project root) |
| `autoresearch/results.json` | `./autoresearch/results.json` |

Note: `sync_autoresearch` only syncs `results.json` (experiment outputs), not code files like `coordinator.py` or `experiment.py` which travel with `scp`. The file may not exist until the first autoresearch run.

Note: `optimized_params_v2.json` may also exist under `data/` as a stale copy. The canonical location is the project root.

This mapping is defined once in `gcs_data.py` as a constant and used by all sync functions.

### Object metadata (on replay files)

| Key           | Value                  |
|---------------|------------------------|
| `round_id`    | UUID of the round      |
| `seed_index`  | 0-4                    |
| `sim_seed`    | Simulation seed        |
| `uploaded_by` | Machine/user identifier|
| `uploaded_at` | ISO 8601 timestamp     |

## Python module: `gcs_data.py`

Single file at project root. Two layers.

### SDK layer (for programmatic use)

```python
upload_file(local_path, gcs_path, metadata=None)
download_file(gcs_path, local_path)
upload_replays(round_id, seed_index=None)
download_replays(round_id, seed_index=None)
list_replays(round_id=None, seed_index=None)
sync_configs(direction)       # direction: "push" or "pull"
sync_runs(direction)          # direction: "push" or "pull"
sync_autoresearch(direction)  # direction: "push" or "pull"
sync_all(direction)           # direction: "push" or "pull"
```

- `upload_replays` / `download_replays` — operate on all replays for a round, or a specific seed. `upload_replays` automatically sets metadata from the file content.
- `list_replays` — returns available replays filtered by round/seed. Reads metadata.
- `sync_configs` — pushes or pulls config files. Skips files that don't exist locally (e.g., `calibrated_priors.json` before first calibration run).
- `sync_runs` — pushes or pulls prediction outputs.
- `sync_autoresearch` — pushes or pulls autoresearch results.
- `sync_all` — syncs all data categories in sequence.

### Error handling

- Uses resumable uploads for files > 5 MB (GCS SDK default).
- Retries transient errors (5xx, connection reset) up to 3 times with exponential backoff.
- On partial failure during batch operations (e.g., `sync_all`), logs failures and continues with remaining files. Returns a summary of successes/failures.
- Skips missing local files on push without erroring (warns to stderr).

### CLI layer (for manual use and VM scripts)

```bash
python gcs_data.py push replays                    # push all replays
python gcs_data.py push replays --round <id>       # push one round
python gcs_data.py pull replays --round <id>       # pull one round
python gcs_data.py push runs                       # push prediction outputs
python gcs_data.py pull runs                       # pull prediction outputs
python gcs_data.py push autoresearch               # push autoresearch results
python gcs_data.py pull autoresearch               # pull autoresearch results
python gcs_data.py push configs                    # push config files
python gcs_data.py pull configs                    # pull config files
python gcs_data.py push all                        # push everything
python gcs_data.py pull all                        # pull everything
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

The existing `gcloud compute scp` remains for **code deployment** (Python scripts, shell scripts). Add `data` and `autoresearch` to the `scp` exclude list to avoid redundant multi-GB uploads. Add GCS data sync commands alongside it:

```bash
# After code is deployed via scp, pull data from GCS:
python gcs_data.py pull all
```

After track execution completes, push results back:

```bash
python gcs_data.py push runs
python gcs_data.py push configs
```

Also update the deploy script's `pip install` to use `pip install -r requirements_tracks.txt` instead of the hardcoded package list, so `google-cloud-storage` is installed automatically.

### No changes to pipeline or predictors

`pipeline.py`, `bayesian_predictor.py`, `markov_predictor.py`, etc. continue reading from local `data/` and project root. The bucket is a sync layer, not a runtime dependency.

## GCS setup script: `gcp/setup_gcs.sh`

Handles one-time infrastructure setup:

1. Creates the bucket in `europe-north1`
2. Enables object versioning
3. Sets lifecycle rule: delete non-current versions after 30 days
4. Grants the default compute service account `roles/storage.objectAdmin` on the specific bucket
5. Accepts teammate email arguments to grant `roles/storage.objectUser` on the specific bucket

Usage:

```bash
bash gcp/setup_gcs.sh [teammate1@gmail.com teammate2@gmail.com ...]
```

## Conflict handling

- **Replays:** No conflicts. Sim seeds are unique, files are append-only.
- **Distributions:** Deterministic given the same replays. Safe to overwrite.
- **Runs:** Per-round, written once per submission.
- **Configs:** Object versioning protects against accidental overwrites. Last write wins, but previous versions are recoverable via `gsutil ls -la` + `gsutil cp`.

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
| `gcp/deploy_and_run_tracks.sh` | Modify — add `data,autoresearch` to `scp` exclude list, add GCS pull/push alongside existing `scp`, switch to `pip install -r requirements_tracks.txt` |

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

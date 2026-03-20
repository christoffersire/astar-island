#!/bin/bash
set -euo pipefail
cd ~/astar-island
source ~/venv/bin/activate
export AINM_TOKEN="${AINM_TOKEN:?Set AINM_TOKEN first}"
echo "=== Starting calibration sweep ==="
echo "Workers: $(nproc)"
echo "Time: $(date)"
python3 calibrate_from_replays.py \
    --workers "$(nproc)" \
    --candidates 10000 \
    --sim-runs 50 \
    2>&1 | tee calibration_log_$(date +%Y%m%d_%H%M%S).txt
echo "=== Calibration complete ==="

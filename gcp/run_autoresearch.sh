#!/bin/bash
set -euo pipefail
cd ~/astar-island
source ~/venv/bin/activate
export AINM_TOKEN="${AINM_TOKEN:?Set AINM_TOKEN first}"
echo "=== Starting autoresearch loop ==="
echo "GPU: $(python3 -c 'import jax; print(jax.devices())')"
echo "Time: $(date)"
python3 autoresearch/coordinator.py \
    --n 200 \
    --timeout 300 \
    2>&1 | tee autoresearch_log_$(date +%Y%m%d_%H%M%S).txt
echo "=== Autoresearch complete ==="

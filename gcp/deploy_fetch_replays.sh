#!/bin/bash
# Deploy replay fetcher(s) to GCP VMs.
# Each VM uses a different AINM_TOKEN to maximize throughput (rate limit is per-token).
#
# Usage:
#   # Single token (1 VM, ~5,400 replays/hour):
#   AINM_TOKEN="your_jwt" bash gcp/deploy_fetch_replays.sh <project-id>
#
#   # Multiple tokens (1 VM per token, parallel):
#   AINM_TOKENS="token1,token2,token3" bash gcp/deploy_fetch_replays.sh <project-id>
#
# Target: 500 replays per seed (up from current ~88 average).
# Results are uploaded to GCS automatically. VMs auto-delete when done.
set -euo pipefail

PROJECT_ID="${1:?Usage: AINM_TOKEN=... $0 <project-id> [zone]}"
ZONE="${2:-europe-north1-b}"
MACHINE_TYPE="e2-small"  # Minimal — just HTTP requests
TARGET_REPLAYS=500

# Support multiple tokens via comma-separated AINM_TOKENS, or single AINM_TOKEN
if [ -n "${AINM_TOKENS:-}" ]; then
    IFS=',' read -ra TOKENS <<< "$AINM_TOKENS"
elif [ -n "${AINM_TOKEN:-}" ]; then
    TOKENS=("$AINM_TOKEN")
else
    echo "ERROR: Set AINM_TOKEN or AINM_TOKENS (comma-separated) environment variable"
    echo "  Get tokens from browser cookies at app.ainm.no (access_token)"
    exit 1
fi

NUM_VMS=${#TOKENS[@]}
echo "============================================================"
echo "  DEPLOYING ${NUM_VMS} REPLAY FETCHER VM(s)"
echo "  Target: ${TARGET_REPLAYS} replays per seed"
echo "  Machine: ${MACHINE_TYPE} in ${ZONE}"
echo "============================================================"

for i in "${!TOKENS[@]}"; do
    VM_NAME="astar-replay-fetcher-${i}"
    TOKEN="${TOKENS[$i]}"

    echo ""
    echo "--- VM ${i}: ${VM_NAME} ---"

    # Create VM if needed
    if gcloud compute instances describe "$VM_NAME" --zone="$ZONE" --project="$PROJECT_ID" &>/dev/null; then
        echo "VM already exists. Reusing..."
    else
        echo "Creating VM..."
        gcloud compute instances create "$VM_NAME" \
            --project="$PROJECT_ID" \
            --zone="$ZONE" \
            --machine-type="$MACHINE_TYPE" \
            --image-family=debian-12 \
            --image-project=debian-cloud \
            --boot-disk-size=20GB \
            --boot-disk-type=pd-ssd \
            --scopes=cloud-platform

        echo "Waiting for VM to be ready..."
        sleep 30

        echo "Installing dependencies..."
        gcloud compute ssh "$VM_NAME" --zone="$ZONE" --project="$PROJECT_ID" --command="
            sudo apt-get update -qq
            sudo apt-get install -y -qq python3-pip python3-venv
            python3 -m venv ~/venv
            source ~/venv/bin/activate
            pip install --upgrade pip numpy requests
        "
    fi

    echo "Uploading code..."
    gcloud compute scp --recurse \
        --exclude='*.pyc,__pycache__,.claude,.git,.idea,data,autoresearch/results.json,tests' \
        "$(dirname "$0")/.." "$VM_NAME":~/astar-island/ \
        --zone="$ZONE" --project="$PROJECT_ID"

    echo "Installing google-cloud-storage..."
    gcloud compute ssh "$VM_NAME" --zone="$ZONE" --project="$PROJECT_ID" --command="
        source ~/venv/bin/activate
        pip install -q google-cloud-storage
    "

    echo "Launching replay fetcher in background..."
    gcloud compute ssh "$VM_NAME" --zone="$ZONE" --project="$PROJECT_ID" --command="
        cd ~/astar-island
        source ~/venv/bin/activate
        export AINM_TOKEN='${TOKEN}'

        # Fetch replays and upload to GCS, then auto-delete VM
        nohup bash -c '
            python fetch_replays.py --n-replays ${TARGET_REPLAYS} --seeds 5 --delay 0.6 --upload > fetch_replays.log 2>&1
            echo \"Fetch complete at \$(date)\" >> fetch_replays.log

            # Self-delete the VM when done
            echo \"Auto-deleting VM...\" >> fetch_replays.log
            gcloud compute instances delete ${VM_NAME} --zone=${ZONE} --project=${PROJECT_ID} --quiet
        ' > /dev/null 2>&1 &
        echo 'Fetcher launched in background. VM will auto-delete when done.'
    "

    echo "VM ${VM_NAME} is fetching replays."
done

echo ""
echo "============================================================"
echo "  ${NUM_VMS} FETCHER(s) RUNNING"
echo "============================================================"
echo ""
echo "Target: ${TARGET_REPLAYS} replays per seed across 8 rounds × 5 seeds"
echo "VMs will auto-delete when done."
echo ""
echo "To monitor:"
for i in "${!TOKENS[@]}"; do
    echo "  gcloud compute ssh astar-replay-fetcher-${i} --zone=$ZONE --project=$PROJECT_ID -- 'tail -f ~/astar-island/fetch_replays.log'"
done
echo ""
echo "To check GCS after completion:"
echo "  python gcs_data.py list replays"
echo ""
echo "To manually delete VMs:"
for i in "${!TOKENS[@]}"; do
    echo "  gcloud compute instances delete astar-replay-fetcher-${i} --zone=$ZONE --project=$PROJECT_ID --quiet"
done

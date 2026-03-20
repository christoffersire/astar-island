#!/bin/bash
# Deploy and run all tracks on GCP CPU VM.
# Usage: ./gcp/deploy_and_run_tracks.sh <project-id> [zone]
set -euo pipefail

PROJECT_ID="${1:?Usage: $0 <project-id> [zone]}"
ZONE="${2:-europe-north1-b}"
VM_NAME="astar-tracks"
MACHINE_TYPE="c3-highcpu-44"  # 44 vCPUs — enough for 5 parallel tracks

echo "============================================================"
echo "  DEPLOYING ALL TRACKS TO GCP"
echo "  VM: $VM_NAME ($MACHINE_TYPE) in $ZONE"
echo "============================================================"

# Check if VM exists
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
        --boot-disk-size=100GB \
        --boot-disk-type=pd-ssd \
        --scopes=cloud-platform

    echo "Waiting for VM to be ready..."
    sleep 30

    echo "Installing dependencies..."
    gcloud compute ssh "$VM_NAME" --zone="$ZONE" --project="$PROJECT_ID" --command="
        sudo apt-get update -qq
        sudo apt-get install -y -qq python3-pip python3-venv python3-dev
        python3 -m venv ~/venv
        source ~/venv/bin/activate
        pip install --upgrade pip
        pip install numpy scipy scikit-learn catboost shap lightgbm requests
    "
fi

echo ""
echo "Uploading code..."
# Upload the project (exclude large dirs, worktrees, etc.)
gcloud compute scp --recurse \
    --exclude='*.pyc,__pycache__,.claude,.git,.idea' \
    "$(dirname "$0")/.." "$VM_NAME":~/astar-island/ \
    --zone="$ZONE" --project="$PROJECT_ID"

echo ""
echo "Launching all tracks in parallel on VM..."
gcloud compute ssh "$VM_NAME" --zone="$ZONE" --project="$PROJECT_ID" --command="
    cd ~/astar-island
    source ~/venv/bin/activate
    chmod +x run_all_tracks.sh
    nohup ./run_all_tracks.sh results_gcp > run_all.log 2>&1 &
    echo 'Tracks launched in background. PID: \$!'
    echo 'Monitor with: tail -f ~/astar-island/results_gcp/track_*.log'
"

echo ""
echo "============================================================"
echo "  TRACKS RUNNING ON GCP"
echo "============================================================"
echo ""
echo "To monitor:"
echo "  gcloud compute ssh $VM_NAME --zone=$ZONE --project=$PROJECT_ID -- 'tail -f ~/astar-island/results_gcp/track_*.log'"
echo ""
echo "To check status:"
echo "  gcloud compute ssh $VM_NAME --zone=$ZONE --project=$PROJECT_ID -- 'cat ~/astar-island/run_all.log'"
echo ""
echo "To download results:"
echo "  gcloud compute scp --recurse $VM_NAME:~/astar-island/results_gcp/ ./results_gcp/ --zone=$ZONE --project=$PROJECT_ID"
echo ""
echo "To delete VM when done:"
echo "  gcloud compute instances delete $VM_NAME --zone=$ZONE --project=$PROJECT_ID"

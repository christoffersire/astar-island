#!/bin/bash
set -euo pipefail
PROJECT_ID="${1:?Usage: $0 <project-id>}"
ZONE="europe-north1-b"
VM_NAME="astar-calibration-cpu"
MACHINE_TYPE="c3-highcpu-176"

echo "Creating VM: $VM_NAME ($MACHINE_TYPE) in $ZONE..."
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
    sudo apt-get install -y -qq python3-pip python3-venv git
    python3 -m venv ~/venv
    source ~/venv/bin/activate
    pip install numpy lightgbm scipy
"

echo "VM ready. To connect:"
echo "  gcloud compute ssh $VM_NAME --zone=$ZONE --project=$PROJECT_ID"
echo "To copy code:"
echo "  gcloud compute scp --recurse . $VM_NAME:~/astar-island/ --zone=$ZONE --project=$PROJECT_ID"
echo "To delete when done:"
echo "  gcloud compute instances delete $VM_NAME --zone=$ZONE --project=$PROJECT_ID"

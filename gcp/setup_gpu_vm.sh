#!/bin/bash
set -euo pipefail
PROJECT_ID="${1:?Usage: $0 <project-id>}"
ZONE="europe-west4-a"
VM_NAME="astar-gpu-sim"
MACHINE_TYPE="g2-standard-16"
ACCELERATOR="type=nvidia-l4,count=1"

echo "Creating GPU VM: $VM_NAME ($MACHINE_TYPE + L4) in $ZONE..."
gcloud compute instances create "$VM_NAME" \
    --project="$PROJECT_ID" \
    --zone="$ZONE" \
    --machine-type="$MACHINE_TYPE" \
    --accelerator="$ACCELERATOR" \
    --maintenance-policy=TERMINATE \
    --image-family=common-cu124-debian-12 \
    --image-project=deeplearning-platform-release \
    --boot-disk-size=200GB \
    --boot-disk-type=pd-ssd \
    --scopes=cloud-platform \
    --metadata="install-nvidia-driver=True"

echo "Waiting for VM and driver installation..."
sleep 120

echo "Installing JAX with CUDA support..."
gcloud compute ssh "$VM_NAME" --zone="$ZONE" --project="$PROJECT_ID" --command="
    python3 -m venv ~/venv
    source ~/venv/bin/activate
    pip install --upgrade pip
    pip install 'jax[cuda12]' numpy lightgbm scipy
    python3 -c 'import jax; print(f\"JAX devices: {jax.devices()}\"); assert len(jax.devices()) > 0'
"

echo "GPU VM ready. To connect:"
echo "  gcloud compute ssh $VM_NAME --zone=$ZONE --project=$PROJECT_ID"
echo "To copy code:"
echo "  gcloud compute scp --recurse . $VM_NAME:~/astar-island/ --zone=$ZONE --project=$PROJECT_ID"
echo "To delete when done:"
echo "  gcloud compute instances delete $VM_NAME --zone=$ZONE --project=$PROJECT_ID"

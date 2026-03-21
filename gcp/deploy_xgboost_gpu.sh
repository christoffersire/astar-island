#!/bin/bash
# Deploy GPU VM for XGBoost entropy-weighted training.
# Usage: bash gcp/deploy_xgboost_gpu.sh [zone]
set -euo pipefail

PROJECT_ID="ai-nm26osl-1799"
ZONE="${1:-europe-west4-a}"
VM_NAME="astar-xgb-0"
MACHINE_TYPE="g2-standard-16"
ACCELERATOR="type=nvidia-l4,count=1"

echo "============================================================"
echo "  DEPLOYING XGBOOST GPU TRAINING VM"
echo "  VM: $VM_NAME ($MACHINE_TYPE + L4) in $ZONE"
echo "============================================================"

LOCAL_DIR="$(cd "$(dirname "$0")/.." && pwd)"

if gcloud compute instances describe "$VM_NAME" --zone="$ZONE" --project="$PROJECT_ID" &>/dev/null; then
    echo "VM already exists. Reusing..."
else
    echo "Creating GPU VM..."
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

    echo "Waiting for VM + driver install..."
    sleep 120

    echo "Installing dependencies..."
    gcloud compute ssh "$VM_NAME" --zone="$ZONE" --project="$PROJECT_ID" --command="
        python3 -m venv ~/venv
        source ~/venv/bin/activate
        pip install --upgrade pip
        pip install xgboost numpy scipy scikit-learn google-cloud-storage requests
    "
fi

echo "Uploading code..."
tar czf /tmp/astar-code.tar.gz \
    -C "$LOCAL_DIR" \
    --exclude='*.pyc' --exclude='__pycache__' --exclude='.claude' \
    --exclude='.git' --exclude='.idea' --exclude='data' \
    --exclude='.env' --exclude='tests' \
    .
gcloud compute scp /tmp/astar-code.tar.gz \
    "$VM_NAME":~/astar-code.tar.gz \
    --zone="$ZONE" --project="$PROJECT_ID"
rm /tmp/astar-code.tar.gz
gcloud compute ssh "$VM_NAME" --zone="$ZONE" --project="$PROJECT_ID" --command="
    mkdir -p ~/astar-island
    tar xzf ~/astar-code.tar.gz -C ~/astar-island
    rm ~/astar-code.tar.gz
"

echo "Pulling data from GCS..."
gcloud compute ssh "$VM_NAME" --zone="$ZONE" --project="$PROJECT_ID" --command="
    cd ~/astar-island
    source ~/venv/bin/activate
    python gcs_data.py pull all
"

echo "Launching XGBoost training..."
gcloud compute ssh "$VM_NAME" --zone="$ZONE" --project="$PROJECT_ID" --command="
    cd ~/astar-island
    source ~/venv/bin/activate
    nohup bash -c '
        python gcp/train_xgboost.py \
            --tree-method gpu_hist \
            --max-replays 500 \
            --n-estimators 200 \
            --output-dir results/xgb_training \
            > train_xgb.log 2>&1

        # Upload results to GCS
        gsutil -m cp -r results/xgb_training/ gs://astar-island-data/training/xgboost/

        echo \"Training complete. Auto-deleting VM...\" >> train_xgb.log
        gcloud compute instances delete ${VM_NAME} --zone=${ZONE} --project=${PROJECT_ID} --quiet
    ' > /dev/null 2>&1 &
    echo 'Training launched. VM will auto-delete when done.'
"

echo ""
echo "Monitor: gcloud compute ssh $VM_NAME --zone=$ZONE --project=$PROJECT_ID -- 'tail -f ~/astar-island/train_xgb.log'"
echo "Results: gs://astar-island-data/training/xgboost/"

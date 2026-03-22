#!/bin/bash
# Deploy query-value experiment to GCP.
# Measures V10 score at budget=0,10,25,50 with realistic backtest.
# Usage: bash gcp/deploy_query_value.sh [zone]
set -euo pipefail

PROJECT_ID="ai-nm26osl-1799"
ZONE="${1:-europe-north1-b}"
VM_NAME="astar-query-value"
MACHINE_TYPE="c2-standard-60"

echo "============================================================"
echo "  QUERY VALUE EXPERIMENT"
echo "  380 tasks on 58 cores — should finish in ~5 min"
echo "  VM: $VM_NAME ($MACHINE_TYPE) in $ZONE"
echo "============================================================"

LOCAL_DIR="$(cd "$(dirname "$0")/.." && pwd)"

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

    echo "Waiting for VM to boot..."
    sleep 30

    echo "Installing dependencies..."
    gcloud compute ssh "$VM_NAME" --zone="$ZONE" --project="$PROJECT_ID" --command="
        sudo apt-get update -qq
        sudo apt-get install -y -qq python3-pip python3-venv python3-dev ca-certificates
        sudo update-ca-certificates
        python3 -m venv ~/venv
        source ~/venv/bin/activate
        pip install --upgrade pip certifi
        pip install numpy scipy scikit-learn requests
    "
fi

echo "Uploading code..."
tar czf /tmp/astar-code.tar.gz \
    -C "$LOCAL_DIR" \
    --exclude='*.pyc' --exclude='__pycache__' --exclude='.claude' \
    --exclude='.git' --exclude='.idea' --exclude='data' \
    --exclude='.env' \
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

echo "Launching experiment..."
gcloud compute ssh "$VM_NAME" --zone="$ZONE" --project="$PROJECT_ID" --command="
    cd ~/astar-island
    source ~/venv/bin/activate
    nohup bash -c '
        python gcp/query_value_experiment.py \
            --n-jobs 58 \
            --output results/query_value.json \
            > query_value.log 2>&1

        # Upload results to GCS
        gsutil cp results/query_value.json gs://astar-island-data/experiments/query_value.json
        gsutil cp query_value.log gs://astar-island-data/experiments/query_value.log

        echo \"Done. Auto-deleting VM...\" >> query_value.log
        gcloud compute instances delete ${VM_NAME} --zone=${ZONE} --project=${PROJECT_ID} --quiet
    ' > /dev/null 2>&1 &
    echo 'Experiment launched. VM will auto-delete when done.'
"

echo ""
echo "Monitor: gcloud compute ssh $VM_NAME --zone=$ZONE --project=$PROJECT_ID -- 'tail -f ~/astar-island/query_value.log'"
echo "Results: gsutil cat gs://astar-island-data/experiments/query_value.json"

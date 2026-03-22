#!/bin/bash
# Deploy live round optimizer — finds optimal V10 config for an active round.
# Uses pre-computed config DB for instant lookup, then optionally refines.
#
# Usage:
#   bash gcp/deploy_round_optimizer.sh <n_settlements> <n_ports> [n_coastal]
#
# Example:
#   bash gcp/deploy_round_optimizer.sh 12 3 5
set -euo pipefail

PROJECT_ID="ai-nm26osl-1799"
ZONE="europe-north1-b"
VM_NAME="astar-round-opt"
MACHINE_TYPE="c2-standard-60"

N_SETTLEMENTS="${1:?Usage: $0 <n_settlements> <n_ports> [n_coastal]}"
N_PORTS="${2:?Usage: $0 <n_settlements> <n_ports> [n_coastal]}"
N_COASTAL="${3:-0}"

echo "============================================================"
echo "  ROUND OPTIMIZER"
echo "  Map: settlements=$N_SETTLEMENTS ports=$N_PORTS coastal=$N_COASTAL"
echo "  VM: $VM_NAME ($MACHINE_TYPE)"
echo "============================================================"

LOCAL_DIR="$(cd "$(dirname "$0")/.." && pwd)"

if gcloud compute instances describe "$VM_NAME" --zone="$ZONE" --project="$PROJECT_ID" &>/dev/null; then
    echo "VM already exists. Reusing..."
else
    echo "Creating VM..."
    gcloud compute instances create "$VM_NAME" \
        --project="$PROJECT_ID" --zone="$ZONE" \
        --machine-type="$MACHINE_TYPE" \
        --image-family=debian-12 --image-project=debian-cloud \
        --boot-disk-size=50GB --boot-disk-type=pd-ssd \
        --scopes=cloud-platform

    sleep 30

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

echo "Pulling data..."
gcloud compute ssh "$VM_NAME" --zone="$ZONE" --project="$PROJECT_ID" --command="
    cd ~/astar-island
    mkdir -p data/preprocessed data/replays results
    gsutil cp gs://astar-island-data/ground_truth/cache.json data/ground_truth_cache.json
    gsutil -m rsync -r gs://astar-island-data/preprocessed/ data/preprocessed/
    # Try to fetch pre-computed config DB (may not exist yet)
    gsutil cp gs://astar-island-data/experiments/config_db.json results/config_db.json 2>/dev/null || true
"

echo "Running optimizer..."
# Run synchronously — we want results NOW during an active round
gcloud compute ssh "$VM_NAME" --zone="$ZONE" --project="$PROJECT_ID" --command="
    cd ~/astar-island
    source ~/venv/bin/activate

    # If config DB exists, do lookup + refine. Otherwise do full sweep.
    if [ -f results/config_db.json ]; then
        echo '=== Config DB found — lookup + refine ==='
        python gcp/round_optimizer.py \
            --from-db results/config_db.json --refine \
            --n-settlements $N_SETTLEMENTS --n-ports $N_PORTS --n-coastal $N_COASTAL \
            --n-jobs 58 --n-realizations 5 \
            --output results/round_recommendation.json
    else
        echo '=== No config DB — full live sweep ==='
        python gcp/round_optimizer.py \
            --sweep \
            --n-settlements $N_SETTLEMENTS --n-ports $N_PORTS --n-coastal $N_COASTAL \
            --n-jobs 58 --n-realizations 5 \
            --output results/round_recommendation.json
    fi

    gsutil cp results/round_recommendation.json gs://astar-island-data/experiments/round_recommendation.json
"

echo ""
echo "============================================================"
echo "  RECOMMENDATION:"
echo "============================================================"
gsutil cat gs://astar-island-data/experiments/round_recommendation.json 2>/dev/null | python3 -m json.tool

echo ""
echo "VM still running. Delete when done:"
echo "  gcloud compute instances delete $VM_NAME --zone=$ZONE --project=$PROJECT_ID --quiet"

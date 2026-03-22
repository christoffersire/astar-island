#!/bin/bash
# Deploy two parallel experiment VMs:
#   1. astar-markov: Markov hyperparameter sweep
#   2. astar-replay: Replay-augmented feature lookup experiments
#
# Usage: bash gcp/deploy_parallel_experiments.sh

set -euo pipefail

PROJECT="ai-nm26osl-1799"
ZONE="europe-north1-b"
MACHINE="c2-standard-60"
BUCKET="gs://astar-island-data"
LOCAL_DIR="$(cd "$(dirname "$0")/.." && pwd)"

setup_vm() {
    local VM_NAME="$1"
    local SCRIPT="$2"

    echo "=== Setting up $VM_NAME ==="

    if gcloud compute instances describe "$VM_NAME" --zone="$ZONE" --project="$PROJECT" &>/dev/null; then
        echo "  VM exists, reusing..."
    else
        echo "  Creating VM..."
        gcloud compute instances create "$VM_NAME" \
            --project="$PROJECT" \
            --zone="$ZONE" \
            --machine-type="$MACHINE" \
            --image-family=debian-12 \
            --image-project=debian-cloud \
            --boot-disk-size=100GB \
            --boot-disk-type=pd-ssd \
            --scopes=cloud-platform

        echo "  Waiting for SSH..."
        sleep 30

        echo "  Installing dependencies..."
        gcloud compute ssh "$VM_NAME" --zone="$ZONE" --project="$PROJECT" --command="
            sudo apt-get update -qq
            sudo apt-get install -y -qq python3-pip python3-venv python3-dev
            python3 -m venv ~/venv
            source ~/venv/bin/activate
            pip install --upgrade pip
            pip install numpy scipy scikit-learn requests
        "
    fi

    echo "  Uploading code..."
    tar czf /tmp/astar-code.tar.gz \
        -C "$LOCAL_DIR" \
        --exclude='*.pyc' --exclude='__pycache__' --exclude='.claude' \
        --exclude='.git' --exclude='.idea' --exclude='data' \
        --exclude='.env' \
        .
    gcloud compute scp /tmp/astar-code.tar.gz \
        "$VM_NAME":~/astar-code.tar.gz \
        --zone="$ZONE" --project="$PROJECT"
    gcloud compute ssh "$VM_NAME" --zone="$ZONE" --project="$PROJECT" --command="
        mkdir -p ~/astar-island
        tar xzf ~/astar-code.tar.gz -C ~/astar-island
        rm ~/astar-code.tar.gz
    "

    echo "  Syncing data from GCS..."
    gcloud compute ssh "$VM_NAME" --zone="$ZONE" --project="$PROJECT" --command="
        mkdir -p ~/astar-island/data/replays ~/astar-island/data/ground_truth
        gsutil cp $BUCKET/ground_truth/ground_truth_cache.json ~/astar-island/data/ground_truth/cache.json
        cp ~/astar-island/data/ground_truth/cache.json ~/astar-island/data/ground_truth_cache.json
        gsutil -m rsync -r $BUCKET/replays/ ~/astar-island/data/replays/
        echo 'Data synced.'
        du -sh ~/astar-island/data/replays/
        ls ~/astar-island/data/replays/ | wc -l
    "

    echo "  Launching experiment: $SCRIPT..."
    gcloud compute ssh "$VM_NAME" --zone="$ZONE" --project="$PROJECT" --command="
        cd ~/astar-island
        source ~/venv/bin/activate
        nohup python3 -u $SCRIPT > experiment.log 2>&1 &
        echo 'Launched. PID:' \$!
    "

    echo "  Monitor: gcloud compute ssh $VM_NAME --zone=$ZONE --project=$PROJECT -- 'tail -f ~/astar-island/experiment.log'"
    echo ""
}

# Deploy both in parallel
setup_vm "astar-markov" "gcp/markov_sweep.py" &
setup_vm "astar-replay" "gcp/replay_augmented_experiment.py" &

wait

echo "=== Both experiments launched! ==="
echo "Monitor markov: gcloud compute ssh astar-markov --zone=$ZONE --project=$PROJECT -- 'tail -f ~/astar-island/experiment.log'"
echo "Monitor replay: gcloud compute ssh astar-replay --zone=$ZONE --project=$PROJECT -- 'tail -f ~/astar-island/experiment.log'"
rm -f /tmp/astar-code.tar.gz

#!/bin/bash
# Deploy replay preprocessor to GCP VMs.
#
# Creates one VM per batch of rounds (default: all rounds on one VM).
# Syncs replay data from GCS, runs preprocessor, uploads results, auto-deletes.
#
# Usage:
#   # Process all rounds on a single VM:
#   bash gcp/deploy_preprocess.sh
#
#   # Process a specific round:
#   bash gcp/deploy_preprocess.sh --round-id <uuid>
#
#   # Use a different zone:
#   bash gcp/deploy_preprocess.sh --zone us-central1-a
#
#   # Parallel: one VM per round (for maximum speed):
#   bash gcp/deploy_preprocess.sh --parallel
set -euo pipefail

PROJECT_ID="ai-nm26osl-1799"
ZONE="europe-north1-b"
MACHINE_TYPE="c2-standard-8"  # 8 vCPU, 32 GB — good for parallel seed processing
ROUND_ID=""
PARALLEL=false
N_WORKERS=4  # Workers per VM for seed-level parallelism

# Parse arguments
while [[ $# -gt 0 ]]; do
    case "$1" in
        --round-id)
            ROUND_ID="$2"
            shift 2
            ;;
        --zone)
            ZONE="$2"
            shift 2
            ;;
        --machine-type)
            MACHINE_TYPE="$2"
            shift 2
            ;;
        --parallel)
            PARALLEL=true
            shift
            ;;
        --n-workers)
            N_WORKERS="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1"
            echo "Usage: $0 [--round-id UUID] [--zone ZONE] [--machine-type TYPE] [--parallel] [--n-workers N]"
            exit 1
            ;;
    esac
done

LOCAL_DIR="$(cd "$(dirname "$0")/.." && pwd)"

# ---------------------------------------------------------------------------
# Helper: create and configure one VM
# ---------------------------------------------------------------------------
create_vm() {
    local vm_name="$1"

    if gcloud compute instances describe "$vm_name" --zone="$ZONE" --project="$PROJECT_ID" &>/dev/null; then
        echo "VM $vm_name already exists. Reusing..."
    else
        echo "Creating VM $vm_name ($MACHINE_TYPE) in $ZONE..."
        gcloud compute instances create "$vm_name" \
            --project="$PROJECT_ID" \
            --zone="$ZONE" \
            --machine-type="$MACHINE_TYPE" \
            --image-family=debian-12 \
            --image-project=debian-cloud \
            --boot-disk-size=200GB \
            --boot-disk-type=pd-ssd \
            --scopes=cloud-platform

        echo "Waiting for VM to be ready..."
        sleep 30

        echo "Installing dependencies on $vm_name..."
        gcloud compute ssh "$vm_name" --zone="$ZONE" --project="$PROJECT_ID" --command="
            sudo apt-get update -qq
            sudo apt-get install -y -qq python3-pip python3-venv python3-dev
            python3 -m venv ~/venv
            source ~/venv/bin/activate
            pip install --upgrade pip
            pip install numpy google-cloud-storage
        "
    fi
}

# ---------------------------------------------------------------------------
# Helper: upload code to a VM
# ---------------------------------------------------------------------------
upload_code() {
    local vm_name="$1"

    echo "Uploading code to $vm_name..."
    tar czf /tmp/astar-preprocess-code.tar.gz \
        -C "$LOCAL_DIR" \
        --exclude='*.pyc' --exclude='__pycache__' --exclude='.claude' \
        --exclude='.git' --exclude='.idea' --exclude='data' \
        --exclude='.env' --exclude='tests' \
        .
    gcloud compute scp /tmp/astar-preprocess-code.tar.gz \
        "$vm_name":~/astar-preprocess-code.tar.gz \
        --zone="$ZONE" --project="$PROJECT_ID"
    rm /tmp/astar-preprocess-code.tar.gz
    gcloud compute ssh "$vm_name" --zone="$ZONE" --project="$PROJECT_ID" --command="
        mkdir -p ~/astar-island
        tar xzf ~/astar-preprocess-code.tar.gz -C ~/astar-island
        rm ~/astar-preprocess-code.tar.gz
    "
}

# ---------------------------------------------------------------------------
# Helper: launch preprocessing on a VM
# ---------------------------------------------------------------------------
launch_preprocess() {
    local vm_name="$1"
    local preprocess_args="$2"

    echo "Launching preprocessor on $vm_name with args: $preprocess_args"
    gcloud compute ssh "$vm_name" --zone="$ZONE" --project="$PROJECT_ID" --command="
        cd ~/astar-island
        source ~/venv/bin/activate

        nohup bash -c '
            echo \"=== Preprocessing started at \$(date) ===\"

            # Pull replay data from GCS
            echo \"Pulling replay data from GCS...\"
            python gcs_data.py pull replays

            # Run preprocessor
            echo \"Running preprocessor...\"
            python gcp/preprocess_replays.py ${preprocess_args} --n-workers ${N_WORKERS}

            # Upload preprocessed results to GCS
            echo \"Uploading preprocessed data to GCS...\"
            gsutil -m cp -r data/preprocessed/ gs://astar-island-data/preprocessed/

            echo \"=== Preprocessing complete at \$(date) ===\"

            # Auto-delete VM
            echo \"Auto-deleting VM ${vm_name}...\"
            gcloud compute instances delete ${vm_name} --zone=${ZONE} --project=${PROJECT_ID} --quiet
        ' > preprocess.log 2>&1 &
        echo 'Preprocessor launched. VM will auto-delete when done.'
    "
}


# ===========================================================================
# Main logic
# ===========================================================================

echo "============================================================"
echo "  DEPLOYING REPLAY PREPROCESSOR"
echo "  Machine: $MACHINE_TYPE in $ZONE"
if [ -n "$ROUND_ID" ]; then
    echo "  Mode: Single round ($ROUND_ID)"
elif [ "$PARALLEL" = true ]; then
    echo "  Mode: Parallel (one VM per round)"
else
    echo "  Mode: All rounds on single VM"
fi
echo "============================================================"

if [ -n "$ROUND_ID" ]; then
    # Single round mode
    VM_NAME="astar-preprocess-${ROUND_ID:0:8}"
    create_vm "$VM_NAME"
    upload_code "$VM_NAME"
    launch_preprocess "$VM_NAME" "--round-id $ROUND_ID"

    echo ""
    echo "Monitor: gcloud compute ssh $VM_NAME --zone=$ZONE --project=$PROJECT_ID -- 'tail -f ~/astar-island/preprocess.log'"

elif [ "$PARALLEL" = true ]; then
    # Parallel mode: one VM per round
    # First, list available rounds from GCS
    echo "Listing rounds from GCS..."
    ROUNDS=$(gsutil ls gs://astar-island-data/replays/ 2>/dev/null | sed 's|gs://astar-island-data/replays/||g' | sed 's|/||g' | grep -v '^$')

    if [ -z "$ROUNDS" ]; then
        echo "ERROR: No rounds found in gs://astar-island-data/replays/"
        exit 1
    fi

    echo "Found rounds:"
    echo "$ROUNDS"
    echo ""

    VM_NAMES=()
    for round_id in $ROUNDS; do
        VM_NAME="astar-preprocess-${round_id:0:8}"
        VM_NAMES+=("$VM_NAME")

        create_vm "$VM_NAME"
        upload_code "$VM_NAME"
        launch_preprocess "$VM_NAME" "--round-id $round_id"
        echo ""
    done

    echo "============================================================"
    echo "  ${#VM_NAMES[@]} VMs LAUNCHED"
    echo "============================================================"
    echo ""
    echo "VMs will auto-delete when done."
    echo ""
    echo "To monitor:"
    for vm in "${VM_NAMES[@]}"; do
        echo "  gcloud compute ssh $vm --zone=$ZONE --project=$PROJECT_ID -- 'tail -f ~/astar-island/preprocess.log'"
    done

else
    # Single VM, all rounds
    VM_NAME="astar-preprocess-all"
    create_vm "$VM_NAME"
    upload_code "$VM_NAME"
    launch_preprocess "$VM_NAME" "--all"

    echo ""
    echo "Monitor: gcloud compute ssh $VM_NAME --zone=$ZONE --project=$PROJECT_ID -- 'tail -f ~/astar-island/preprocess.log'"
fi

echo ""
echo "Results will be uploaded to: gs://astar-island-data/preprocessed/"
echo ""
echo "To pull results locally after completion:"
echo "  gsutil -m cp -r gs://astar-island-data/preprocessed/ data/preprocessed/"

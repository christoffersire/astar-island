#!/bin/bash
# Deploy 4 GPU VMs for JAX hyperparameter sweep.
# Usage: bash gcp/deploy_jax_sweep.sh [zone]
set -euo pipefail

PROJECT_ID="ai-nm26osl-1799"
ZONE="${1:-europe-west4-a}"
MACHINE_TYPE="g2-standard-16"
ACCELERATOR="type=nvidia-l4,count=1"

# Hyperparameter configurations
declare -a CONFIGS=(
    "64,32|1e-3|4096"
    "128,64|1e-3|4096"
    "256,128|5e-4|8192"
    "128,64,32|1e-3|4096"
)

echo "============================================================"
echo "  DEPLOYING ${#CONFIGS[@]} JAX TRAINING VMs"
echo "  Machine: ${MACHINE_TYPE} + L4 in ${ZONE}"
echo "============================================================"

LOCAL_DIR="$(cd "$(dirname "$0")/.." && pwd)"

for i in "${!CONFIGS[@]}"; do
    IFS='|' read -r HIDDEN_DIMS LR BATCH <<< "${CONFIGS[$i]}"
    VM_NAME="astar-jax-${i}"

    echo ""
    echo "--- VM ${i}: ${VM_NAME} (dims=${HIDDEN_DIMS}, lr=${LR}, batch=${BATCH}) ---"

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
            pip install 'jax[cuda12]' equinox optax numpy scipy scikit-learn google-cloud-storage requests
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

    echo "Launching JAX training..."
    gcloud compute ssh "$VM_NAME" --zone="$ZONE" --project="$PROJECT_ID" --command="
        cd ~/astar-island
        source ~/venv/bin/activate
        nohup bash -c '
            python gcp/train_jax.py \
                --hidden-dims ${HIDDEN_DIMS} \
                --lr ${LR} \
                --batch-size ${BATCH} \
                --epochs 100 \
                --output-dir results/jax_training \
                > train_jax.log 2>&1

            # Upload results to GCS
            CONFIG_NAME=\"config_\$(echo ${HIDDEN_DIMS} | tr , _)_lr${LR}\"
            gsutil -m cp -r results/jax_training/\${CONFIG_NAME}/ gs://astar-island-data/training/jax/\${CONFIG_NAME}/

            echo \"Training complete. Auto-deleting VM...\" >> train_jax.log
            gcloud compute instances delete ${VM_NAME} --zone=${ZONE} --project=${PROJECT_ID} --quiet
        ' > /dev/null 2>&1 &
        echo 'Training launched. VM will auto-delete when done.'
    "
done

echo ""
echo "============================================================"
echo "  ${#CONFIGS[@]} JAX TRAINING VMs RUNNING"
echo "============================================================"
echo ""
echo "Monitor:"
for i in "${!CONFIGS[@]}"; do
    echo "  gcloud compute ssh astar-jax-${i} --zone=$ZONE --project=$PROJECT_ID -- 'tail -f ~/astar-island/train_jax.log'"
done
echo ""
echo "Results will be in: gs://astar-island-data/training/jax/"

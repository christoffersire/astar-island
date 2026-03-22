#!/bin/bash
# Deploy pre-computed config database across multiple VMs in parallel.
# Each VM sweeps a partition of config space.
#
# Usage: bash gcp/deploy_config_db.sh [n_vms] [zone]
#
# 576 configs × 14 rounds × 5 realizations = 40,320 tasks
# 1 VM (58 cores): ~6 min
# 5 VMs (290 cores): ~1-2 min
set -euo pipefail

PROJECT_ID="ai-nm26osl-1799"
N_VMS="${1:-5}"
ZONE="${2:-europe-north1-b}"
MACHINE_TYPE="c2-standard-60"
PREFIX="astar-configdb"

echo "============================================================"
echo "  PRE-COMPUTE CONFIG DATABASE"
echo "  ${N_VMS} VMs × 58 cores = $((N_VMS * 58)) parallel workers"
echo "  Zone: $ZONE"
echo "============================================================"

LOCAL_DIR="$(cd "$(dirname "$0")/.." && pwd)"

# Package code
echo "Packaging code..."
tar czf /tmp/astar-code.tar.gz \
    -C "$LOCAL_DIR" \
    --exclude='*.pyc' --exclude='__pycache__' --exclude='.claude' \
    --exclude='.git' --exclude='.idea' --exclude='data' \
    --exclude='.env' \
    .

# Launch VMs in parallel
for i in $(seq 0 $((N_VMS - 1))); do
    VM_NAME="${PREFIX}-${i}"
    (
        echo "[$VM_NAME] Starting..."

        if gcloud compute instances describe "$VM_NAME" --zone="$ZONE" --project="$PROJECT_ID" &>/dev/null; then
            echo "[$VM_NAME] Already exists, reusing"
        else
            gcloud compute instances create "$VM_NAME" \
                --project="$PROJECT_ID" --zone="$ZONE" \
                --machine-type="$MACHINE_TYPE" \
                --image-family=debian-12 --image-project=debian-cloud \
                --boot-disk-size=50GB --boot-disk-type=pd-ssd \
                --scopes=cloud-platform 2>/dev/null

            sleep 30

            gcloud compute ssh "$VM_NAME" --zone="$ZONE" --project="$PROJECT_ID" --command="
                sudo apt-get update -qq && \
                sudo apt-get install -y -qq python3-pip python3-venv python3-dev ca-certificates && \
                sudo update-ca-certificates && \
                python3 -m venv ~/venv && \
                source ~/venv/bin/activate && \
                pip install --upgrade pip certifi && \
                pip install numpy scipy scikit-learn requests
            " 2>/dev/null
        fi

        # Upload code
        gcloud compute scp /tmp/astar-code.tar.gz \
            "$VM_NAME":~/astar-code.tar.gz \
            --zone="$ZONE" --project="$PROJECT_ID" 2>/dev/null
        gcloud compute ssh "$VM_NAME" --zone="$ZONE" --project="$PROJECT_ID" --command="
            mkdir -p ~/astar-island && \
            tar xzf ~/astar-code.tar.gz -C ~/astar-island && \
            rm ~/astar-code.tar.gz
        " 2>/dev/null

        # Pull data
        gcloud compute ssh "$VM_NAME" --zone="$ZONE" --project="$PROJECT_ID" --command="
            cd ~/astar-island && \
            mkdir -p data/preprocessed data/replays && \
            gsutil cp gs://astar-island-data/ground_truth/cache.json data/ground_truth_cache.json && \
            gsutil -m rsync -r gs://astar-island-data/preprocessed/ data/preprocessed/
        " 2>/dev/null

        # Launch partition
        gcloud compute ssh "$VM_NAME" --zone="$ZONE" --project="$PROJECT_ID" --command="
            cd ~/astar-island && source ~/venv/bin/activate && \
            nohup bash -c '
                python gcp/precompute_config_db.py \
                    --n-jobs 58 \
                    --partition ${i}/${N_VMS} \
                    --output results/config_db_${i}.json \
                    > configdb.log 2>&1

                gsutil cp results/config_db_${i}.json gs://astar-island-data/experiments/config_db_${i}.json
                gsutil cp configdb.log gs://astar-island-data/experiments/configdb_${i}.log

                echo \"Partition ${i} done. Deleting VM...\" >> configdb.log
                gcloud compute instances delete ${VM_NAME} --zone=${ZONE} --project=${PROJECT_ID} --quiet
            ' > /dev/null 2>&1 &
            echo '[$VM_NAME] Partition ${i}/${N_VMS} launched'
        " 2>/dev/null

        echo "[$VM_NAME] Running partition $i/$N_VMS"
    ) &
done

wait
rm /tmp/astar-code.tar.gz

echo ""
echo "All $N_VMS VMs launched. Each will auto-delete when done."
echo ""
echo "Monitor:"
for i in $(seq 0 $((N_VMS - 1))); do
    echo "  gcloud compute ssh ${PREFIX}-${i} --zone=$ZONE --project=$PROJECT_ID -- 'tail -f ~/astar-island/configdb.log'"
done
echo ""
echo "After all finish, merge locally:"
echo "  gsutil cp 'gs://astar-island-data/experiments/config_db_*.json' results/"
echo "  python gcp/precompute_config_db.py --merge results/config_db_*.json --output results/config_db.json"
echo "  gsutil cp results/config_db.json gs://astar-island-data/experiments/config_db.json"

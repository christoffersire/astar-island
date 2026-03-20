#!/bin/bash
# One-time GCS bucket setup for Astar Island data.
# Usage: bash gcp/setup_gcs.sh <project-id> [teammate1@gmail.com ...]
set -euo pipefail

PROJECT_ID="${1:?Usage: $0 <project-id> [teammate@gmail.com ...]}"
shift
BUCKET_NAME="${GCS_BUCKET:-astar-island-data}"
LOCATION="europe-north1"

echo "Creating bucket gs://${BUCKET_NAME} in ${LOCATION}..."
gcloud storage buckets create "gs://${BUCKET_NAME}" \
    --project="$PROJECT_ID" \
    --location="$LOCATION" \
    --uniform-bucket-level-access \
    2>/dev/null || echo "Bucket already exists or name taken."

echo "Enabling object versioning..."
gcloud storage buckets update "gs://${BUCKET_NAME}" --versioning

echo "Setting lifecycle rule (delete non-current versions after 30 days)..."
cat > /tmp/lifecycle.json <<'LIFECYCLE'
{
  "rule": [
    {
      "action": {"type": "Delete"},
      "condition": {"isLive": false, "daysSinceNoncurrentTime": 30}
    }
  ]
}
LIFECYCLE
gcloud storage buckets update "gs://${BUCKET_NAME}" --lifecycle-file=/tmp/lifecycle.json
rm /tmp/lifecycle.json

# Grant compute service account objectAdmin on the bucket
SA=$(gcloud iam service-accounts list --project="$PROJECT_ID" \
    --filter="displayName:Compute Engine default" \
    --format="value(email)" | head -1)
if [ -n "$SA" ]; then
    echo "Granting objectAdmin to compute SA: $SA"
    gcloud storage buckets add-iam-policy-binding "gs://${BUCKET_NAME}" \
        --member="serviceAccount:$SA" \
        --role="roles/storage.objectAdmin"
fi

# Grant teammate access
for email in "$@"; do
    echo "Granting objectUser to $email"
    gcloud storage buckets add-iam-policy-binding "gs://${BUCKET_NAME}" \
        --member="user:$email" \
        --role="roles/storage.objectUser"
done

echo ""
echo "Done! Bucket gs://${BUCKET_NAME} is ready."
echo "Set GCS_BUCKET=${BUCKET_NAME} in your environment if using a non-default name."

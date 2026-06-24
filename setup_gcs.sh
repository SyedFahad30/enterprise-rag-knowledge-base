#!/bin/bash
# ============================================================
# setup_gcs.sh  —  Step 1
# Creates GCS bucket and uploads your documents
# ============================================================

set -e

PROJECT_ID="your-project-id"           # ← edit this
BUCKET_NAME="your-bucket-name"         # ← edit this (globally unique)
REGION="us-central1"
DOCS_FOLDER="./data/docs"              # ← local folder with your documents

echo "Setting up GCS bucket..."

# Create bucket
gsutil mb -p "${PROJECT_ID}" -l "${REGION}" "gs://${BUCKET_NAME}/" 2>/dev/null || \
  echo "Bucket already exists — skipping creation"

# Create folder structure
gsutil -m cp -r "${DOCS_FOLDER}/*" "gs://${BUCKET_NAME}/docs/"

echo "✓ Documents uploaded to gs://${BUCKET_NAME}/docs/"

# Verify
echo ""
echo "Documents in bucket:"
gsutil ls "gs://${BUCKET_NAME}/docs/"

# Create index staging folder (needed for Vector Search)
echo "" | gsutil cp - "gs://${BUCKET_NAME}/index-staging/.keep"
echo "✓ Index staging folder created"

echo ""
echo "Next step: run 'python src/setup_vector_search.py'"

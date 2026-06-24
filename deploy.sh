#!/bin/bash
# ============================================================
# deploy.sh  —  Step 8 (Deployment)
# Builds and deploys both API and UI to Cloud Run
# Usage: chmod +x deploy.sh && ./deploy.sh
# ============================================================

set -euo pipefail

# ── EDIT THESE ────────────────────────────────────────────────
PROJECT_ID="your-project-id"
REGION="us-central1"
BUCKET_NAME="your-bucket-name"
VECTOR_INDEX_ID="your-index-id"
VECTOR_ENDPOINT_ID="your-endpoint-id"
LANGSMITH_API_KEY="your-langsmith-api-key"
# ─────────────────────────────────────────────────────────────

REPO="gcr.io/${PROJECT_ID}"
API_IMAGE="${REPO}/rag-api:latest"
UI_IMAGE="${REPO}/rag-ui:latest"

echo "================================================"
echo " Enterprise RAG — Cloud Run Deployment"
echo " Project: ${PROJECT_ID}"
echo "================================================"

# Step 1: Set project
gcloud config set project "${PROJECT_ID}"

# Step 2: Enable APIs
echo "Enabling required APIs..."
gcloud services enable \
  run.googleapis.com \
  aiplatform.googleapis.com \
  storage.googleapis.com \
  containerregistry.googleapis.com \
  --quiet

# Step 3: Build API image
echo "Building API image..."
docker build \
  -f docker/Dockerfile.api \
  -t "${API_IMAGE}" \
  .

# Step 4: Push API image
echo "Pushing API image..."
docker push "${API_IMAGE}"

# Step 5: Deploy API to Cloud Run
echo "Deploying API to Cloud Run..."
gcloud run deploy rag-api \
  --image="${API_IMAGE}" \
  --region="${REGION}" \
  --platform=managed \
  --allow-unauthenticated \
  --memory=2Gi \
  --cpu=2 \
  --min-instances=0 \
  --max-instances=10 \
  --timeout=60 \
  --set-env-vars="GCP_PROJECT_ID=${PROJECT_ID}" \
  --set-env-vars="GCP_REGION=${REGION}" \
  --set-env-vars="GCP_BUCKET_NAME=${BUCKET_NAME}" \
  --set-env-vars="VERTEX_AI_LOCATION=${REGION}" \
  --set-env-vars="VECTOR_SEARCH_INDEX_ID=${VECTOR_INDEX_ID}" \
  --set-env-vars="VECTOR_SEARCH_ENDPOINT_ID=${VECTOR_ENDPOINT_ID}" \
  --set-env-vars="LANGCHAIN_TRACING_V2=true" \
  --set-env-vars="LANGCHAIN_API_KEY=${LANGSMITH_API_KEY}" \
  --set-env-vars="LANGCHAIN_PROJECT=enterprise-rag-project-a"

# Get API URL
API_URL=$(gcloud run services describe rag-api \
  --region="${REGION}" \
  --format="value(status.url)")

echo "API deployed at: ${API_URL}"

# Step 6: Build UI image
echo "Building UI image..."
docker build \
  -f docker/Dockerfile.ui \
  -t "${UI_IMAGE}" \
  .

# Step 7: Push UI image
echo "Pushing UI image..."
docker push "${UI_IMAGE}"

# Step 8: Deploy UI to Cloud Run
echo "Deploying UI to Cloud Run..."
gcloud run deploy rag-ui \
  --image="${UI_IMAGE}" \
  --region="${REGION}" \
  --platform=managed \
  --allow-unauthenticated \
  --memory=512Mi \
  --cpu=1 \
  --set-env-vars="RAG_API_URL=${API_URL}"

# Get UI URL
UI_URL=$(gcloud run services describe rag-ui \
  --region="${REGION}" \
  --format="value(status.url)")

echo ""
echo "================================================"
echo " ✓ Deployment complete!"
echo "================================================"
echo " API:  ${API_URL}"
echo " UI:   ${UI_URL}"
echo " Add UI_URL to your GitHub README as the demo link"
echo "================================================"

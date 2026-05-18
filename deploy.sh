#!/bin/bash
set -e

# ── CONFIG ─────────────────────────────────────────────────────────────────
PROJECT_ID="my-project-31-491314"
SERVICE_NAME="aether-os"
REGION="asia-southeast1"
IMAGE="gcr.io/${PROJECT_ID}/${SERVICE_NAME}"

echo "▸ Building and deploying AETHER_OS to Cloud Run..."
echo "  Project : ${PROJECT_ID}"
echo "  Service : ${SERVICE_NAME}"
echo "  Region  : ${REGION}"
echo ""

# ── BUILD & PUSH ───────────────────────────────────────────────────────────
echo "▸ Building container image..."
gcloud builds submit \
  --tag "${IMAGE}" \
  --project "${PROJECT_ID}"

# ── DEPLOY ────────────────────────────────────────────────────────────────
echo "▸ Deploying to Cloud Run..."
gcloud run deploy "${SERVICE_NAME}" \
  --image "${IMAGE}" \
  --platform managed \
  --region "${REGION}" \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 2 \
  --timeout 300 \
  --concurrency 80 \
  --set-env-vars "GEMINI_API_KEY=${GEMINI_API_KEY}" \
  --clear-base-image \
  --project "${PROJECT_ID}"

echo ""
echo "✓ Deployment complete."
echo "  URL: $(gcloud run services describe ${SERVICE_NAME} --region ${REGION} --project ${PROJECT_ID} --format='value(status.url)')"

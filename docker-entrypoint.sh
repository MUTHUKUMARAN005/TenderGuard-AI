#!/usr/bin/env bash
# TenderGuard AI — container entrypoint.
# Starts Streamlit on 0.0.0.0:8501 and ensures a trained model exists.
set -euo pipefail

cd /app

# If the trained model is missing (or failed to unpickle on this Python
# version), retrain it from the committed synthetic dataset. This keeps the
# app self-contained even if the committed artifact is stale.
if [ ! -f "models/best_model.joblib" ]; then
  echo "[entrypoint] Model not found — training from synthetic dataset…"
  python scripts/train_model.py || echo "[entrypoint] Warning: training failed; app runs in comparison-only mode."
fi

exec streamlit run app.py \
  --server.port=8501 \
  --server.address=0.0.0.0 \
  --server.headless=true

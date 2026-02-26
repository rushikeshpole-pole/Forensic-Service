#!/usr/bin/env bash
# Start the forensic-inference sidecar on the host (model already cached)
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/services/forensic-inference"

export HUGGINGFACE_HUB_CACHE="$SCRIPT_DIR/.hf_cache"
export HF_HUB_DISABLE_XET=1
export FRAME_EMBED_MODEL=ViT-B-32
export INFERENCE_PORT=8001

echo "Starting forensic-inference on http://localhost:8001 ..."
python3 -m uvicorn main:app --host 0.0.0.0 --port 8001

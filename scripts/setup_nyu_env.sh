#!/usr/bin/env bash
# Zero-GPU setup script for NYU Burst CPU session (partition: n2c48m24 / interactive).
# Builds Python 3.11 + PyTorch 2.7.1+cu126 + Transformers 4.55.2 environment in
# /scratch/$USER/llm-jepa-compute/.conda-nyu-py311 and pre-caches Llama-3.2-1B-Instruct.

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/scratch/$USER/llm-jepa-compute}"
ENV_DIR="$PROJECT_DIR/.conda-nyu-py311"
export CONDA_PKGS_DIRS="/scratch/$USER/.conda_pkgs"
export PIP_CACHE_DIR="/scratch/$USER/.pip_cache"
export HF_HOME="/scratch/$USER/.hf_cache"
export MPLBACKEND=Agg

mkdir -p "$PROJECT_DIR" "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$HF_HOME"
cd "$PROJECT_DIR"

if [ ! -x "$ENV_DIR/bin/python" ]; then
    echo "[1/4] Creating Python 3.11 conda environment at $ENV_DIR ..."
    conda create -y --prefix "$ENV_DIR" --override-channels --channel conda-forge python=3.11 pip
else
    echo "[1/4] Found existing Python 3.11 environment at $ENV_DIR"
fi

echo "[2/4] Installing PyTorch 2.7.1+cu126 and pinned dependencies ..."
"$ENV_DIR/bin/pip" install --upgrade pip
"$ENV_DIR/bin/pip" install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
"$ENV_DIR/bin/pip" install \
    transformers==4.55.2 \
    peft==0.17.0 \
    datasets \
    accelerate \
    protobuf \
    sentencepiece \
    matplotlib \
    scikit-learn \
    tqdm

echo "[3/4] Pre-caching Llama-3.2-1B-Instruct weights into $HF_HOME ..."
"$ENV_DIR/bin/python" - <<'PY'
import os
from huggingface_hub import snapshot_download

model_id = os.environ.get("MODEL_ID", "unsloth/Llama-3.2-1B-Instruct")
path = snapshot_download(repo_id=model_id)
print("Cached model snapshot at:", path)
PY

echo "[4/4] Running quick CPU smoke verification ..."
"$ENV_DIR/bin/python" scripts/part_b1_profile.py --smoke-cpu --out-dir /tmp/nyu_cpu_smoke
echo "NYU_ENV_SETUP_COMPLETE"

#!/bin/bash
#SBATCH --job-name=jepa-part-b2-gate
#SBATCH --account=ece_gy_9143_b-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=00:35:00
#SBATCH --output=part_b2_gate_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

export MPLBACKEND=Agg
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-/scratch/$USER/.hf_cache}"

PY_BIN="${ENV_PY:-$PWD/.conda-nyu-py311/bin/python}"
echo "=== Part B-2 Stage 3a Gate Job $SLURM_JOB_ID on $(hostname) at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
nvidia-smi
"$PY_BIN" -c "import torch, transformers; print('torch:', torch.__version__, 'gpu:', torch.cuda.get_device_name(0), 'transformers:', transformers.__version__)"

OUT_DIR="${OUT_DIR:-results/part_b2}"
MODEL_ID="${MODEL_ID:-unsloth/Llama-3.2-1B-Instruct}"
"$PY_BIN" scripts/part_b2_validate_and_bench.py --model "$MODEL_ID" --out-dir "$OUT_DIR"
echo "=== Completed at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

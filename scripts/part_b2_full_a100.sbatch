#!/bin/bash
#SBATCH --job-name=jepa-part-b2-full
#SBATCH --account=ece_gy_9143_b-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=01:45:00
#SBATCH --output=part_b2_full_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

export MPLBACKEND=Agg
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-/scratch/$USER/.hf_cache}"

PY_BIN="${ENV_PY:-$PWD/.conda-nyu-py311/bin/python}"
MODEL_ID="${MODEL_ID:-unsloth/Llama-3.2-1B-Instruct}"

echo "=== Part B-2 Stage 3b Full Train & Eval (H2b + Fair NTP) Job $SLURM_JOB_ID on $(hostname) at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
nvidia-smi
"$PY_BIN" -c "import torch, transformers; print('torch:', torch.__version__, 'gpu:', torch.cuda.get_device_name(0), 'transformers:', transformers.__version__)"

# 1. Full 4-epoch validation of promoted H2b Active-LM-Head Packed JEPA (B2_H2b) + 2,000-example eval
echo "=== [1/2] Running jepa_packed_h2b_active_lm_head (4 epochs, 252 updates, seed 82) + 2,000-example eval ==="
"$PY_BIN" scripts/part_b2_full_train_eval.py \
    --mode jepa_packed_h2b_active_lm_head \
    --model "$MODEL_ID" \
    --out-dir results/part_b2/full_jepa_packed_h2b_active_lm_head

# 2. Fair-comparison H2b Active-LM-Head NTP (4 epochs, 252 updates, seed 82) + 2,000-example eval
echo "=== [2/2] Running ntp_active_lm_head (4 epochs, 252 updates, seed 82) + 2,000-example eval ==="
"$PY_BIN" scripts/part_b2_full_train_eval.py \
    --mode ntp_active_lm_head \
    --model "$MODEL_ID" \
    --out-dir results/part_b2/full_ntp_active_lm_head

TAR_NAME="part_b2_full_artifacts_${SLURM_JOB_ID}.tar.gz"
tar -czf "$TAR_NAME" \
    results/part_b2/full_jepa_packed_h2b_active_lm_head \
    results/part_b2/full_ntp_active_lm_head
echo "=== Completed at $(date -u +%Y-%m-%dT%H:%M:%SZ) | Archive: $TAR_NAME ==="

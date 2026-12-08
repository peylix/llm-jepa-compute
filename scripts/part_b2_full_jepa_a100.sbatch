#!/bin/bash
#SBATCH --job-name=jepa-b2-h2b
#SBATCH --account=ece_gy_9143_b-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=01:05:00
#SBATCH --export=NONE
#SBATCH --output=part_b2_jepa_%j.out

set -euo pipefail
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export HOME="/home/sl12693"
export USER="sl12693"
export MPLBACKEND=Agg
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export HF_HOME="/scratch/sl12693/.hf_cache"

cd /scratch/sl12693/llm-jepa-compute
PY_BIN="/scratch/sl12693/llm-jepa-compute/.conda-nyu-py311/bin/python"
MODEL_ID="unsloth/Llama-3.2-1B-Instruct"

echo "=== Part B-2 Stage 3b [JEPA H2b] Job $SLURM_JOB_ID on $(hostname) at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
nvidia-smi
"$PY_BIN" -c "import torch, transformers; print('torch:', torch.__version__, 'gpu:', torch.cuda.get_device_name(0), 'transformers:', transformers.__version__)"

"$PY_BIN" scripts/part_b2_full_train_eval.py \
    --mode jepa_packed_h2b_active_lm_head \
    --model "$MODEL_ID" \
    --out-dir results/part_b2/full_jepa_packed_h2b_active_lm_head

tar -czf "part_b2_jepa_artifacts_${SLURM_JOB_ID}.tar.gz" results/part_b2/full_jepa_packed_h2b_active_lm_head
echo "=== Completed at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

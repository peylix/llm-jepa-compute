#!/bin/bash
#SBATCH --job-name=jepa-h1-bench
#SBATCH --account=ece_gy_9143_b-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=00:35:00
#SBATCH --export=NONE
#SBATCH --output=slurm_h1_postgate_bench_%j.out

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

echo "=== Post-Gate H1 & H1+H2b Speed/Memory Benchmark Job $SLURM_JOB_ID on $(hostname) at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
nvidia-smi
"$PY_BIN" -c "import torch, transformers; print('torch:', torch.__version__, 'gpu:', torch.cuda.get_device_name(0), 'transformers:', transformers.__version__)"

"$PY_BIN" scripts/part_b2_validate_and_bench.py \
    --bench-despite-gate-fail \
    --model "$MODEL_ID" \
    --fixed-date "03 Dec 2026" \
    --out-dir results/part_b2

echo "=== Completed at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

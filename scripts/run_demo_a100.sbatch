#!/bin/bash
#SBATCH --job-name=jepa-demo
#SBATCH --account=ece_gy_9143_b-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=00:25:00
#SBATCH --export=NONE
#SBATCH --output=slurm_demo_bench_%j.out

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

echo "=== Live Short Demo Benchmark Job $SLURM_JOB_ID on $(hostname) at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
nvidia-smi
"$PY_BIN" -c "import torch, transformers; print('torch:', torch.__version__, 'gpu:', torch.cuda.get_device_name(0), 'transformers:', transformers.__version__)"

"$PY_BIN" scripts/demo_short_bench.py \
    --model "$MODEL_ID" \
    --fixed-date "03 Dec 2026" \
    --out-dir results/demo

echo "=== Completed at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

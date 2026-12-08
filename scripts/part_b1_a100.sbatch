#!/bin/bash
#SBATCH --job-name=jepa-part-b1
#SBATCH --account=ece_gy_9143_b-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=part_b1_%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

export MPLBACKEND=Agg
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-/scratch/$USER/.hf_cache}"

echo "=== Part B-1 A100 Profiling Job $SLURM_JOB_ID on $(hostname) at $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
nvidia-smi

# Auto-detect Python environment (project conda env, shared scratch env, or ~/hpml venv)
if [ -n "${ENV_PY:-}" ] && [ -x "${ENV_PY}" ]; then
    PY_BIN="$ENV_PY"
elif [ -x "$PWD/.conda-nyu-py311/bin/python" ]; then
    PY_BIN="$PWD/.conda-nyu-py311/bin/python"
elif [ -x "/scratch/$USER/llm_jepa_project/llm_jepa/.conda-nyu-py311/bin/python" ]; then
    PY_BIN="/scratch/$USER/llm_jepa_project/llm_jepa/.conda-nyu-py311/bin/python"
elif [ -x "/scratch/hw4103/llm_jepa_project/llm_jepa/.conda-nyu-py311/bin/python" ]; then
    PY_BIN="/scratch/hw4103/llm_jepa_project/llm_jepa/.conda-nyu-py311/bin/python"
elif [ -x "$HOME/hpml/bin/python" ]; then
    PY_BIN="$HOME/hpml/bin/python"
else
    echo "ERROR: Could not locate Python environment with PyTorch + Transformers."
    exit 1
fi

echo "Using Python interpreter: $PY_BIN"
"$PY_BIN" -c "import torch, transformers, peft; print('torch:', torch.__version__, 'cuda:', torch.version.cuda, 'gpu:', torch.cuda.get_device_name(0), 'bf16:', torch.cuda.is_bf16_supported(), 'transformers:', transformers.__version__)"

OUT_DIR="${OUT_DIR:-results/part_b1}"
"$PY_BIN" scripts/part_b1_profile.py --out-dir "$OUT_DIR"

# Archive outputs into a single tarball for fast download
TAR_NAME="part_b1_a100_artifacts_${SLURM_JOB_ID}.tar.gz"
tar -czf "$TAR_NAME" "$OUT_DIR"
echo "=== Completed at $(date -u +%Y-%m-%dT%H:%M:%SZ) | Archive: $TAR_NAME ==="

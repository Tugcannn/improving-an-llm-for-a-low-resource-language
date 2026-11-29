#!/bin/bash
#SBATCH --job-name=ma_diag_grad
#SBATCH --output=logs/ma_diag_grad_%j.out
#SBATCH --error=logs/ma_diag_grad_%j.err
#SBATCH --time=00:20:00
#SBATCH --partition=lrz-hgx-h100-94x4,lrz-dgx-a100-80x8,lrz-hgx-a100-80x4,lrz-v100x2
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --nodes=1

set -euo pipefail
mkdir -p logs
source /dss/dsshome1/08/ge62fim2/miniconda3/etc/profile.d/conda.sh
conda activate midalign
export HF_HOME=/dss/dsshome1/08/ge62fim2/hf_cache
export HF_DATASETS_CACHE=/dss/dsshome1/08/ge62fim2/hf_cache/datasets
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

ROOT=/dss/dsshome1/08/ge62fim2/mid-align
cd "$ROOT"

echo "===== FRESH (untrained) LoRA, layer 21, lambda=1.0, tau=1.5 ====="
python scripts/diag_grad_norms.py --align_layer 21 --lambda_weight 1.0 --temperature 1.5

echo "===== TRAINED joint adapter (w1.0), layer 21 ====="
python scripts/diag_grad_norms.py --align_layer 21 --lambda_weight 1.0 --temperature 1.5 \
    --adapter_dir "$ROOT/models/qwen25-1.5b-joint-l21-w1.0"

echo "done $(date)"

#!/bin/bash
#SBATCH --job-name=ma_retr_joint
#SBATCH --output=logs/ma_retr_joint_%j.out
#SBATCH --error=logs/ma_retr_joint_%j.err
#SBATCH --time=00:40:00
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

DATA=/dss/dsshome1/08/ge62fim2/project/data/datasets
LAMBDA="${LAMBDA:-1.0}"
LAYERS="${@:-14 21 28}"

for L in $LAYERS; do
    echo "===== joint retrieval eval: layer $L (lambda=$LAMBDA) ($(date)) ====="
    python scripts/eval_retrieval.py \
        --adapter_dir "$ROOT/models/qwen25-1.5b-joint-l${L}-w${LAMBDA}" \
        --data_dir "$DATA" \
        --output_dir "$ROOT/results/retrieval"
done
echo "done $(date)"

#!/bin/bash
#SBATCH --job-name=ma_gen
#SBATCH --output=logs/ma_gen_%j.out
#SBATCH --error=logs/ma_gen_%j.err
#SBATCH --time=01:30:00
#SBATCH --partition=lrz-hgx-h100-94x4,lrz-dgx-a100-80x8,lrz-hgx-a100-80x4,lrz-v100x2,lrz-dgx-1-v100x8,lrz-hpe-p100x4,lrz-dgx-1-p100x8
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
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
TARGET="${1:?pass 'base' or a layer number (14/21/28)}"
TASKS="${2:-perplexity exams xnli}"

if [ "$TARGET" = "base" ]; then
    MODEL_ARG="--base_model Qwen/Qwen2.5-1.5B-Instruct"
else
    MODEL_ARG="--adapter_dir $ROOT/models/qwen25-1.5b-midalign-l${TARGET}"
fi

python scripts/eval_generative.py $MODEL_ARG \
    --tasks $TASKS \
    --data_dir "$DATA" --output_dir "$ROOT/results/generative"
echo "done $TARGET $(date)"

#!/bin/bash
#SBATCH --job-name=ma_eval
#SBATCH --output=logs/ma_eval_%j.out
#SBATCH --error=logs/ma_eval_%j.err
#SBATCH --time=02:00:00
#SBATCH --partition=lrz-hgx-h100-94x4,lrz-dgx-a100-80x8,lrz-hgx-a100-80x4,lrz-v100x2,lrz-dgx-1-v100x8,lrz-hpe-p100x4,lrz-dgx-1-p100x8
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --nodes=1

# Generic adapter eval: pass the model directory NAME under models/ (not a path).
#   sbatch scripts/eval_adapter.sh qwen25-1.5b-saas-l21
#
# 2h budget so XNLI (5010 scored examples, the long pole) completes even on a P100,
# where bf16 is emulated.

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

NAME="${1:?pass a model directory name under models/, e.g. qwen25-1.5b-saas-l21}"
ADAPTER="$ROOT/models/$NAME"
[ -f "$ADAPTER/adapter_model.safetensors" ] || { echo "no adapter at $ADAPTER"; exit 1; }

echo "===== $NAME on $(hostname) ($(date)) ====="

echo "----- retrieval -----"
python scripts/eval_retrieval.py \
    --adapter_dir "$ADAPTER" \
    --data_dir "$DATA" \
    --output_dir "$ROOT/results/retrieval"

echo "----- generative -----"
python scripts/eval_generative.py \
    --adapter_dir "$ADAPTER" \
    --tasks perplexity exams xnli \
    --data_dir "$DATA" --output_dir "$ROOT/results/generative"

echo "done $NAME $(date)"

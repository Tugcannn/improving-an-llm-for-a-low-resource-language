#!/bin/bash
#SBATCH --job-name=ma_xnli_cal
#SBATCH --output=logs/ma_xnli_cal_%j.out
#SBATCH --error=logs/ma_xnli_cal_%j.err
#SBATCH --time=02:00:00
#SBATCH --partition=lrz-hgx-h100-94x4,lrz-dgx-a100-80x8,lrz-hgx-a100-80x4,lrz-v100x2,lrz-dgx-1-v100x8,lrz-hpe-p100x4,lrz-dgx-1-p100x8
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --nodes=1

# XNLI only, now reporting BOTH raw and contextually-calibrated accuracy from a single
# pass (the calibrated prediction reuses the same per-letter log-probs).
#
#   sbatch scripts/eval_xnli_cal.sh base                      # base model
#   sbatch scripts/eval_xnli_cal.sh qwen25-1.5b-saas-l21      # an adapter
#
# Results land in results/generative_xnli_cal/ so the existing numbers are untouched.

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
OUT="$ROOT/results/generative_xnli_cal"
mkdir -p "$OUT"

NAME="${1:?pass 'base' or a model directory name under models/}"
TASKS="${2:-xnli}"               # e.g. "xnli", "exams", "exams xnli"

echo "===== $TASKS (raw + calibrated): $NAME on $(hostname) ($(date)) ====="

if [ "$NAME" = "base" ]; then
    python scripts/eval_generative.py \
        --base_model Qwen/Qwen2.5-1.5B-Instruct \
        --tasks $TASKS --data_dir "$DATA" --output_dir "$OUT"
else
    ADAPTER="$ROOT/models/$NAME"
    [ -f "$ADAPTER/adapter_model.safetensors" ] || { echo "no adapter at $ADAPTER"; exit 1; }
    python scripts/eval_generative.py \
        --adapter_dir "$ADAPTER" \
        --tasks $TASKS --data_dir "$DATA" --output_dir "$OUT"
fi

echo "done $NAME $(date)"

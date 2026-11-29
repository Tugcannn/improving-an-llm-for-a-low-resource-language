#!/bin/bash
#SBATCH --job-name=ma_ckpt
#SBATCH --output=logs/ma_ckpt_%j.out
#SBATCH --error=logs/ma_ckpt_%j.err
#SBATCH --time=00:45:00
#SBATCH --partition=lrz-hgx-h100-94x4,lrz-dgx-a100-80x8,lrz-hgx-a100-80x4,lrz-v100x2,lrz-dgx-1-v100x8,lrz-hpe-p100x4,lrz-dgx-1-p100x8
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --nodes=1

# Retrieval + perplexity for an intermediate checkpoint, to ask: once retrieval has
# saturated, does perplexity keep getting worse? EXAMS/XNLI are skipped -- they are the
# slow part and are not what this question needs.
#
#   sbatch scripts/eval_ckpt_ppl.sh qwen25-1.5b-midalign-l21/checkpoint-500
#
# Each run gets its own output dir, because eval_generative.py names results after the
# adapter directory and every checkpoint-500 would otherwise collide.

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

REL="${1:?pass a path under models/, e.g. qwen25-1.5b-midalign-l21/checkpoint-500}"
ADAPTER="$ROOT/models/$REL"
[ -f "$ADAPTER/adapter_model.safetensors" ] || { echo "no adapter at $ADAPTER"; exit 1; }
TAG="${REL//\//_}"
OUT="$ROOT/results/ckpt/$TAG"
mkdir -p "$OUT"

echo "===== $REL on $(hostname) ($(date)) ====="

python scripts/eval_retrieval.py --adapter_dir "$ADAPTER" --data_dir "$DATA" --output_dir "$OUT"
python scripts/eval_generative.py --adapter_dir "$ADAPTER" --tasks perplexity \
    --data_dir "$DATA" --output_dir "$OUT"

echo "done $REL $(date)"

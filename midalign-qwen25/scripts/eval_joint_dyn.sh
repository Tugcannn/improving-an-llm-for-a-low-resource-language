#!/bin/bash
#SBATCH --job-name=ma_eval_jdyn
#SBATCH --output=logs/ma_eval_jdyn_%j.out
#SBATCH --error=logs/ma_eval_jdyn_%j.err
#SBATCH --time=00:30:00
#SBATCH --partition=lrz-hgx-h100-94x4,lrz-dgx-a100-80x8,lrz-hgx-a100-80x4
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
LAYER="${1:?pass a layer number (14/21/28)}"
C="${2:-0.3}"
ADAPTER="$ROOT/models/qwen25-1.5b-joint-dyn-l${LAYER}-c${C}"

echo "===== retrieval: joint-dyn layer $LAYER c=$C ($(date)) ====="
python scripts/eval_retrieval.py \
    --adapter_dir "$ADAPTER" \
    --data_dir "$DATA" \
    --output_dir "$ROOT/results/retrieval"

echo "===== generative: joint-dyn layer $LAYER c=$C ($(date)) ====="
python scripts/eval_generative.py \
    --adapter_dir "$ADAPTER" \
    --tasks perplexity exams xnli \
    --data_dir "$DATA" --output_dir "$ROOT/results/generative"

echo "done layer $LAYER c=$C $(date)"

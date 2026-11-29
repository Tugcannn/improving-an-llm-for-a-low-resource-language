#!/bin/bash
#SBATCH --job-name=ma_jdyn_xnli
#SBATCH --output=logs/ma_jdyn_xnli_%j.out
#SBATCH --error=logs/ma_jdyn_xnli_%j.err
#SBATCH --time=03:00:00
#SBATCH --partition=lrz-hgx-h100-94x4,lrz-dgx-a100-80x8,lrz-hgx-a100-80x4,lrz-v100x2,lrz-dgx-1-v100x8,lrz-hpe-p100x4,lrz-dgx-1-p100x8
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --nodes=1

# XNLI only. Perplexity and EXAMS for these adapters were already recovered from
# the logs of the combined eval jobs that hit their time limit during XNLI
# (5010 scored examples is the long pole, ~45+ min on a P100). 3h budget so it
# cannot time out again regardless of which GPU it lands on.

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
LAYER="${1:?pass a layer number}"
C="${2:-0.3}"
ADAPTER="$ROOT/models/qwen25-1.5b-joint-dyn-l${LAYER}-c${C}"

echo "===== XNLI only: joint-dyn l$LAYER c=$C on $(hostname) ($(date)) ====="
python scripts/eval_generative.py \
    --adapter_dir "$ADAPTER" \
    --tasks xnli \
    --data_dir "$DATA" --output_dir "$ROOT/results/generative_xnli"

echo "done l$LAYER c=$C $(date)"

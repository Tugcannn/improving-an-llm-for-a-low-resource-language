#!/bin/bash
#SBATCH --job-name=eval_lora
#SBATCH --output=logs/eval_lora_%j.out
#SBATCH --error=logs/eval_lora_%j.err
#SBATCH --time=00:30:00
#SBATCH --mem=40G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --partition=lrz-v100x2,lrz-hpe-p100x4,lrz-dgx-1-p100x8,lrz-dgx-1-v100x8,lrz-dgx-a100-80x8,lrz-hgx-a100-80x4,lrz-hgx-h100-94x4
#SBATCH --qos=gpu

set -euo pipefail
mkdir -p logs

source /dss/dsshome1/08/ge62fim2/miniconda3/etc/profile.d/conda.sh
conda activate turco

export HF_HOME=/dss/dsshome1/08/ge62fim2/hf_cache
export HF_DATASETS_CACHE=/dss/dsshome1/08/ge62fim2/hf_cache/datasets
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

ROOT=/dss/dsshome1/08/ge62fim2/project

# $1 = lora dir tag, e.g. "l14"/"l18"/"l28"
TAG="${1:-l18}"

echo "Job started: $(date)"
echo "Running on:  $(hostname)"
echo "lora tag=$TAG"

python "$ROOT/evaluation/eval_lora_align.py" \
    --lora_dir "$ROOT/models/qwen3-1.7b-lora-align-$TAG" \
    --data_dir "$ROOT/data/datasets" \
    --output_dir "$ROOT/results/head_eval" \
    --tatoeba_n 1000 \
    --flores_n 1012 \
    --batch_size 32

echo "Job finished: $(date)"

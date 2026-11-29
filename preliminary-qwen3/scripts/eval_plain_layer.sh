#!/bin/bash
#SBATCH --job-name=eval_plain
#SBATCH --output=logs/eval_plain_%j.out
#SBATCH --error=logs/eval_plain_%j.err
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

# $1 = model path, $2 = layer
MODEL="$1"
LAYER="$2"

echo "Job started: $(date)"
echo "Running on:  $(hostname)"
echo "model=$MODEL layer=$LAYER"

python "$ROOT/evaluation/eval_plain_layer.py" \
    --model "$MODEL" \
    --layer "$LAYER" \
    --data_dir "$ROOT/data/datasets" \
    --output_dir "$ROOT/results/head_eval" \
    --tatoeba_n 1000 \
    --flores_n 1012 \
    --batch_size 32

echo "Job finished: $(date)"

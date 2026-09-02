#!/bin/bash
#SBATCH --job-name=layer_prof_tat
#SBATCH --output=logs/layer_profile_tatoeba_%j.out
#SBATCH --error=logs/layer_profile_tatoeba_%j.err
#SBATCH --time=00:45:00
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

# pass a model path/id as $1; defaults to alternating-final
MODEL="${1:-$ROOT/models/qwen3-1.7b-alternating-final}"

echo "Job started: $(date)"
echo "Running on:  $(hostname)"
echo "Model: $MODEL"

python "$ROOT/evaluation/layer_profile_tatoeba.py" \
    --model "$MODEL" \
    --data_dir "$ROOT/data/datasets" \
    --output_dir "$ROOT/results/layer_profile" \
    --batch_size 32 \
    --tatoeba_n 1000

echo "Job finished: $(date)"

#!/bin/bash
#SBATCH --job-name=layer_prof
#SBATCH --output=logs/layer_profile_%j.out
#SBATCH --error=logs/layer_profile_%j.err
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

# pass a model path/id as $1; defaults to the untrained base checkpoint
MODEL="${1:-Qwen/Qwen3-1.7B-Base}"

echo "Job started: $(date)"
echo "Running on:  $(hostname)"
echo "Model: $MODEL"

python "$ROOT/evaluation/layer_profile.py" \
    --model "$MODEL" \
    --data_dir "$ROOT/data/datasets/nllb_align_en_tr_200k_2k_2k" \
    --output_dir "$ROOT/results/layer_profile" \
    --batch_size 32 \
    --n_pairs 2000 \
    --k 4

echo "Job finished: $(date)"

#!/bin/bash
#SBATCH --job-name=toucan
#SBATCH --output=logs/exams_%j.out
#SBATCH --error=logs/exams_%j.err
#SBATCH --time=00:30:00
#SBATCH --mem=40G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --partition=lrz-v100x2,lrz-hpe-p100x4,lrz-dgx-1-p100x8,lrz-dgx-1-v100x8,lrz-dgx-a100-80x8,lrz-hgx-a100-80x4,lrz-hgx-h100-94x4

# pass a model path/id as $1; defaults to the 1.7B alternating-final model
MODEL="${1:-/dss/dsshome1/08/ge62fim2/project/models/qwen3-1.7b-alternating-middle}"

mkdir -p logs

source /dss/dsshome1/08/ge62fim2/miniconda3/etc/profile.d/conda.sh
conda activate turco

export HF_HOME=/dss/dsshome1/08/ge62fim2/hf_cache
export HF_DATASETS_CACHE=/dss/dsshome1/08/ge62fim2/hf_cache/datasets
export HF_HUB_OFFLINE=1

echo "Job started: $(date)"
echo "Running on:  $(hostname)"
echo "Model: $MODEL"

# Qwen3-Base ships a chat_template, so force base mode (plain prompt + log-likelihood)
# to match the Qwen3-8B-Base EXAMS run.
python ../evaluation/exams.py \
    --model "$MODEL" \
    --output_dir ../results/exams \
    --split validation \
    --n_show 5 \
    --max_length 512 \
    --force_base

echo "Job finished: $(date)"

#!/bin/bash
#SBATCH --job-name=toucan_instruct
#SBATCH --output=logs/eval_instruct_%j.out
#SBATCH --error=logs/eval_instruct_%j.err
#SBATCH --time=01:00:00
#SBATCH --mem=40G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --partition=lrz-hgx-h100-94x4,lrz-dgx-a100-80x8,lrz-hgx-a100-80x4

# pass a model id as $1; defaults to gemma-2-9b-it
MODEL="${1:-google/gemma-2-9b-it}"

mkdir -p logs

source $(conda info --base)/etc/profile.d/conda.sh
conda activate turco

export HF_HOME=/dss/dsshome1/08/ge62fim2/hf_cache
export HF_DATASETS_CACHE=/dss/dsshome1/08/ge62fim2/hf_cache/datasets
# HF_HUB_OFFLINE=1 / TRANSFORMERS_OFFLINE=1 — modeli ilk kez indirirken kapalı tut, cache'lendikten sonra açabilirsin

echo "Job started: $(date)"
echo "Running on:  $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "Model: $MODEL"

python ../evaluation/eval_baseline_instruct.py \
    --model "$MODEL" \
    --data_dir ../data/datasets \
    --output_dir ../results/eval \
    --tatoeba_n 1000 \
    --xnli_n 5010 \
    --wiki_n 1000 \
    --flores_n 1012 \
    --batch_size 8 \
    --max_length 1024

echo "Job finished: $(date)"

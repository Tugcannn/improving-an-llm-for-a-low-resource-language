#!/bin/bash
#SBATCH --job-name=toucan
#SBATCH --output=logs/exams_%j.out
#SBATCH --error=logs/exams_%j.err
#SBATCH --time=00:45:00
#SBATCH --mem=40G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --partition=...

MODEL="google/gemma-2-9b-it"

mkdir -p logs

source /dss/dsshome1/08/ge62fim2/miniconda3/etc/profile.d/conda.sh
conda activate turco

export HF_HOME=/dss/dsshome1/08/ge62fim2/hf_cache
export HF_DATASETS_CACHE=/dss/dsshome1/08/ge62fim2/hf_cache/datasets

echo "Job started: $(date)"
echo "Running on:  $(hostname)"
echo "Model: $MODEL"

python ../evaluation/exams.py \
    --model "$MODEL" \
    --output_dir ../results/exams \
    --split validation \
    --n_show 5 \
    --max_length 512

echo "Job finished: $(date)"

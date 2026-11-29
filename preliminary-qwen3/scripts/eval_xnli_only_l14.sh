#!/bin/bash
#SBATCH --job-name=xnli_l14
#SBATCH --output=logs/eval_xnli_l14_%j.out
#SBATCH --error=logs/eval_xnli_l14_%j.err
#SBATCH --time=00:40:00
#SBATCH --mem=40G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --partition=lrz-hgx-h100-94x4,lrz-dgx-a100-80x8,lrz-hgx-a100-80x4
#SBATCH --qos=gpu

set -euo pipefail
mkdir -p logs

source /dss/dsshome1/08/ge62fim2/miniconda3/etc/profile.d/conda.sh
conda activate turco

export HF_HOME=/dss/dsshome1/08/ge62fim2/hf_cache
export HF_DATASETS_CACHE=/dss/dsshome1/08/ge62fim2/hf_cache/datasets
export HF_HUB_OFFLINE=1

ROOT=/dss/dsshome1/08/ge62fim2/project

echo "Job started: $(date)"
echo "Running on:  $(hostname)"

python "$ROOT/evaluation/eval_baseline.py" \
    --model "$ROOT/models/qwen3-1.7b-parallel-alternating-l14/latest" \
    --data_dir "$ROOT/data/datasets" \
    --output_dir "$ROOT/results/eval" \
    --layer 14 \
    --tatoeba_n 1000 \
    --xnli_n 5010 \
    --wiki_n 1000 \
    --flores_n 1012 \
    --batch_size 8 \
    --max_length 1024 \
    --skip_nli_probe

echo "Job finished: $(date)"

#!/bin/bash
#SBATCH --job-name=smoke_lora
#SBATCH --output=logs/smoke_lora_%j.out
#SBATCH --error=logs/smoke_lora_%j.err
#SBATCH --time=00:15:00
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

echo "Job started: $(date)"
echo "Running on:  $(hostname)"

python "$ROOT/train/train_lora_align.py" \
    --model "$ROOT/models/qwen3-1.7b-tr-cpt" \
    --parallel_data_dir "$ROOT/data/datasets/nllb_align_en_tr_200k_2k_2k" \
    --output_dir /tmp/smoke_lora_l28 \
    --align_layer 28 \
    --parallel_batch_size 8 \
    --epochs 0.002 \
    --eval_steps 100 \
    --save_steps 100 \
    --log_steps 1 \
    --skip_final_eval

echo "Job finished: $(date)"

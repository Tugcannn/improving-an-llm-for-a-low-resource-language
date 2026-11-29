#!/bin/bash
#SBATCH --job-name=smoke_par_alt
#SBATCH --output=logs/smoke_par_alt_%j.out
#SBATCH --error=logs/smoke_par_alt_%j.err
#SBATCH --time=00:20:00
#SBATCH --partition=lrz-hgx-h100-94x4,lrz-dgx-a100-80x8,lrz-hgx-a100-80x4
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G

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

accelerate launch \
    --config_file "$ROOT/train/accelerate_single.yaml" \
    --num_processes 1 --num_machines 1 --machine_rank 0 \
    --main_process_port 29503 \
    "$ROOT/train/train_parallel_alternating.py" \
        --model Qwen/Qwen3-1.7B-Base \
        --parallel_data_dir "$ROOT/data/datasets/nllb_align_en_tr_200k_2k_2k" \
        --output_dir /tmp/smoke_parallel_alternating \
        --align_layer 18 \
        --batch_size 8 \
        --epochs 0.005 \
        --eval_steps 100 \
        --save_steps 100 \
        --log_steps 1 \
        --skip_final_eval \
        --skip_final_save

echo "Job finished: $(date)"

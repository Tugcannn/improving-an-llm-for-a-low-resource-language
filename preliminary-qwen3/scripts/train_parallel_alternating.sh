#!/bin/bash
#SBATCH --job-name=par_alt
#SBATCH --output=logs/par_alt_%j.out
#SBATCH --error=logs/par_alt_%j.err
#SBATCH --time=12:00:00
#SBATCH --partition=lrz-hgx-h100-94x4,lrz-dgx-a100-80x8,lrz-hgx-a100-80x4
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --nodes=1

set -euo pipefail
mkdir -p logs
source /dss/dsshome1/08/ge62fim2/miniconda3/etc/profile.d/conda.sh
conda activate turco

export HF_HOME=/dss/dsshome1/08/ge62fim2/hf_cache
export HF_DATASETS_CACHE=/dss/dsshome1/08/ge62fim2/hf_cache/datasets
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8

ROOT=/dss/dsshome1/08/ge62fim2/project

# $1 = align_layer (18 or 28), $2 = output dir tag (default derived)
ALIGN_LAYER="${1:-18}"
TAG="${2:-l$ALIGN_LAYER}"

echo "Job started: $(date)"
echo "Running on:  $(hostname)"
echo "align_layer=$ALIGN_LAYER tag=$TAG"

accelerate launch \
    --config_file "$ROOT/train/accelerate_single.yaml" \
    --num_processes 1 --num_machines 1 --machine_rank 0 \
    --main_process_port 29502 \
    "$ROOT/train/train_parallel_alternating.py" \
        --model Qwen/Qwen3-1.7B-Base \
        --parallel_data_dir "$ROOT/data/datasets/nllb_align_en_tr_200k_2k_2k" \
        --output_dir "$ROOT/models/qwen3-1.7b-parallel-alternating-$TAG" \
        --align_layer "$ALIGN_LAYER" \
        --temperature 0.07 \
        --batch_size 64 \
        --grad_accum 1 \
        --epochs 1.2 \
        --lr 1e-5 \
        --warmup_ratio 0.03 \
        --weight_decay 0.1 \
        --max_grad_norm 1.0 \
        --eval_steps 250 \
        --save_steps 500 \
        --log_steps 10 \
        --num_workers 4 \
        --grad_checkpointing 1 \
        --seed 42

echo "Job finished: $(date)"

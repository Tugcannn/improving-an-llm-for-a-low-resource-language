#!/bin/bash
#SBATCH --job-name=train_head
#SBATCH --output=logs/train_head_%j.out
#SBATCH --error=logs/train_head_%j.err
#SBATCH --time=01:00:00
#SBATCH --mem=40G
#SBATCH --cpus-per-task=8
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
export TOKENIZERS_PARALLELISM=false

ROOT=/dss/dsshome1/08/ge62fim2/project

# $1 = 0-indexed decoder layer to copy as the head (default 17 -> L18)
# $2 = output dir tag, e.g. "l18" or "l28" (default derived from hidden_states index)
# $3 = base model path/id (default tr-cpt); pass "base" as shorthand for Qwen/Qwen3-1.7B-Base
HEAD_SOURCE_LAYER="${1:-17}"
TAG="${2:-l$((HEAD_SOURCE_LAYER + 1))}"
BASE_MODEL="${3:-$ROOT/models/qwen3-1.7b-tr-cpt}"
if [ "$BASE_MODEL" = "base" ]; then
    BASE_MODEL="Qwen/Qwen3-1.7B-Base"
fi

echo "Job started: $(date)"
echo "Running on:  $(hostname)"
echo "head_source_layer=$HEAD_SOURCE_LAYER tag=$TAG base_model=$BASE_MODEL"

python "$ROOT/train/train_head.py" \
    --model "$BASE_MODEL" \
    --parallel_data_dir "$ROOT/data/datasets/nllb_align_en_tr_200k_2k_2k" \
    --output_dir "$ROOT/models/qwen3-1.7b-retrieval-head-$TAG" \
    --head_source_layer "$HEAD_SOURCE_LAYER" \
    --temperature 0.07 \
    --parallel_batch_size 64 \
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
    --seed 42

echo "Job finished: $(date)"

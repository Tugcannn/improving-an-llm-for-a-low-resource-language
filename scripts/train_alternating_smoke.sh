#!/bin/bash
#SBATCH --job-name=alt_smoke
#SBATCH --output=logs/alt_smoke_%j.out
#SBATCH --error=logs/alt_smoke_%j.err
#SBATCH --time=00:30:00
#SBATCH --partition=lrz-hgx-h100-94x4
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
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
ALIGNMENT_LAYER="${1:-final}"
OUT_DIR="$ROOT/models/smoke/qwen3-1.7b-alternating-${ALIGNMENT_LAYER}"

echo "Smoke test started: $(date)"
echo "Node: $(hostname)"
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader

accelerate launch \
    --config_file "$ROOT/train/accelerate_single.yaml" \
    --num_processes 1 --num_machines 1 --machine_rank 0 \
    --main_process_port 29501 \
    "$ROOT/train/train_alternating.py" \
        --model Qwen/Qwen3-1.7B-Base \
        --mono_data_dir "$ROOT/data/datasets/cosmos_tr_lm_packed1024_split" \
        --parallel_data_dir "$ROOT/data/datasets/nllb_align_en_tr_200k_2k_2k" \
        --output_dir "$OUT_DIR" \
        --alignment_layer "$ALIGNMENT_LAYER" \
        --temperature 0.07 \
        --mono_batch_size 8 \
        --parallel_batch_size 32 \
        --grad_accum 8 \
        --epochs 1 \
        --max_steps 12 \
        --lr 1e-5 \
        --warmup_ratio 0.03 \
        --weight_decay 0.1 \
        --max_grad_norm 1.0 \
        --eval_steps 999999 \
        --save_steps 999999 \
        --log_steps 1 \
        --num_workers 4 \
        --grad_checkpointing 1 \
        --skip_final_eval \
        --skip_final_save \
        --seed 42

nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader
echo "Smoke test ended: $(date)"

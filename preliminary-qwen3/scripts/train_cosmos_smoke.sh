#!/bin/bash
#SBATCH --job-name=smoke_test
#SBATCH --output=logs/train_cosmos_%j.out
#SBATCH --error=logs/train_cosmos_%j.err
#SBATCH --time=02:00:00
#SBATCH --partition=...
#SBATCH --qos=gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=300G
#SBATCH --nodes=1

# Full continued-pretraining of Qwen3-8B-Base on the 500M-token Turkish set,
# FSDP (FULL_SHARD) across 4x H100-94GB on a single node.
# Model weights are cached in HF_HOME, so HF_HUB_OFFLINE works (no internet needed).

mkdir -p logs
source /dss/dsshome1/08/ge62fim2/miniconda3/etc/profile.d/conda.sh
conda activate turco

export HF_HOME=/dss/dsshome1/08/ge62fim2/hf_cache
export HF_DATASETS_CACHE=/dss/dsshome1/08/ge62fim2/hf_cache/datasets
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8
export NCCL_DEBUG=WARN

TRAIN_DIR=/dss/dsshome1/08/ge62fim2/project/train
DATA_DIR=/dss/dsshome1/08/ge62fim2/project/data/datasets/cosmos_tr_lm_packed1024_split
OUT_DIR=/dss/dsshome1/08/ge62fim2/project/models/qwen3-8b-tr-smoke

echo "Job started: $(date)"
echo "Node:        $(hostname)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

accelerate launch \
    --config_file "$TRAIN_DIR/accelerate_fsdp.yaml" \
    --num_processes 2 --num_machines 1 --machine_rank 0 \
    --main_process_port 29501 \
    "$TRAIN_DIR/train.py" \
        --model Qwen/Qwen3-8B-Base \
        --data_dir "$DATA_DIR" \
        --output_dir "$OUT_DIR" \
        --seq_len 1024 \
        --per_device_batch_size 8 \
        --grad_accum 4 \
        --max_steps 10 \
        --lr 2e-5 \
        --warmup_ratio 0.03 \
        --eval_steps 5 \
        --save_steps 10

echo "Job ended: $(date)"

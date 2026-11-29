#!/bin/bash
#SBATCH --job-name=toucan
#SBATCH --output=logs/train_cosmos_%j.out
#SBATCH --error=logs/train_cosmos_%j.err
#SBATCH --time=10:00:00
#SBATCH --partition=lrz-hgx-h100-94x4
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --nodes=1

# Full continued-pretraining of Qwen3-1.7B-Base on the 500M-token Turkish set
# (monolingual Cosmos), single H100 — 1.7B fits on one GPU, no sharding needed.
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
OUT_DIR=/dss/dsshome1/08/ge62fim2/project/models/qwen3-1.7b-tr-cpt

echo "Job started: $(date)"
echo "Node:        $(hostname)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

# Hardcoded in train.py (not CLI args, note for reproducibility):
#   optimizer  : AdamW, betas=(0.9, 0.95), eps=1e-8
#   lr schedule: cosine + linear warmup, decays to 0  (--min_lr_ratio is NOT wired in)
#   weight decay decoupled: applied only to ndim>=2 params (none on bias/LayerNorm)
#   precision bf16 | attention SDPA | use_cache=False  (grad checkpointing is a CLI flag)
#   single GPU, NO FSDP (1.7B has tied embeddings -> FSDP writeback bug; fits on 1 GPU anyway)
#   effective batch = per_device(8) x grad_accum(8) x num_processes(1) = 64 seq = 65,536 tok/step
#   small per_device keeps the large-vocab logits tensor small (avoids OOM)

accelerate launch \
    --config_file "$TRAIN_DIR/accelerate_single.yaml" \
    --num_processes 1 --num_machines 1 --machine_rank 0 \
    --main_process_port 29501 \
    "$TRAIN_DIR/train.py" \
        --model Qwen/Qwen3-1.7B-Base \
        --data_dir "$DATA_DIR" \
        --output_dir "$OUT_DIR" \
        --seq_len 1024 \
        --per_device_batch_size 8 \
        --grad_accum 8 \
        --epochs 1 \
        --max_steps -1 \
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

echo "Job ended: $(date)"

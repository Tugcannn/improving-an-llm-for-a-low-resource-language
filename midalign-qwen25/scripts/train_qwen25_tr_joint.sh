#!/bin/bash
#SBATCH --job-name=ma_qwen25_joint
#SBATCH --output=logs/ma_qwen25_joint_%j.out
#SBATCH --error=logs/ma_qwen25_joint_%j.err
#SBATCH --time=01:30:00
#SBATCH --partition=lrz-hgx-h100-94x4,lrz-dgx-a100-80x8,lrz-hgx-a100-80x4,lrz-v100x2
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --nodes=1

set -euo pipefail
mkdir -p logs

source /dss/dsshome1/08/ge62fim2/miniconda3/etc/profile.d/conda.sh
conda activate midalign

export HF_HOME=/dss/dsshome1/08/ge62fim2/hf_cache
export HF_DATASETS_CACHE=/dss/dsshome1/08/ge62fim2/hf_cache/datasets
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

ROOT=/dss/dsshome1/08/ge62fim2/mid-align
cd "$ROOT"

MODEL="Qwen/Qwen2.5-1.5B-Instruct"
LAYER="${1:-21}"                 # additional_loss_layer: 14 | 21 | 28
LAMBDA="${2:-1.0}"               # contrastive_loss_weight (lambda) in L = L_LM + lambda*L_align
MODE="${3:-full}"                # full | smoke
TAU=1.5                          # paper's Qwen temperature (Llama uses 0.1)
OUTDIR="$ROOT/models/qwen25-1.5b-joint-l${LAYER}-w${LAMBDA}"

# smoke: a handful of steps to verify wiring + measure it/s
EXTRA=""
if [ "$MODE" = "smoke" ]; then
    OUTDIR="$ROOT/models/_smoke_joint_l${LAYER}"
    EXTRA="--max_steps 20 --logging_steps 1 --save_steps 10 --eval_steps 10"
fi

mkdir -p "$OUTDIR"
echo "Model: $MODEL  Layer: $LAYER  Lambda: $LAMBDA  Tau: $TAU  Mode: $MODE  Out: $OUTDIR"
echo "Host: $(hostname)  Start: $(date)"

torchrun --standalone --nproc_per_node 1 scripts/run_clm_lora.py \
    --bf16 True \
    --bf16_full_eval True \
    --model_name_or_path "$MODEL" \
    --train_file "$ROOT/data/nllb_tr/train.json" \
    --validation_file "$ROOT/data/nllb_tr/validation.json" \
    --use_lora True \
    --lora_config "$ROOT/config/lora_config.json" \
    --torch_dtype bfloat16 \
    --preprocessing_num_workers 8 \
    --dataloader_num_workers 2 \
    --per_device_train_batch_size 16 \
    --per_device_eval_batch_size 16 \
    --gradient_accumulation_steps 4 \
    --num_train_epochs 1 \
    --max_train_samples 50000 \
    --block_size 512 \
    --learning_rate 5e-4 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type inverse_sqrt \
    --logging_steps 10 \
    --save_strategy steps \
    --save_steps 500 \
    --save_total_limit 2 \
    --eval_strategy steps \
    --eval_steps 500 \
    --load_best_model_at_end True \
    --metric_for_best_model eval_loss \
    --patience 5 \
    --do_train \
    --do_eval \
    --seed 1 \
    --gradient_checkpointing True \
    --output_dir "$OUTDIR" \
    --overwrite_output_dir \
    --contrastive_data_mode 2 \
    --additional_loss_layer "$LAYER" \
    --contrastive_loss_temperature "$TAU" \
    --contrastive_loss_weight "$LAMBDA" \
    --distance_function cosine \
    --joint_training \
    --disable_tqdm True \
    $EXTRA 2>&1 | tee -a "$OUTDIR/train.log"

echo "Finish: $(date)"

#!/bin/bash
#SBATCH --job-name=ma_saas
#SBATCH --output=logs/ma_saas_%j.out
#SBATCH --error=logs/ma_saas_%j.err
#SBATCH --time=02:00:00
#SBATCH --partition=lrz-hgx-h100-94x4,lrz-dgx-a100-80x8,lrz-hgx-a100-80x4
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --nodes=1

# Two arms of the same script:
#
#   saas=off : plain MidAlign alternating training. No SAAS flag is passed, so
#              scripts/saas_trainer.py is never imported and AlternateTrainer runs
#              unchanged. This is the control for the bit-identity check.
#
#   saas=on  : --use_saas. Per-objective AdamW optimizers plus an accuracy-driven
#              lr_align. REQUIRES --gradient_accumulation_steps 1, because MidAlign
#              flips the task flag per micro-batch: with accumulation > 1 a single
#              optimizer step mixes both objectives in one .grad buffer and two
#              optimizers cannot separate them. SaasTrainer raises if this is violated.
#
# Note on the on-arm: holding the contrastive batch at 16 (so the InfoNCE task and its
# ln(16)=2.773 chance level stay comparable to every earlier run) means the effective
# batch drops 64 -> 16 and the optimizer-step count rises 781 -> 3125 per epoch. Raising
# --per_device_train_batch_size instead would restore the effective batch but change the
# contrastive task itself.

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
LAYER="${1:-21}"                 # additional_loss_layer
MODE="${2:-full}"                # full | smoke
SAAS="${3:-on}"                  # on | off
LOSS="${4:-infonce}"             # infonce | margin
MARGIN="${5:-0.10}"              # cosine units; margin loss only
KL_BETA="${6:-0}"                # retention KL on LM steps; 0 = off
TAU=0.1

if [ "$SAAS" = "on" ]; then
    GRAD_ACC=1
    SAAS_ARGS="--use_saas --saas_margin 0.1 --saas_acc_ema 0.9"
    TAG="saas"
else
    GRAD_ACC=4                   # MidAlign default
    SAAS_ARGS=""
    TAG="ctrl"
fi

LOSS_ARGS="--alignment_loss_type $LOSS"
if [ "$LOSS" = "margin" ]; then
    LOSS_ARGS="$LOSS_ARGS --alignment_margin $MARGIN"
    LOSS_TAG="margin${MARGIN}"
else
    LOSS_TAG="infonce"
fi

# The KL beta is part of the name too, so a beta sweep does not overwrite the beta=0 run.
if [ "$KL_BETA" != "0" ]; then
    LOSS_ARGS="$LOSS_ARGS --kl_beta $KL_BETA"
    LOSS_TAG="${LOSS_TAG}-kl${KL_BETA}"
fi

# The loss type is part of the output name, so the two arms of the comparison are separate
# artefacts and neither overwrites the earlier qwen25-1.5b-saas-l21 run.
OUTDIR="$ROOT/models/qwen25-1.5b-${TAG}-l${LAYER}-${LOSS_TAG}"
EXTRA=""
if [ "$MODE" = "smoke" ]; then
    OUTDIR="$ROOT/models/_smoke_${TAG}_l${LAYER}_${LOSS_TAG}"
    # logging_steps stays at 10 so the logged window matches the reference run exactly,
    # which is what makes the saas=off numbers directly comparable.
    EXTRA="--max_steps 20 --save_steps 20 --eval_steps 20"
fi

mkdir -p "$OUTDIR"
echo "Model: $MODEL  Layer: $LAYER  Tau: $TAU  SAAS: $SAAS  grad_acc: $GRAD_ACC  Mode: $MODE"
echo "Out: $OUTDIR"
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
    --gradient_accumulation_steps "$GRAD_ACC" \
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
    --distance_function cosine \
    --alternate_training \
    $SAAS_ARGS \
    $LOSS_ARGS \
    --disable_tqdm True \
    $EXTRA 2>&1 | tee -a "$OUTDIR/train.log"

echo "Finish: $(date)"

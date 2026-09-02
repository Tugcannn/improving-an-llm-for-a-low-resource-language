#!/bin/bash
#SBATCH --job-name=lr_sweep
#SBATCH --output=logs/sweep_%j.out
#SBATCH --error=logs/sweep_%j.err
#SBATCH --time=04:00:00
#SBATCH --partition=lrz-hgx-h100-94x4
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --nodes=1

# =============================================================================
# LR SWEEP (sequential, single job, single H100)
# Qwen3-1.7B-Base, TR monolingual (Cosmos), DEBUG-sized runs.
#
# Purpose:
#   1) First run (2e-5) doubles as a PIPELINE DEBUG check — watch loss go down,
#      Cosmos val ppl produce a sane number, no NaN/OOM. If broken, cancel early.
#   2) Pick the "anchor" LR for the full run from the COSMOS VAL ppl that
#      train.py logs during training (eval @ every --eval_steps). No separate
#      eval needed; the eval benchmark suite is reserved for the FINAL test
#      only, so LR selection never touches the reported test sets (no leakage).
#
# Each run = max_steps 300 (~20M tokens at eff.batch 64 x seq 1024).
# Only LR changes across runs; everything else is fixed (seed, batch, steps).
# Selection rule: highest LR that trains stably; forgetting is a TEST-time result.
# =============================================================================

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
BASE_OUT=/dss/dsshome1/08/ge62fim2/project/models/sweep
SUMMARY=$BASE_OUT/sweep_summary.txt

mkdir -p "$BASE_OUT"
echo "LR sweep started: $(date)" | tee "$SUMMARY"
echo "Node: $(hostname)"          | tee -a "$SUMMARY"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

# --- Fixed hyperparameters (held constant across the sweep) -------------------
SEQ_LEN=1024
PER_DEV=8           # eff.batch = 8 x grad_accum(8) x procs(1) = 64
GRAD_ACCUM=8        # small micro-batch keeps the logits tensor small (large vocab)
MAX_STEPS=300       # ~10M tokens; DEBUG-sized, NOT the full run
WARMUP=0.03
WD=0.1
GRAD_NORM=1.0
SEED=42             # SAME seed for all runs -> LR is the only variable

# --- The LRs to sweep ---------------------------------------------------------
LRS=("2e-5" "1e-5" "5e-6" "2e-6")   # 2e-5 = the 8B value that caused forgetting (brackets the ceiling)

# Eval is done SEPARATELY after the sweep: each LR just trains + saves a model.
# Then run, per checkpoint:   sbatch eval.sh <OUT_DIR>
# (eval.sh runs the full zero-shot suite incl. wiki PPL, comparable to baseline 17.52)

# --- Sweep loop ---------------------------------------------------------------
for LR in "${LRS[@]}"; do
    OUT_DIR="$BASE_OUT/qwen3-1.7b-lr${LR}"
    mkdir -p "$OUT_DIR"

    echo ""                                              | tee -a "$SUMMARY"
    echo "=================================================" | tee -a "$SUMMARY"
    echo ">>> TRAINING  lr=$LR  steps=$MAX_STEPS  $(date)" | tee -a "$SUMMARY"
    echo "=================================================" | tee -a "$SUMMARY"

    accelerate launch \
        --config_file "$TRAIN_DIR/accelerate_single.yaml" \
        --num_processes 1 --num_machines 1 --machine_rank 0 \
        --main_process_port 29501 \
        "$TRAIN_DIR/train.py" \
            --model Qwen/Qwen3-1.7B-Base \
            --data_dir "$DATA_DIR" \
            --output_dir "$OUT_DIR" \
            --seq_len "$SEQ_LEN" \
            --per_device_batch_size "$PER_DEV" \
            --grad_accum "$GRAD_ACCUM" \
            --epochs 1 \
            --max_steps "$MAX_STEPS" \
            --lr "$LR" \
            --warmup_ratio "$WARMUP" \
            --weight_decay "$WD" \
            --max_grad_norm "$GRAD_NORM" \
            --eval_steps 50 \
            --save_steps 999999 \
            --log_steps 10 \
            --num_workers 4 \
            --seed "$SEED"

    TRAIN_RC=$?
    if [ $TRAIN_RC -ne 0 ]; then
        echo "!!! TRAINING FAILED for lr=$LR (rc=$TRAIN_RC) — stopping sweep." | tee -a "$SUMMARY"
        echo "    (If this is the FIRST run, it's a pipeline/debug problem, not LR.)" | tee -a "$SUMMARY"
        exit $TRAIN_RC
    fi

    echo ">>> SAVED  lr=$LR  ->  $OUT_DIR  $(date)" | tee -a "$SUMMARY"
done

echo ""                                  | tee -a "$SUMMARY"
echo "==================================" | tee -a "$SUMMARY"
echo "Sweep finished: $(date)"            | tee -a "$SUMMARY"
echo "Pick LR from the COSMOS VAL ppl logged above (eval @ step 50/100/.../300)." | tee -a "$SUMMARY"
echo "Rule: choose the highest LR that trains STABLY (smooth loss, no spike/NaN)." | tee -a "$SUMMARY"
echo "Do NOT run the eval suite (tatoeba/xnli/wiki/flores) on these probes —"      | tee -a "$SUMMARY"
echo "those datasets are reserved for the FINAL test only (no selection leakage)."  | tee -a "$SUMMARY"
cat "$SUMMARY"
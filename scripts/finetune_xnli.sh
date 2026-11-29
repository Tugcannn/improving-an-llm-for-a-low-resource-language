#!/bin/bash
#SBATCH --job-name=ma_xft
#SBATCH --output=logs/ma_xft_%j.out
#SBATCH --error=logs/ma_xft_%j.err
#SBATCH --time=03:00:00
#SBATCH --partition=lrz-hgx-h100-94x4,lrz-dgx-a100-80x8,lrz-hgx-a100-80x4
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --nodes=1

# Second-stage supervised XNLI fine-tune + test, in one job so no dependency
# chain is needed and the test is scored by the same process that trained.
#
#   sbatch scripts/finetune_xnli.sh saas-l21-margin qwen25-1.5b-saas-l21-margin0.10
#   sbatch scripts/finetune_xnli.sh base
#
# Arg 1: short tag for the output names.
# Arg 2: alignment adapter dir under models/. Omit for the base control arm.
#
# bf16 is pinned to H100/A100 only: P100/V100 emulate bf16, which is ~10x slower
# and gives slightly different numerics -- that confound already cost us one
# unusable comparison, so the wider partitions are deliberately not listed here.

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
DATA=/dss/dsshome1/08/ge62fim2/project/data/datasets

TAG="${1:?pass a short tag, e.g. saas-l21-margin or base}"
ALIGN_REL="${2:-}"
N_TRAIN="${3:-50000}"

OUTDIR="$ROOT/models/xnli-ft-${TAG}"
RESULTS="$ROOT/results/xnli_ft"
mkdir -p "$OUTDIR" "$RESULTS"

ALIGN_ARG=""
if [ -n "$ALIGN_REL" ]; then
    ALIGN_DIR="$ROOT/models/$ALIGN_REL"
    [ -f "$ALIGN_DIR/adapter_model.safetensors" ] || { echo "no adapter at $ALIGN_DIR"; exit 1; }
    ALIGN_ARG="--alignment_adapter $ALIGN_DIR"
fi

echo "===== XNLI fine-tune: $TAG"
echo "      alignment: ${ALIGN_REL:-(none: base control arm)}"
echo "      n_train:   $N_TRAIN"
echo "      host:      $(hostname)   start: $(date)"

python scripts/finetune_xnli.py \
    --base_model Qwen/Qwen2.5-1.5B-Instruct \
    $ALIGN_ARG \
    --output_dir "$OUTDIR" \
    --data_dir "$DATA" \
    --n_train "$N_TRAIN" \
    --seed 1 2>&1 | tee -a "$OUTDIR/finetune.log"

echo "===== scoring on xnli_tr/test  ($(date))"

python scripts/eval_xnli.py \
    --ft_adapter "$OUTDIR" \
    --data_dir "$DATA" \
    --output_dir "$RESULTS" 2>&1 | tee -a "$OUTDIR/eval_test.log"

echo "===== done $TAG  $(date)"

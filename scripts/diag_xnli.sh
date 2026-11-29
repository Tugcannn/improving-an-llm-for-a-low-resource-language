#!/bin/bash
#SBATCH --job-name=ma_xdiag
#SBATCH --output=logs/ma_xdiag_%j.out
#SBATCH --error=logs/ma_xdiag_%j.err
#SBATCH --time=01:00:00
#SBATCH --partition=lrz-hgx-h100-94x4,lrz-dgx-a100-80x8,lrz-hgx-a100-80x4,lrz-v100x2,lrz-dgx-1-v100x8,lrz-hpe-p100x4,lrz-dgx-1-p100x8
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --nodes=1

# XNLI diagnostic: per-example (true, pred, pred_calibrated) so a confusion matrix and
# per-class recall can be computed. Uses eval_generative.py unchanged apart from the
# --dump_predictions flag, so the prompt, the scoring and the letter prior are identical
# to the numbers already reported.
#
#   sbatch scripts/diag_xnli.sh base
#   sbatch scripts/diag_xnli.sh qwen25-1.5b-saas-l21-margin0.10
#
# A subset is enough for a 3x3 confusion matrix and runs ~3x faster than the full set.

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
OUT="$ROOT/results/xnli_diag"
mkdir -p "$OUT"

NAME="${1:?pass 'base' or a model directory name under models/}"
N="${2:-1500}"

echo "===== XNLI diagnostic: $NAME (n=$N) on $(hostname) ($(date)) ====="

if [ "$NAME" = "base" ]; then
    python scripts/eval_generative.py --base_model Qwen/Qwen2.5-1.5B-Instruct \
        --tasks xnli --xnli_n "$N" --dump_predictions \
        --data_dir "$DATA" --output_dir "$OUT"
else
    ADAPTER="$ROOT/models/$NAME"
    [ -f "$ADAPTER/adapter_model.safetensors" ] || { echo "no adapter at $ADAPTER"; exit 1; }
    python scripts/eval_generative.py --adapter_dir "$ADAPTER" \
        --tasks xnli --xnli_n "$N" --dump_predictions \
        --data_dir "$DATA" --output_dir "$OUT"
fi

echo "done $NAME $(date)"

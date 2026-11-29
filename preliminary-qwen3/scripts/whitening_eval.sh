#!/bin/bash
#SBATCH --job-name=white_eval
#SBATCH --output=logs/whitening_%j.out
#SBATCH --error=logs/whitening_%j.err
#SBATCH --time=03:00:00
#SBATCH --mem=40G
#SBATCH --cpus-per-task=4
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
BASE=Qwen/Qwen3-1.7B-Base
MONO_CPT="$ROOT/models/qwen3-1.7b-tr-cpt"
FINAL="$ROOT/models/qwen3-1.7b-alternating-final"
MIDDLE="$ROOT/models/qwen3-1.7b-alternating-middle"
PEAK18="$ROOT/models/qwen3-1.7b-alternating-18"

echo "Job started: $(date)"
echo "Running on:  $(hostname)"

# eigenvalue-truncated / shrinkage-regularized whitening (fixes the eps-only
# rank-deficiency blowup: fit_n=2000 pairs < hidden_size=2048)
run() {
    local MODEL="$1"
    local LAYER="$2"
    shift 2
    echo ""
    echo "########## WHITENING EVAL: model=$MODEL layer=$LAYER extra_args=[$*] ##########"
    python "$ROOT/evaluation/retrieval_whitening.py" \
        --model "$MODEL" \
        --layer "$LAYER" \
        --data_dir "$ROOT/data/datasets" \
        --parallel_data_dir "$ROOT/data/datasets/nllb_align_en_tr_200k_2k_2k" \
        --output_dir "$ROOT/results/whitening" \
        --tatoeba_n 1000 \
        --flores_n 1012 \
        --fit_n 2000 \
        --batch_size 32 \
        "$@"
}

# (model path, reading layer) pairs -- unchanged from the original 5-config sweep
declare -a MODELS=("$BASE" "$MONO_CPT" "$FINAL" "$MIDDLE" "$PEAK18")
declare -a LAYERS=(28 28 28 14 18)

for i in "${!MODELS[@]}"; do
    MODEL="${MODELS[$i]}"
    LAYER="${LAYERS[$i]}"

    run "$MODEL" "$LAYER" --k 256
    run "$MODEL" "$LAYER" --k 512
    run "$MODEL" "$LAYER" --shrinkage 0.1

    # diagnostic only (leakage): fit whitening on the test set itself, to tell
    # "whitening is numerically broken" apart from "anisotropy really is domain-specific"
    run "$MODEL" "$LAYER" --k 256 --fit_on_test
done

echo ""
echo "Job finished: $(date)"

#!/bin/bash
#SBATCH --job-name=ma_gen_all
#SBATCH --output=logs/ma_gen_all_%j.out
#SBATCH --error=logs/ma_gen_all_%j.err
#SBATCH --time=01:15:00
#SBATCH --partition=lrz-hgx-h100-94x4,lrz-dgx-a100-80x8,lrz-hgx-a100-80x4,lrz-v100x2
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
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
DATA=/dss/dsshome1/08/ge62fim2/project/data/datasets

run() {
    echo "===== $1 ($(date +%H:%M:%S)) ====="
    python scripts/eval_generative.py $2 \
        --tasks perplexity exams xnli \
        --data_dir "$DATA" --output_dir "$ROOT/results/generative"
}

run "base"     "--base_model Qwen/Qwen2.5-1.5B-Instruct"
run "layer 14" "--adapter_dir $ROOT/models/qwen25-1.5b-midalign-l14"
run "layer 21" "--adapter_dir $ROOT/models/qwen25-1.5b-midalign-l21"
run "layer 28" "--adapter_dir $ROOT/models/qwen25-1.5b-midalign-l28"
echo "ALL DONE $(date)"

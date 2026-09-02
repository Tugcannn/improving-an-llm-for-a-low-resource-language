#!/bin/bash
#SBATCH --job-name=toucan_ppl
#SBATCH --output=logs/eval_ppl_%j.out
#SBATCH --error=logs/eval_ppl_%j.err
#SBATCH --time=00:20:00
#SBATCH --mem=40G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --partition=lrz-hgx-h100-94x4,lrz-dgx-a100-80x8,lrz-hgx-a100-80x4,lrz-v100x2,lrz-dgx-1-v100x8,lrz-hpe-p100x4,lrz-dgx-1-p100x8

# Wiki perplexity ONLY (Task 3 extracted from eval_baseline.py) -- no retrieval/
# XNLI/FLORES/NLI-probe. Pass a model path/id as $1.
MODEL="${1:-/dss/dsshome1/08/ge62fim2/project/models/qwen3-1.7b-alternating-middle}"

mkdir -p logs

source /dss/dsshome1/08/ge62fim2/miniconda3/etc/profile.d/conda.sh
conda activate turco

export HF_HOME=/dss/dsshome1/08/ge62fim2/hf_cache
export HF_DATASETS_CACHE=/dss/dsshome1/08/ge62fim2/hf_cache/datasets
export HF_HUB_OFFLINE=1

echo "Job started: $(date)"
echo "Running on:  $(hostname)"
echo "Model: $MODEL"

python ../evaluation/eval_perplexity.py \
    --model "$MODEL" \
    --data_dir ../data/datasets \
    --output_dir ../results/eval \
    --wiki_n 1000 \
    --max_length 1024

echo "Job finished: $(date)"

#!/bin/bash
#SBATCH --job-name=toucan
#SBATCH --output=logs/eval_%j.out
#SBATCH --error=logs/eval_%j.err
#SBATCH --time=01:30:00
#SBATCH --mem=40G
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --partition=lrz-hgx-h100-94x4,lrz-dgx-a100-80x8,lrz-hgx-a100-80x4

# pass a model path/id as $1; defaults to the 1.7B LM-only CPT (Table Row 2)
MODEL="${1:-/dss/dsshome1/08/ge62fim2/project/models/qwen3-1.7b-alternating-middle}"
# optional $2 = hidden_states index for representation tasks (retrieval/xSIM++/NLI probe);
# -1 (default) = final layer, 14 = Qwen3-1.7B middle (matches alternating-middle training)
LAYER="${2:--1}"

mkdir -p logs

source /dss/dsshome1/08/ge62fim2/miniconda3/etc/profile.d/conda.sh
conda activate turco

export HF_HOME=/dss/dsshome1/08/ge62fim2/hf_cache
export HF_DATASETS_CACHE=/dss/dsshome1/08/ge62fim2/hf_cache/datasets
export HF_HUB_OFFLINE=1

echo "Job started: $(date)"
echo "Running on:  $(hostname)"
echo "Model: $MODEL"
echo "Repr layer: $LAYER"

python ../evaluation/eval_baseline.py \
    --model "$MODEL" \
    --data_dir ../data/datasets \
    --output_dir ../results/eval \
    --layer "$LAYER" \
    --tatoeba_n 1000 \
    --xnli_n 5010 \
    --wiki_n 1000 \
    --flores_n 1012 \
    --batch_size 8 \
    --max_length 1024

echo "Job finished: $(date)"
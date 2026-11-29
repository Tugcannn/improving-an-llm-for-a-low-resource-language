#!/bin/bash
#SBATCH --job-name=nli_probe
#SBATCH --output=logs/nli_probe_%j.out
#SBATCH --error=logs/nli_probe_%j.err
#SBATCH --time=01:30:00
#SBATCH --mem=40G
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --partition=lrz-hgx-h100-94x4,lrz-dgx-a100-80x8,lrz-hgx-a100-80x4

mkdir -p logs

source /dss/dsshome1/08/ge62fim2/miniconda3/etc/profile.d/conda.sh
conda activate turco

export HF_HOME=/dss/dsshome1/08/ge62fim2/hf_cache
export HF_DATASETS_CACHE=/dss/dsshome1/08/ge62fim2/hf_cache/datasets
export HF_HUB_OFFLINE=1

MODELS=(
    "Qwen/Qwen3-1.7B-Base"
    "/dss/dsshome1/08/ge62fim2/project/models/qwen3-1.7b-tr-cpt"
    "/dss/dsshome1/08/ge62fim2/project/models/qwen3-1.7b-alternating-final"
)

echo "Job started: $(date)"
echo "Running on:  $(hostname)"

for M in "${MODELS[@]}"; do
    echo ""
    echo "########## PROBE: $M ##########"
    python ../evaluation/nli_probe.py \
        --model "$M" \
        --data_dir ../data/datasets \
        --output_dir ../results/nli_probe \
        --train_n 40000 \
        --batch_size 32 \
        --max_length 128
done

echo "Job finished: $(date)"

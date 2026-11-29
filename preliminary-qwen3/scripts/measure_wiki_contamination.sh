#!/bin/bash
#SBATCH --job-name=wiki_contam
#SBATCH --output=logs/wiki_contam_%j.out
#SBATCH --error=logs/wiki_contam_%j.err
#SBATCH --time=00:45:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --partition=lrz-cpu
#SBATCH --qos=cpu

# Measures token-n-gram contamination between the TR-perplexity Wikipedia
# held-out set and cosmos_tr_lm_packed1024_split (the actual training corpus),
# then writes a clean subset (wiki_clean_heldout). ~4GB+ working set (flattened
# 492M-token training stream + hash arrays) -- the login node's 4GB cgroup cap
# OOM-kills this, so it runs here.

mkdir -p logs
source /dss/dsshome1/08/ge62fim2/miniconda3/etc/profile.d/conda.sh
conda activate turco

export HF_HOME=/dss/dsshome1/08/ge62fim2/hf_cache
export HF_DATASETS_CACHE=/dss/dsshome1/08/ge62fim2/hf_cache/datasets
export HF_HUB_OFFLINE=1            # tokenizer already cached from training prep
export TOKENIZERS_PARALLELISM=true

echo "Job started: $(date)"
echo "Node:        $(hostname)"
echo "Mem limit:   $(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo n/a)"

python /dss/dsshome1/08/ge62fim2/project/evaluation/measure_wiki_contamination.py "$@"

echo "Job ended: $(date)"

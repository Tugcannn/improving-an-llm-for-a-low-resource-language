#!/bin/bash
#SBATCH --job-name=nllb_align_prep
#SBATCH --output=logs/nllb_align_prep_%j.out
#SBATCH --error=logs/nllb_align_prep_%j.err
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --partition=lrz-cpu
#SBATCH --qos=cpu

# Filter + tokenize the EN-TR parallel set for L_align on a CPU compute node.
# Login node caps RAM at 4GB (OOM-kills the scan/shuffle); here we get 32GB.
# Dataset must be prefetched on the LOGIN node first (compute nodes have no internet):
#     python ../data_prep/prepare_nllb_align.py --prefetch

mkdir -p logs
source /dss/dsshome1/08/ge62fim2/miniconda3/etc/profile.d/conda.sh
conda activate turco

export HF_HOME=/dss/dsshome1/08/ge62fim2/hf_cache
export HF_DATASETS_CACHE=/dss/dsshome1/08/ge62fim2/hf_cache/datasets
export HF_HUB_OFFLINE=1            # already prefetched on login; no network on compute
export TOKENIZERS_PARALLELISM=true

echo "Job started: $(date)"
echo "Node:        $(hostname)"
echo "Mem limit:   $(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo n/a)"

python /dss/dsshome1/08/ge62fim2/project/preliminary-qwen3/data_prep/prepare_nllb_align.py \
    --target_pairs 200000 \
    "$@"      # extra args forwarded from sbatch

echo "Job ended: $(date)"

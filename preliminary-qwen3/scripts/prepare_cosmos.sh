#!/bin/bash
#SBATCH --job-name=cosmos_prep
#SBATCH --output=logs/cosmos_prep_%j.out
#SBATCH --error=logs/cosmos_prep_%j.err
#SBATCH --time=02:00:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --partition=lrz-cpu
#SBATCH --qos=cpu

# Build the 500M-token Turkish LM set on a CPU compute node.
# The login node caps RAM at 4GB (cgroup v2), which OOM-kills the memmap+shuffle;
# here we get 32GB. Shards are already in HF_HOME, so no internet is needed.

mkdir -p logs
source /dss/dsshome1/08/ge62fim2/miniconda3/etc/profile.d/conda.sh
conda activate turco

export HF_HOME=/dss/dsshome1/08/ge62fim2/hf_cache
export HF_DATASETS_CACHE=/dss/dsshome1/08/ge62fim2/hf_cache/datasets
export HF_HUB_OFFLINE=1            # shards already cached; do not hit the network
export TOKENIZERS_PARALLELISM=true

echo "Job started: $(date)"
echo "Node:        $(hostname)"
echo "Mem limit:   $(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo n/a)"

python /dss/dsshome1/08/ge62fim2/project/preliminary-qwen3/data_prep/prepare_cosmos_lm.py \
    --target_tokens 500000000 \
    --n_shards 12 \
    "$@"      # extra args (e.g. --pack --seq_len 1024 --name ...) forwarded from sbatch

echo "Job ended: $(date)"

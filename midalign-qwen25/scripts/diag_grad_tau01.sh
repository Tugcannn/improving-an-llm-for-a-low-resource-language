#!/bin/bash
#SBATCH --job-name=ma_diag_tau01
#SBATCH --output=logs/ma_diag_tau01_%j.out
#SBATCH --error=logs/ma_diag_tau01_%j.err
#SBATCH --time=00:20:00
#SBATCH --partition=lrz-hgx-h100-94x4,lrz-dgx-a100-80x8,lrz-hgx-a100-80x4,lrz-v100x2,lrz-dgx-1-v100x8,lrz-hpe-p100x4,lrz-dgx-1-p100x8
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

# Measure the g_LM / g_align balance at the temperature that DEMONSTRABLY works
# (tau=0.1 reached 86-99% R@1 in alternate training) so we can pick a lambda that
# actually balances the two objectives, instead of calibrating on tau=1.5 where the
# contrastive loss never left chance level (ln(16)=2.7726).
for TAU in 0.1 1.5; do
    echo "########## FRESH LoRA, layer 21, tau=$TAU ##########"
    python scripts/diag_grad_norms.py --align_layer 21 --lambda_weight 1.0 --temperature "$TAU"
done

echo "########## TRAINED tau=0.1 alternate adapter (l21), tau=0.1 ##########"
python scripts/diag_grad_norms.py --align_layer 21 --lambda_weight 1.0 --temperature 0.1 \
    --adapter_dir "$ROOT/models/qwen25-1.5b-midalign-l21"

echo "done $(date)"

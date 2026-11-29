#!/bin/bash
#SBATCH --job-name=ma_klsmoke
#SBATCH --output=logs/ma_klsmoke_%j.out
#SBATCH --error=logs/ma_klsmoke_%j.err
#SBATCH --time=00:25:00
#SBATCH --partition=lrz-hgx-h100-94x4,lrz-dgx-a100-80x8,lrz-hgx-a100-80x4
#SBATCH --qos=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --nodes=1

# Both KL smoke arms in ONE job.
#
# Two reasons, not just queueing:
#   - one slot instead of two, which backfills far more readily when the queue is deep
#   - both arms land on the SAME node, so the beta=0 arm can be compared against the
#     beta=0.1 arm (and against the H100 reference run) without hardware numerics
#     muddying the difference -- a comparison we already lost once today by letting one
#     arm run on a P100 where bf16 is emulated.
#
# Each arm is 20 steps and took ~1-2 min on an H100; 25 min covers both plus the slow
# conda/model-load start this cluster sometimes has.

set -euo pipefail
ROOT=/dss/dsshome1/08/ge62fim2/mid-align
cd "$ROOT"

echo "########## node: $(hostname)  start: $(date) ##########"

echo "===== ARM 1: beta = 0 (control, KL off) ====="
bash scripts/train_qwen25_tr_saas.sh 21 smoke on margin 0.10 0

echo "===== ARM 2: beta = 0.1 (KL on) ====="
bash scripts/train_qwen25_tr_saas.sh 21 smoke on margin 0.10 0.1

echo "########## done: $(date) ##########"

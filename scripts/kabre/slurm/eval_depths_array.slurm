#!/usr/bin/env bash
#SBATCH --job-name=friday-eval-depths
#SBATCH --partition=nukwa-long
#SBATCH --array=0-2
#SBATCH --exclude=nukwa-00.cnca,nukwa-01.cnca,nukwa-02.cnca,nukwa-03.cnca
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=/work/nevargas/friday-loop-train/logs/eval_depths_%A_%a.out
#SBATCH --error=/work/nevargas/friday-loop-train/logs/eval_depths_%A_%a.err
#
# Same-Weights Depth-Scaling Audit (T=1, T=2, T=3) in parallel across 3 Kabre L40S nodes!
# Evaluates all 15 Tier 1 + Tier 2 benchmarks (or ONLY=...) for the exact same adapter.
#
# Array index mapping:
#   0 -> T=1 (frozen base parity check)
#   1 -> T=2 (1 recurrence)
#   2 -> T=3 (2 recurrences)
#
# Usage:
#   # Full 15-benchmark T=1/2/3 audit on the Modal-trained glm_damp adapter:
#   sbatch /work/nevargas/friday-loop-train/scripts/kabre/slurm/eval_depths_array.slurm
#
#   # Any other adapter + custom run prefix:
#   sbatch --export=ALL,ADAPTER=runs/train_0lora_loopres_adamw/best_adapter,TAG=0lora_loopres \
#     /work/nevargas/friday-loop-train/scripts/kabre/slurm/eval_depths_array.slurm
#
#   # Quick Tier-1 only (7 benchmarks) on nukwa-l40s (4h):
#   sbatch -p nukwa-l40s --time=04:00:00 \
#     --export=ALL,ONLY=gsm8k,humaneval_plus,ifeval,ocrbench,screenspot_v2,screenspot_pro,bfcl_v3 \
#     /work/nevargas/friday-loop-train/scripts/kabre/slurm/eval_depths_array.slurm
set -euo pipefail

DEPTHS=(1 2 3)
TASK_IDX="${SLURM_ARRAY_TASK_ID:-0}"
export LOOP_STEPS="${DEPTHS[${TASK_IDX}]}"
export ADAPTER="${ADAPTER:-runs/train_0lora_glm_damp_adamw/best_adapter}"
TAG="${TAG:-0lora_glm_damp}"
export RUN_NAME="${TAG}_t${LOOP_STEPS}"

PROJECT_DIR="${WORK_BASE:-/work/${USER:-nevargas}}/friday-loop-train"
exec bash "${PROJECT_DIR}/scripts/kabre/slurm/eval.slurm"

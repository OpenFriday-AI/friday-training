#!/usr/bin/env bash
#SBATCH --job-name=friday-smoke-l40s
#SBATCH --partition=nukwa-l40s
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/work/nevargas/friday-loop-train/logs/smoke_%j.out
#SBATCH --error=/work/nevargas/friday-loop-train/logs/smoke_%j.err
#
# Quick 50-step smoke test on nukwa-l40s (4h max queue) to verify:
#   - L40S GPU (48 GB VRAM, BF16) + CUDA driver compatibility
#   - /dev/shm RAM-disk staging & cleanup
#   - End-to-end multimodal DataLoader throughput & atomic checkpointing
#
# Usage:
#   sbatch /work/nevargas/friday-loop-train/scripts/kabre/slurm/smoke.slurm
set -euo pipefail

PROJECT_DIR="${WORK_BASE:-/work/${USER:-nevargas}}/friday-loop-train"
source "${PROJECT_DIR}/scripts/kabre/slurm/_common.sh"

CONFIG_REL="${CONFIG:-configs/train_0lora_gated.yaml}"
MAX_STEPS="${MAX_STEPS:-50}"
OUT_DIR="${PROJECT_DIR}/runs/smoke_l40s"

echo "[Smoke] Running ${MAX_STEPS} steps of ${CONFIG_REL} -> ${OUT_DIR}"
"${PYTHON_BIN}" -m lfm3_loop.train \
  --config "${PROJECT_DIR}/${CONFIG_REL}" \
  --base-dir "${EFFECTIVE_BASE_DIR}" \
  --model-path "${EFFECTIVE_MODEL_PATH}" \
  --output-dir "${OUT_DIR}" \
  --num-workers 6 \
  --max-steps "${MAX_STEPS}"

echo "[Smoke] Success! Inspect ${OUT_DIR}/metrics.jsonl"

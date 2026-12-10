#!/usr/bin/env bash
#SBATCH --job-name=friday-train-l40s
#SBATCH --partition=nukwa-long
#SBATCH --exclude=nukwa-00.cnca,nukwa-01.cnca,nukwa-02.cnca,nukwa-03.cnca
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=/work/nevargas/friday-loop-train/logs/train_%j.out
#SBATCH --error=/work/nevargas/friday-loop-train/logs/train_%j.err
#
# Full L40S training job on nukwa-long (48h). Excludes V100 nodes (nukwa-00..03) and
# requests 64G RAM so Slurm strictly schedules onto the 256 GB L40S nodes (nukwa-04..10).
#
# Usage:
#   # Launch a run (48h nukwa-long):
#   sbatch --export=ALL,CONFIG=configs/train_0lora_gated.yaml \
#     /work/nevargas/friday-loop-train/scripts/kabre/slurm/train.slurm
#
#   # Launch on 24h nukwa partition instead:
#   sbatch -p nukwa --time=24:00:00 --export=ALL,CONFIG=configs/train_0lora_gated.yaml \
#     /work/nevargas/friday-loop-train/scripts/kabre/slurm/train.slurm
#
#   # Resume an interrupted run:
#   sbatch --export=ALL,CONFIG=configs/train_0lora_gated.yaml,RESUME=1 \
#     /work/nevargas/friday-loop-train/scripts/kabre/slurm/train.slurm
set -euo pipefail

PROJECT_DIR="${WORK_BASE:-/work/${USER:-nevargas}}/friday-loop-train"
source "${PROJECT_DIR}/scripts/kabre/slurm/_common.sh"

CONFIG_REL="${CONFIG:-configs/train_0lora_gated.yaml}"
CONFIG_PATH="${PROJECT_DIR}/${CONFIG_REL}"
NUM_WORKERS="${NUM_WORKERS:-8}"
RESUME="${RESUME:-0}"

RUN_NAME=$("${PYTHON_BIN}" -c "import yaml, pathlib; cfg = yaml.safe_load(open('${CONFIG_PATH}')); print(pathlib.Path(cfg['output_dir']).name)")
OUT_DIR="${PROJECT_DIR}/runs/${RUN_NAME}"

EXTRA_ARGS=()
if [ "${RESUME}" = "1" ]; then
  EXTRA_ARGS+=(--resume)
fi
if [ -n "${MAX_STEPS:-}" ]; then
  EXTRA_ARGS+=(--max-steps "${MAX_STEPS}")
fi

echo "[Train] Config=${CONFIG_REL} | Run=${RUN_NAME} | Resume=${RESUME} | Workers=${NUM_WORKERS}"
echo "[Train] Persistent output -> ${OUT_DIR}"

"${PYTHON_BIN}" -m lfm3_loop.train \
  --config "${CONFIG_PATH}" \
  --base-dir "${EFFECTIVE_BASE_DIR}" \
  --model-path "${EFFECTIVE_MODEL_PATH}" \
  --output-dir "${OUT_DIR}" \
  --num-workers "${NUM_WORKERS}" \
  "${EXTRA_ARGS[@]}"

echo "[Train] Completed ${RUN_NAME}!"

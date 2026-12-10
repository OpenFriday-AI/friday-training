#!/usr/bin/env bash
#SBATCH --job-name=friday-ablation
#SBATCH --partition=nukwa-long
#SBATCH --array=0-5
#SBATCH --exclude=nukwa-00.cnca,nukwa-01.cnca,nukwa-02.cnca,nukwa-03.cnca
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=/work/nevargas/friday-loop-train/logs/ablation_%A_%a.out
#SBATCH --error=/work/nevargas/friday-loop-train/logs/ablation_%A_%a.err
#
# Slurm Job Array sweeping all 6 controlled ablation configs across Kabre's L40S nodes.
#
# Array index mapping:
#   0: configs/train_0lora_gated.yaml
#   1: configs/train_0lora_glm_damp.yaml
#   2: configs/train_0lora_loopres.yaml
#   3: configs/train_0lora_open_muon.yaml
#   4: configs/train_loop_lora_gated.yaml
#   5: configs/train_loop_lora_glm_damp.yaml
#
# Usage:
#   # Launch all 6 in parallel (up to 6 L40S nodes):
#   sbatch /work/nevargas/friday-loop-train/scripts/kabre/slurm/ablation_array.slurm
#
#   # Limit concurrency to 3 L40S nodes at a time (polite on shared cluster):
#   sbatch --array=0-5%3 /work/nevargas/friday-loop-train/scripts/kabre/slurm/ablation_array.slurm
#
#   # Resume a specific index (e.g. task 2):
#   sbatch --array=2 --export=ALL,RESUME=1 /work/nevargas/friday-loop-train/scripts/kabre/slurm/ablation_array.slurm
set -euo pipefail

CONFIGS=(
  "configs/train_0lora_gated.yaml"
  "configs/train_0lora_glm_damp.yaml"
  "configs/train_0lora_loopres.yaml"
  "configs/train_0lora_open_muon.yaml"
  "configs/train_loop_lora_gated.yaml"
  "configs/train_loop_lora_glm_damp.yaml"
)

TASK_IDX="${SLURM_ARRAY_TASK_ID:-0}"
CONFIG_REL="${CONFIGS[${TASK_IDX}]}"

PROJECT_DIR="${WORK_BASE:-/work/${USER:-nevargas}}/friday-loop-train"
source "${PROJECT_DIR}/scripts/kabre/slurm/_common.sh"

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

echo "[Ablation ${TASK_IDX}/5] Config=${CONFIG_REL} | Run=${RUN_NAME} | Resume=${RESUME}"
"${PYTHON_BIN}" -m lfm3_loop.train \
  --config "${CONFIG_PATH}" \
  --base-dir "${EFFECTIVE_BASE_DIR}" \
  --model-path "${EFFECTIVE_MODEL_PATH}" \
  --output-dir "${OUT_DIR}" \
  --num-workers "${NUM_WORKERS}" \
  "${EXTRA_ARGS[@]}"

echo "[Ablation ${TASK_IDX}/5] Completed ${RUN_NAME}!"

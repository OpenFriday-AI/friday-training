#!/usr/bin/env bash
#SBATCH --job-name=friday-rd-loops-array
#SBATCH --partition=nukwa-long
#SBATCH --array=0-4%2
#SBATCH --exclude=nukwa-00.cnca,nukwa-01.cnca,nukwa-02.cnca,nukwa-03.cnca
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=logs/rd_loops_%A_%a.out
#SBATCH --error=logs/rd_loops_%A_%a.err
#
# [PARKED POST-v1 R&D] Optional Recurrent-Depth Ablation Array (data/archive_pre_v1/, [8, 16) cycles).
# Not on the Friday v1 critical path (`configs/friday_v1_sft_t1.yaml` -> `configs/friday_v1_mgpo.yaml`).
#
# Array index mapping:
#   0: configs/rd_loops/t1_lora_control.yaml         (Control: param-matched T=1 LoRA r=32)
#   1: configs/rd_loops/0lora_gated.yaml             (Pure recurrence: 0-LoRA gated bridge)
#   2: configs/rd_loops/0lora_loopres.yaml           (Pure recurrence: 0-LoRA LoopRes W=2 bridge)
#   3: configs/rd_loops/per_loop_lora_gated.yaml     (Main: Per-Loop LoRA r=16 + gated bridge)
#   4: configs/rd_loops/shared_loop_lora_gated.yaml  (Ablation: Shared-Loop LoRA r=16 + gated bridge)
#
# Usage:
#   # Launch full 5-way matrix (max 2 L40S nodes at a time):
#   sbatch scripts/kabre/slurm/rd_loops_array.slurm
#
#   # Launch main hypothesis + non-recurrent control first:
#   sbatch --array=0,3 scripts/kabre/slurm/rd_loops_array.slurm
#
#   # Resume a specific task index (e.g. task 3):
#   sbatch --array=3 --export=ALL,RESUME=1 scripts/kabre/slurm/rd_loops_array.slurm
set -euo pipefail

CONFIGS=(
  "configs/rd_loops/t1_lora_control.yaml"
  "configs/rd_loops/0lora_gated.yaml"
  "configs/rd_loops/0lora_loopres.yaml"
  "configs/rd_loops/per_loop_lora_gated.yaml"
  "configs/rd_loops/shared_loop_lora_gated.yaml"
)

TASK_IDX="${SLURM_ARRAY_TASK_ID:-0}"
CONFIG_REL="${CONFIGS[${TASK_IDX}]}"

PROJECT_DIR="${WORK_BASE:-/work/${USER}}/friday-loop-train"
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

echo "[RDLoops ${TASK_IDX}/4] Config=${CONFIG_REL} | Run=${RUN_NAME} | Base=${EFFECTIVE_BASE_DIR} | Resume=${RESUME}"
"${PYTHON_BIN}" -m lfm3_loop.train \
  --config "${CONFIG_PATH}" \
  --base-dir "${EFFECTIVE_BASE_DIR}" \
  --model-path "${EFFECTIVE_MODEL_PATH}" \
  --output-dir "${OUT_DIR}" \
  --num-workers "${NUM_WORKERS}" \
  "${EXTRA_ARGS[@]}"

echo "[RDLoops ${TASK_IDX}/4] Completed ${RUN_NAME}!"

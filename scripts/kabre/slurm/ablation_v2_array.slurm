#!/usr/bin/env bash
#SBATCH --job-name=friday-ablation-v2
#SBATCH --partition=nukwa-long
#SBATCH --array=0-4%2
#SBATCH --exclude=nukwa-00.cnca,nukwa-01.cnca,nukwa-02.cnca,nukwa-03.cnca
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=logs/ablation_v2_%A_%a.out
#SBATCH --error=logs/ablation_v2_%A_%a.err
#
# Clean v2 RQ1/RQ2/RQ3 Controlled Ablation Array (data/processed_v2, gate-collapse kill-switch).
#
# Array index mapping:
#   0: configs/v2_control_t1_lora.yaml          (RQ3 control: param-matched T=1 LoRA r=32)
#   1: configs/v2_0lora_gated.yaml              (RQ1: 0-LoRA gated bridge, gate_init_bias=0.0)
#   2: configs/v2_0lora_loopres.yaml            (RQ1: 0-LoRA LoopRes W=2 bridge)
#   3: configs/v2_loop_lora_gated.yaml          (RQ2 main: Per-Loop LoRA r=16 + gated bridge)
#   4: configs/v2_shared_loop_lora_gated.yaml   (RQ2 ablation: Shared-Loop LoRA r=16 + gated bridge)
#
# Usage:
#   # Launch full 5-way matrix (max 2 L40S nodes at a time):
#   sbatch scripts/kabre/slurm/ablation_v2_array.slurm
#
#   # Launch only RQ2 main + RQ3 control first:
#   sbatch --array=0,3 scripts/kabre/slurm/ablation_v2_array.slurm
#
#   # Resume a specific task index (e.g. task 3):
#   sbatch --array=3 --export=ALL,RESUME=1 scripts/kabre/slurm/ablation_v2_array.slurm
set -euo pipefail

CONFIGS=(
  "configs/v2_control_t1_lora.yaml"
  "configs/v2_0lora_gated.yaml"
  "configs/v2_0lora_loopres.yaml"
  "configs/v2_loop_lora_gated.yaml"
  "configs/v2_shared_loop_lora_gated.yaml"
)

TASK_IDX="${SLURM_ARRAY_TASK_ID:-0}"
CONFIG_REL="${CONFIGS[${TASK_IDX}]}"

# Stage data/processed_v2 instead of legacy data/processed
export STAGE_TRAIN_DATA=0
PROJECT_DIR="${WORK_BASE:-/work/${USER}}/friday-loop-train"
source "${PROJECT_DIR}/scripts/kabre/slurm/_common.sh"

if [ "${STAGE_IN_SHM:-1}" = "1" ] && [ -d "${SHM_DIR:-}" ] && [ -d "${DATA_DIR}/data/processed_v2" ]; then
  echo "[Kabre-v2] Staging data/processed_v2 -> ${SHM_DIR}/data/processed_v2 ..."
  mkdir -p "${SHM_DIR}/data"
  cp -r "${DATA_DIR}/data/processed_v2" "${SHM_DIR}/data/"
  if [ -f "${DATA_DIR}/images.tar" ]; then
    echo "[Kabre-v2] Unpacking images.tar -> ${SHM_DIR}/ ..."
    tar -xf "${DATA_DIR}/images.tar" -C "${SHM_DIR}"
  fi
  EFFECTIVE_BASE_DIR="${SHM_DIR}"
fi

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

echo "[Ablation-v2 ${TASK_IDX}/4] Config=${CONFIG_REL} | Run=${RUN_NAME} | Base=${EFFECTIVE_BASE_DIR} | Resume=${RESUME}"
"${PYTHON_BIN}" -m lfm3_loop.train \
  --config "${CONFIG_PATH}" \
  --base-dir "${EFFECTIVE_BASE_DIR}" \
  --model-path "${EFFECTIVE_MODEL_PATH}" \
  --output-dir "${OUT_DIR}" \
  --num-workers "${NUM_WORKERS}" \
  "${EXTRA_ARGS[@]}"

echo "[Ablation-v2 ${TASK_IDX}/4] Completed ${RUN_NAME}!"

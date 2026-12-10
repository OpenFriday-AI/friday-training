#!/usr/bin/env bash
#SBATCH --job-name=friday-eval-l40s
#SBATCH --partition=nukwa-long
#SBATCH --exclude=nukwa-00.cnca,nukwa-01.cnca,nukwa-02.cnca,nukwa-03.cnca
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --time=48:00:00
#SBATCH --output=/work/nevargas/friday-loop-train/logs/eval_%j.out
#SBATCH --error=/work/nevargas/friday-loop-train/logs/eval_%j.err
#
# High-throughput direct in-process batched 15-benchmark BF16 suite on a single Kabre L40S node.
# Supports single-depth (LOOP_STEPS=2) or single-load sequential multi-depth sweeps
# (LOOP_STEPS_LIST=1,2,3) with zero HTTP/JPEG/Base64 overhead, length-sorted batching,
# active-row cache compaction, and /dev/shm RAM-disk staging.
#
# Usage:
#   # 1. Single-node full T=1,2,3 sweep (loads model once, sweeps all 3 depths sequentially):
#   sbatch --export=ALL,ADAPTER=runs/train_0lora_glm_damp_adamw/best_adapter,LOOP_STEPS_LIST="1,2,3",RUN_NAME=0lora_glm_damp \
#     /work/nevargas/friday-loop-train/scripts/kabre/slurm/eval.slurm
#
#   # 2. Single depth (T=2) full 15 benchmarks:
#   sbatch --export=ALL,ADAPTER=runs/train_0lora_glm_damp_adamw/best_adapter,LOOP_STEPS=2,RUN_NAME=glm_damp_t2 \
#     /work/nevargas/friday-loop-train/scripts/kabre/slurm/eval.slurm
#
#   # 3. Fast Tier-1 only (7 benchmarks) on nukwa-l40s (4h) across T=1,2,3:
#   sbatch -p nukwa-l40s --time=04:00:00 \
#     --export=ALL,ADAPTER=runs/train_0lora_glm_damp_adamw/best_adapter,LOOP_STEPS_LIST="1,2,3",RUN_NAME=glm_damp_tier1,ONLY=gsm8k,humaneval_plus,ifeval,ocrbench,screenspot_v2,screenspot_pro,bfcl_v3 \
#     /work/nevargas/friday-loop-train/scripts/kabre/slurm/eval.slurm
#
#   # 4. Quick smoke check (LIMIT=20 per benchmark on nukwa-l40s):
#   sbatch -p nukwa-l40s --time=00:30:00 \
#     --export=ALL,ADAPTER=runs/train_0lora_glm_damp_adamw/best_adapter,LOOP_STEPS_LIST="1,2,3",RUN_NAME=smoke_eval,LIMIT=20 \
#     /work/nevargas/friday-loop-train/scripts/kabre/slurm/eval.slurm
set -euo pipefail

export STAGE_TRAIN_DATA=0
export STAGE_MODEL_IN_SHM=1

PROJECT_DIR="${WORK_BASE:-/work/${USER:-nevargas}}/friday-loop-train"
source "${PROJECT_DIR}/scripts/kabre/slurm/_common.sh"

ADAPTER_REL="${ADAPTER:-}"
LOOP_STEPS="${LOOP_STEPS:-1}"
LOOP_STEPS_LIST="${LOOP_STEPS_LIST:-}"
RUN_NAME="${RUN_NAME:-eval_t${LOOP_STEPS}_${SLURM_JOB_ID:-local}}"
ONLY="${ONLY:-}"
LIMIT="${LIMIT:-0}"
COMPARE_TO="${COMPARE_TO:-}"
BATCH_SIZE="${BATCH_SIZE:-64}"
VISION_BATCH_SIZE="${VISION_BATCH_SIZE:-24}"
AUDIO_BATCH_SIZE="${AUDIO_BATCH_SIZE:-16}"
PREFETCH_WORKERS="${PREFETCH_WORKERS:-12}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"
COMPILE="${COMPILE:-0}"
STAGE_BENCH_IN_SHM="${STAGE_BENCH_IN_SHM:-1}"

BENCH_ROOT="${DATA_DIR}/data/benchmarks"
EVAL_OUT_DIR="${PROJECT_DIR}/eval_runs"
mkdir -p "${EVAL_OUT_DIR}"

# Stage benchmarks into /dev/shm (RAM disk on 256 GB L40S nodes) if space permits
if [ "${STAGE_BENCH_IN_SHM}" = "1" ] && [ -d "${SHM_DIR:-}" ] && [ -d "${BENCH_ROOT}" ]; then
  BENCH_KB=$(du -sk "${BENCH_ROOT}" 2>/dev/null | awk '{print $1}')
  SHM_FREE_KB=$(df -Pk /dev/shm | awk 'NR==2 {print $4}')
  # Keep at least 16 GB free in /dev/shm after staging
  if [ -n "${BENCH_KB}" ] && [ $((SHM_FREE_KB - BENCH_KB)) -gt 16777216 ]; then
    echo "[Eval] Staging data/benchmarks ($((BENCH_KB / 1024)) MB) -> ${SHM_DIR}/data/benchmarks ..."
    mkdir -p "${SHM_DIR}/data"
    cp -r "${BENCH_ROOT}" "${SHM_DIR}/data/"
    BENCH_ROOT="${SHM_DIR}/data/benchmarks"
  else
    echo "[Eval] Skipping /dev/shm benchmark staging (need $((BENCH_KB / 1024)) MB + 16 GB headroom, free $((SHM_FREE_KB / 1024)) MB)."
  fi
fi

BENCH_ARGS=(
  "${PROJECT_DIR}/evals/run_benchmarks.py"
  --direct-model "${EFFECTIVE_MODEL_PATH}"
  --dtype bf16
  --attn-implementation "${ATTN_IMPL}"
  --batch-size "${BATCH_SIZE}"
  --vision-batch-size "${VISION_BATCH_SIZE}"
  --audio-batch-size "${AUDIO_BATCH_SIZE}"
  --prefetch-workers "${PREFETCH_WORKERS}"
  --run-name "${RUN_NAME}"
  --output-dir "${EVAL_OUT_DIR}"
  --bench-root "${BENCH_ROOT}"
  --limit "${LIMIT}"
)

if [ -n "${LOOP_STEPS_LIST}" ]; then
  BENCH_ARGS+=(--loop-steps-list "${LOOP_STEPS_LIST}")
else
  BENCH_ARGS+=(--loop-steps "${LOOP_STEPS}")
fi

if [ -n "${ADAPTER_REL}" ]; then
  if [[ "${ADAPTER_REL}" = /* ]]; then
    ADAPTER_ABS="${ADAPTER_REL}"
  else
    ADAPTER_ABS="${PROJECT_DIR}/${ADAPTER_REL}"
  fi
  BENCH_ARGS+=(--loop-adapter "${ADAPTER_ABS}")
fi

if [ "${COMPILE}" = "1" ]; then
  BENCH_ARGS+=(--compile)
fi

if [ -n "${ONLY}" ]; then
  BENCH_ARGS+=(--only "${ONLY}")
fi

if [ -n "${COMPARE_TO}" ]; then
  BENCH_ARGS+=(--compare-to "${COMPARE_TO}")
fi

cd "${PROJECT_DIR}"
echo "[Eval] Direct batched run | Run=${RUN_NAME} | Depths=${LOOP_STEPS_LIST:-T=${LOOP_STEPS}} | Adapter=${ADAPTER_REL:-<base>}"
echo "[Eval] Batch sizes: text=${BATCH_SIZE}, vision=${VISION_BATCH_SIZE}, audio=${AUDIO_BATCH_SIZE}, prefetch=${PREFETCH_WORKERS}"
echo "[Eval] Bench root: ${BENCH_ROOT} | Only=${ONLY:-ALL} | Limit=${LIMIT}"

"${PYTHON_BIN}" "${BENCH_ARGS[@]}"

echo "[Eval] Completed ${RUN_NAME}! Results saved under ${EVAL_OUT_DIR}/"

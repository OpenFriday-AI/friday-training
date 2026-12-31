#!/usr/bin/env bash
#SBATCH --job-name=friday-eval-gate-v2
#SBATCH --partition=nukwa-l40s
#SBATCH --exclude=nukwa-00.cnca,nukwa-01.cnca,nukwa-02.cnca,nukwa-03.cnca
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/eval_gate_%j.out
#SBATCH --error=logs/eval_gate_%j.err
#
# Fast Tier-1 Eval Gate (~25-45 min on 1 L40S, nukwa-l40s) + automated diagnostic check.
# Runs the 6 highest-signal benchmarks across LOOP_STEPS_LIST, then invokes check_eval_gate.py
# to verify zero errors, fake ```output rate, </think> leaks, bfcl_v3 live_irrelevance, and
# same-weights T=2/3 vs T=1 deltas.
#
# Usage (pass env vars BEFORE sbatch so Slurm --export doesn't split on commas):
#   # Looped adapter gate (T=1,2,3):
#   ADAPTER=runs/v2_loop_lora_gated_adamw/best_adapter \
#   RUN_NAME=v2_loop_lora_gated \
#   LOOP_STEPS_LIST="1,2,3" \
#     sbatch scripts/kabre/slurm/eval_gate_v2.slurm
#
#   # RQ3 T=1 Standard LoRA control:
#   ADAPTER=runs/v2_control_t1_lora_r32_adamw/best_adapter \
#   RUN_NAME=v2_control_t1_lora \
#   LOOP_STEPS_LIST="1" \
#     sbatch scripts/kabre/slurm/eval_gate_v2.slurm
set -euo pipefail

export ONLY="${ONLY:-gsm8k,math500,mmstar,bfcl_v3,screenspot_v2,docvqa}"
export LOOP_STEPS_LIST="${LOOP_STEPS_LIST:-1,2,3}"
export RUN_NAME="${RUN_NAME:-gate_v2_${SLURM_JOB_ID:-local}}"

PROJECT_DIR="${WORK_BASE:-/work/${USER}}/friday-loop-train"
bash "${PROJECT_DIR}/scripts/kabre/slurm/eval.slurm"

PYTHON_BIN="${WORK_BASE:-/work/${USER}}/envs/friday-loop/bin/python"
echo ""
echo "[Gate] Running automated diagnostic check for ${RUN_NAME} (depths=${LOOP_STEPS_LIST})..."
"${PYTHON_BIN}" "${PROJECT_DIR}/evals/check_eval_gate.py" \
  --eval-dir "${PROJECT_DIR}/eval_runs" \
  --run-name "${RUN_NAME}" \
  --depths "${LOOP_STEPS_LIST}" \
  --json-out "${PROJECT_DIR}/eval_runs/${RUN_NAME}_gate_report.json"

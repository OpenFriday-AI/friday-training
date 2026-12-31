#!/usr/bin/env bash
#SBATCH --job-name=friday-phase1-gate
#SBATCH --partition=nukwa-l40s
#SBATCH --exclude=nukwa-00.cnca,nukwa-01.cnca,nukwa-02.cnca,nukwa-03.cnca
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/phase1_gate_%j.out
#SBATCH --error=logs/phase1_gate_%j.err
#
# Fast Tier-1 Eval Gate (~25-45 min on 1 L40S, nukwa-l40s) + automated diagnostic check.
# Runs the 6 highest-signal benchmarks across LOOP_STEPS_LIST, then invokes check_eval_gate.py
# to verify zero errors, fake ```output rate, </think> leaks, bfcl_v3 live_irrelevance, and
# same-weights T=2/3 vs T=1 deltas.
#
# Usage (pass env vars BEFORE sbatch so Slurm --export doesn't split on commas):
#   # Looped adapter gate (T=1,2,3):
#   ADAPTER=runs/phase1_loop_lora_gated/best_adapter \
#   RUN_NAME=phase1_loop_lora_gated \
#   LOOP_STEPS_LIST="1,2,3" \
#     sbatch scripts/kabre/slurm/phase1_eval_gate.slurm
#
#   # Non-recurrent T=1 LoRA control:
#   ADAPTER=runs/phase1_control_t1_lora_r32/best_adapter \
#   RUN_NAME=phase1_control_t1_lora_r32 \
#   LOOP_STEPS_LIST="1" \
#     sbatch scripts/kabre/slurm/phase1_eval_gate.slurm
set -euo pipefail

export ONLY="${ONLY:-gsm8k,math500,mmstar,bfcl_v3,screenspot_v2,docvqa}"
export LOOP_STEPS_LIST="${LOOP_STEPS_LIST:-1,2,3}"
export RUN_NAME="${RUN_NAME:-phase1_gate_${SLURM_JOB_ID:-local}}"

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

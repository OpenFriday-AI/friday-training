#!/usr/bin/env bash
# Local helper to sync code, datasets, model weights, and trained adapters with Kabre (CNCA).
#
# Usage (from friday-loop-train/ on your local machine):
#   bash scripts/kabre/sync.sh push-code
#   bash scripts/kabre/sync.sh push-data
#   bash scripts/kabre/sync.sh push-benchmarks
#   bash scripts/kabre/sync.sh push-model
#   bash scripts/kabre/sync.sh push-runs
#   bash scripts/kabre/sync.sh push-all
#   bash scripts/kabre/sync.sh pull-runs          # pulls adapters & metrics (skips heavy latest_ckpt/)
#   bash scripts/kabre/sync.sh pull-runs --full   # pulls everything including latest_ckpt/
#   bash scripts/kabre/sync.sh pull-evals
#
# Override host if your ~/.ssh/config uses a custom alias:
#   KABRE_HOST=kabre bash scripts/kabre/sync.sh push-code
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

if [ -f "${LOCAL_ROOT}/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  source "${LOCAL_ROOT}/.env"
  set +a
fi

KABRE_USER="${KABRE_USER:-${USER}}"
KABRE_PORT="${KABRE_PORT:-22022}"
if [ -z "${KABRE_HOST:-}" ]; then
  echo "[ERROR] KABRE_HOST is not set. Define KABRE_USER and KABRE_HOST in .env (see .env.example)." >&2
  exit 1
fi
# Reuse one SSH master connection so `push-all` (and back-to-back sync commands) prompt once.
MUX_DIR="${XDG_RUNTIME_DIR:-${HOME}/.ssh}"
mkdir -p "${MUX_DIR}"
chmod 700 "${MUX_DIR}" 2>/dev/null || true
CTRL_PATH="${MUX_DIR}/kabre_cm_%C"
SSH_MUX_OPTS=(
  -o ControlMaster=auto
  -o "ControlPath=${CTRL_PATH}"
  -o "ControlPersist=${SSH_CONTROL_PERSIST:-10m}"
  -o ServerAliveInterval=30
  -o ServerAliveCountMax=6
)
SSH_CMD=(ssh -p "${KABRE_PORT}" "${SSH_MUX_OPTS[@]}")
RSYNC_SSH="ssh -p ${KABRE_PORT} -o ControlMaster=auto -o ControlPath=${CTRL_PATH} -o ControlPersist=${SSH_CONTROL_PERSIST:-10m} -o ServerAliveInterval=30 -o ServerAliveCountMax=6"
REMOTE_WORK="${WORK_BASE:-/work/${KABRE_USER}}/friday-loop-train"
REMOTE_DATA="${DATA_BASE:-/data/${KABRE_USER}}/friday-loop-train"
REMOTE_DIRS_READY=0

cmd="${1:-help}"
shift || true

ensure_remote_dirs() {
  if [ "${REMOTE_DIRS_READY}" -eq 1 ]; then
    return 0
  fi
  "${SSH_CMD[@]}" "${KABRE_HOST}" "mkdir -p ${REMOTE_WORK}/logs ${REMOTE_WORK}/runs ${REMOTE_WORK}/eval_runs ${REMOTE_DATA}/data ${REMOTE_DATA}/models"
  REMOTE_DIRS_READY=1
}

push_code() {
  echo "=== Syncing code, configs, scripts, evals, tests -> ${KABRE_HOST}:${REMOTE_WORK} ==="
  ensure_remote_dirs
  rsync -avP --delete -e "${RSYNC_SSH}" \
    --exclude '__pycache__/' \
    --exclude '*.pyc' \
    --exclude '.pytest_cache/' \
    "${LOCAL_ROOT}/src" \
    "${LOCAL_ROOT}/configs" \
    "${LOCAL_ROOT}/scripts" \
    "${LOCAL_ROOT}/evals" \
    "${LOCAL_ROOT}/tests" \
    "${KABRE_HOST}:${REMOTE_WORK}/"
}

push_data() {
  echo "=== Syncing data/processed_v1 + data/bundles/images.tar -> ${KABRE_HOST}:${REMOTE_DATA} ==="
  ensure_remote_dirs
  rsync -avP -e "${RSYNC_SSH}" \
    "${LOCAL_ROOT}/data/processed_v1" \
    "${KABRE_HOST}:${REMOTE_DATA}/data/"

  if [ -f "${LOCAL_ROOT}/data/bundles/images.tar" ]; then
    rsync -avP -e "${RSYNC_SSH}" \
      "${LOCAL_ROOT}/data/bundles/images.tar" \
      "${KABRE_HOST}:${REMOTE_DATA}/images.tar"
  else
    echo "[warn] ${LOCAL_ROOT}/data/bundles/images.tar not found."
    echo "       Run '.venv/bin/python scripts/data/pack_data_bundle.py' first if multimodal training needs images."
  fi
}

push_benchmarks() {
  echo "=== Syncing data/benchmarks (~7.0 GB) -> ${KABRE_HOST}:${REMOTE_DATA}/data/benchmarks/ ==="
  ensure_remote_dirs
  rsync -avP -e "${RSYNC_SSH}" \
    "${LOCAL_ROOT}/data/benchmarks" \
    "${KABRE_HOST}:${REMOTE_DATA}/data/"
}

push_model() {
  echo "=== Syncing models/LFM3-Omni-2B (~4.2 GB) -> ${KABRE_HOST}:${REMOTE_DATA}/models/ ==="
  ensure_remote_dirs
  rsync -avP -e "${RSYNC_SSH}" \
    "${LOCAL_ROOT}/models/LFM3-Omni-2B" \
    "${KABRE_HOST}:${REMOTE_DATA}/models/"
}

push_runs() {
  echo "=== Syncing local adapters (runs/*/best_adapter + metrics) -> ${KABRE_HOST}:${REMOTE_WORK}/runs/ ==="
  ensure_remote_dirs
  rsync -avP -e "${RSYNC_SSH}" \
    --exclude 'latest_ckpt/' \
    --exclude '.tmp_*' \
    --exclude '.old_*' \
    "${LOCAL_ROOT}/runs/" "${KABRE_HOST}:${REMOTE_WORK}/runs/"
}

pull_runs() {
  local include_ckpt=0
  if [ "${1:-}" = "--full" ]; then
    include_ckpt=1
  fi
  mkdir -p "${LOCAL_ROOT}/runs"
  echo "=== Pulling runs from ${KABRE_HOST}:${REMOTE_WORK}/runs/ -> ${LOCAL_ROOT}/runs/ ==="
  if [ "${include_ckpt}" -eq 1 ]; then
    rsync -avP -e "${RSYNC_SSH}" "${KABRE_HOST}:${REMOTE_WORK}/runs/" "${LOCAL_ROOT}/runs/"
  else
    rsync -avP -e "${RSYNC_SSH}" \
      --exclude 'latest_ckpt/' \
      --exclude '.tmp_*' \
      --exclude '.old_*' \
      "${KABRE_HOST}:${REMOTE_WORK}/runs/" "${LOCAL_ROOT}/runs/"
  fi
}

pull_evals() {
  mkdir -p "${LOCAL_ROOT}/eval_runs"
  echo "=== Pulling eval_runs from ${KABRE_HOST}:${REMOTE_WORK}/eval_runs/ -> ${LOCAL_ROOT}/eval_runs/ ==="
  rsync -avP -e "${RSYNC_SSH}" "${KABRE_HOST}:${REMOTE_WORK}/eval_runs/" "${LOCAL_ROOT}/eval_runs/"
}

case "${cmd}" in
  push-code)       push_code ;;
  push-data)       push_data ;;
  push-benchmarks) push_benchmarks ;;
  push-model)      push_model ;;
  push-runs)       push_runs ;;
  push-all)        ensure_remote_dirs; push_code; push_data; push_benchmarks; push_model; push_runs ;;
  pull-runs)       pull_runs "$@" ;;
  pull-evals)      pull_evals ;;
  close)           "${SSH_CMD[@]}" -O exit "${KABRE_HOST}" 2>/dev/null || true ;;
  *)
    cat <<EOF
Usage: bash scripts/kabre/sync.sh <command>

Commands:
  push-code             Sync src/, configs/, scripts/, evals/, tests/ to ${REMOTE_WORK}
  push-data             Sync data/processed_v1/ + data/bundles/images.tar to ${REMOTE_DATA}
  push-benchmarks       Sync data/benchmarks/ (~7.0 GB) to ${REMOTE_DATA}/data/benchmarks/
  push-model            Sync models/LFM3-Omni-2B/ (~4.2 GB) to ${REMOTE_DATA}/models/
  push-runs             Sync local trained adapters (runs/) to ${REMOTE_WORK}/runs/
  push-all              Push code, data, benchmarks, model, and local adapters
  pull-runs [--full]    Download runs/ (adapters + metrics; add --full for latest_ckpt/)
  pull-evals            Download benchmark results (eval_runs/)
  close                 Close the multiplexed SSH master connection early

Note: Uses OpenSSH ControlMaster (1 login across push-all; persists ${SSH_CONTROL_PERSIST:-10m}).

Environment overrides:
  KABRE_HOST=${KABRE_HOST}
  KABRE_PORT=${KABRE_PORT}
  KABRE_USER=${KABRE_USER}
EOF
    ;;
esac

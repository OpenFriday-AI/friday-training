#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOOP_TRAIN_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [ -f "${LOOP_TRAIN_DIR}/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  source "${LOOP_TRAIN_DIR}/.env"
  set +a
fi

resolve_openfriday_dir() {
  for cand in \
    "${OPENFRIDAY_DIR:-}" \
    "${LOOP_TRAIN_DIR}/../OpenFriday" \
    "${HOME}/OpenFriday" \
    "${LOOP_TRAIN_DIR}/../Jarvis"; do
    if [ -n "${cand}" ] && [ -d "${cand}" ]; then
      (cd "${cand}" && pwd)
      return 0
    fi
  done
  return 1
}

OPENFRIDAY_REPO="$(resolve_openfriday_dir)" || {
  echo "[ERROR] Could not locate OpenFriday checkout. Set OPENFRIDAY_DIR in .env (see .env.example)." >&2
  exit 1
}

IMAGE="friday-distill:latest"
WORKERS="${WORKERS:-4}"
MEMORY="${MEMORY:-2g}"
CPUS="${CPUS:-4}"

docker build -t "${IMAGE}" -f "${LOOP_TRAIN_DIR}/docker/Dockerfile.distill" "${LOOP_TRAIN_DIR}/docker"

exec docker run --rm \
  --name friday-distill-run \
  --memory="${MEMORY}" \
  --memory-swap="${MEMORY}" \
  --cpus="${CPUS}" \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -e OPENFRIDAY_DIR=/workspace/OpenFriday \
  -v "${OPENFRIDAY_REPO}:/workspace/OpenFriday:ro" \
  -v "${LOOP_TRAIN_DIR}:/workspace/friday-loop-train" \
  "${IMAGE}" \
  --workers "${WORKERS}" \
  --out-dir /workspace/friday-loop-train/data/distill/runs/tinsel_alpha \
  "$@"

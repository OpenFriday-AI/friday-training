#!/usr/bin/env bash
set -euo pipefail

PROJECT_PARENT="/home/neithanvv/Desktop/Projects/Friday"
IMAGE="friday-distill:latest"
WORKERS="${WORKERS:-4}"
MEMORY="${MEMORY:-2g}"
CPUS="${CPUS:-4}"

docker build -t "${IMAGE}" -f "${PROJECT_PARENT}/friday-loop-train/docker/Dockerfile.distill" "${PROJECT_PARENT}/friday-loop-train/docker"

exec docker run --rm \
  --name friday-distill-run \
  --memory="${MEMORY}" \
  --memory-swap="${MEMORY}" \
  --cpus="${CPUS}" \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -v "${PROJECT_PARENT}/Jarvis:/workspace/Jarvis:ro" \
  -v "${PROJECT_PARENT}/friday-loop-train:/workspace/friday-loop-train" \
  "${IMAGE}" \
  --workers "${WORKERS}" \
  --out-dir /workspace/friday-loop-train/data/distill/runs/tinsel_alpha \
  "$@"

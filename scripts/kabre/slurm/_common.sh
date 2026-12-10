#!/usr/bin/env bash
# Shared runtime & RAM-disk (/dev/shm) staging helper for Kabre Slurm jobs.
# Sourced by scripts/slurm/kabre_*.slurm.
set -euo pipefail

KABRE_USER="${KABRE_USER:-${USER:-nevargas}}"
WORK_BASE="${WORK_BASE:-/work/${KABRE_USER}}"
DATA_BASE="${DATA_BASE:-/data/${KABRE_USER}}"
PROJECT_DIR="${WORK_BASE}/friday-loop-train"
DATA_DIR="${DATA_BASE}/friday-loop-train"
VENV_DIR="${WORK_BASE}/envs/friday-loop"

# Keep /home/$USER (10 GB quota) completely untouched and disable network calls on compute nodes
export HF_HOME="${DATA_DIR}/.cache/huggingface"
export TORCH_HOME="${WORK_BASE}/.cache/torch"
export TRITON_CACHE_DIR="${WORK_BASE}/.cache/triton"
export TORCHINDUCTOR_CACHE_DIR="${WORK_BASE}/.cache/torchinductor"
export XDG_CACHE_HOME="${WORK_BASE}/.cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export USE_HUB_KERNELS=0
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTHONUNBUFFERED=1
export PYTHONPATH="${PROJECT_DIR}/src"

# Load CUDA module if available (PyTorch cu124 wheels also bundle CUDA libs)
if command -v module >/dev/null 2>&1; then
  module load cuda/12.4.0 2>/dev/null || true
fi

if [ ! -x "${VENV_DIR}/bin/python" ]; then
  echo "[ERROR] Virtualenv not found at ${VENV_DIR}. Run 'bash scripts/kabre/setup.sh' on the login node first." >&2
  exit 1
fi
PYTHON_BIN="${VENV_DIR}/bin/python"

# Stage dataset (+ optionally model) into /dev/shm (RAM disk on 256 GB L40S nodes)
# to eliminate shared-filesystem small-file bottlenecks.
STAGE_IN_SHM="${STAGE_IN_SHM:-1}"
STAGE_TRAIN_DATA="${STAGE_TRAIN_DATA:-1}"
STAGE_MODEL_IN_SHM="${STAGE_MODEL_IN_SHM:-1}"
JOB_TAG="${SLURM_JOB_ID:-$$}_${SLURM_ARRAY_TASK_ID:-0}"
SHM_DIR="/dev/shm/friday_${KABRE_USER}_${JOB_TAG}"

cleanup_shm() {
  if [ -d "${SHM_DIR}" ]; then
    echo "[Kabre] Cleaning up RAM staging dir ${SHM_DIR} ..."
    rm -rf "${SHM_DIR}"
  fi
}

if [ "${STAGE_IN_SHM}" = "1" ] && [ -w "/dev/shm" ]; then
  SHM_AVAIL_KB=$(df -Pk /dev/shm | awk 'NR==2 {print $4}')
  # Require at least 12 GB free in /dev/shm before staging
  if [ "${SHM_AVAIL_KB:-0}" -gt 12582912 ]; then
    trap cleanup_shm EXIT INT TERM
    mkdir -p "${SHM_DIR}"

    if [ "${STAGE_TRAIN_DATA}" = "1" ]; then
      mkdir -p "${SHM_DIR}/data"
      echo "[Kabre] Staging data/processed -> ${SHM_DIR}/data/processed ..."
      cp -r "${DATA_DIR}/data/processed" "${SHM_DIR}/data/"

      if [ -f "${DATA_DIR}/images.tar" ]; then
        echo "[Kabre] Unpacking images.tar -> ${SHM_DIR}/ ..."
        tar -xf "${DATA_DIR}/images.tar" -C "${SHM_DIR}"
      fi
      EFFECTIVE_BASE_DIR="${SHM_DIR}"
    else
      EFFECTIVE_BASE_DIR="${DATA_DIR}"
    fi

    if [ "${STAGE_MODEL_IN_SHM}" = "1" ] && [ -d "${DATA_DIR}/models/LFM3-Omni-2B" ]; then
      echo "[Kabre] Staging LFM3-Omni-2B (~4.2 GB) -> ${SHM_DIR}/models/LFM3-Omni-2B ..."
      mkdir -p "${SHM_DIR}/models"
      cp -r "${DATA_DIR}/models/LFM3-Omni-2B" "${SHM_DIR}/models/"
      EFFECTIVE_MODEL_PATH="${SHM_DIR}/models/LFM3-Omni-2B"
    else
      EFFECTIVE_MODEL_PATH="${DATA_DIR}/models/LFM3-Omni-2B"
    fi
  else
    echo "[Kabre] /dev/shm has <12 GB free; falling back to ${DATA_DIR}."
    EFFECTIVE_BASE_DIR="${DATA_DIR}"
    EFFECTIVE_MODEL_PATH="${DATA_DIR}/models/LFM3-Omni-2B"
  fi
else
  EFFECTIVE_BASE_DIR="${DATA_DIR}"
  EFFECTIVE_MODEL_PATH="${DATA_DIR}/models/LFM3-Omni-2B"
fi

echo "=== Kabre Job Info ==="
echo "Host: $(hostname) | JobID: ${SLURM_JOB_ID:-local} | Partition: ${SLURM_JOB_PARTITION:-local}"
echo "Base dir: ${EFFECTIVE_BASE_DIR}"
echo "Model path: ${EFFECTIVE_MODEL_PATH}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
"${PYTHON_BIN}" -c "
import torch
assert torch.cuda.is_available(), 'CUDA is not available!'
name = torch.cuda.get_device_name(0)
vram = torch.cuda.get_device_properties(0).total_memory / 1e9
print(f'[PyTorch] {torch.__version__} | GPU={name} | VRAM={vram:.1f} GB | BF16={torch.cuda.is_bf16_supported()}')
"

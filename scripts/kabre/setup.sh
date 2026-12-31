#!/usr/bin/env bash
# One-time Kabre (CNCA) login-node environment setup for friday-loop-train.
# Keeps /home/$USER (10 GB quota) clean by storing venv & caches in /work and data/models in /data.
#
# Usage (on Kabre login node):
#   cd /work/$USER/friday-loop-train
#   bash scripts/kabre/setup.sh
set -euo pipefail

KABRE_USER="${KABRE_USER:-${USER}}"
WORK_BASE="${WORK_BASE:-/work/${KABRE_USER}}"
DATA_BASE="${DATA_BASE:-/data/${KABRE_USER}}"
PROJECT_DIR="${WORK_BASE}/friday-loop-train"
DATA_DIR="${DATA_BASE}/friday-loop-train"
VENV_DIR="${WORK_BASE}/envs/friday-loop"

echo "=== 1. Creating directory structure (/work & /data) ==="
mkdir -p \
  "${PROJECT_DIR}/logs" \
  "${PROJECT_DIR}/runs" \
  "${WORK_BASE}/envs" \
  "${WORK_BASE}/.cache/uv" \
  "${WORK_BASE}/.cache/pip" \
  "${WORK_BASE}/.cache/torch" \
  "${DATA_DIR}/data/processed_v1" \
  "${DATA_DIR}/models" \
  "${DATA_DIR}/.cache/huggingface"

export UV_CACHE_DIR="${WORK_BASE}/.cache/uv"
export PIP_CACHE_DIR="${WORK_BASE}/.cache/pip"
export HF_HOME="${DATA_DIR}/.cache/huggingface"
export TORCH_HOME="${WORK_BASE}/.cache/torch"

echo "=== 2. Loading Kabre Python 3.12 + uv modules ==="
if command -v module >/dev/null 2>&1; then
  module load uv/0.11.14
  module load mamba/python-3.12.11
else
  echo "[warn] 'module' command not found; assuming uv & python3.12 are already on PATH."
fi

echo "Using uv: $(command -v uv) ($(uv --version))"
echo "Using python: $(command -v python3) ($(python3 --version))"

echo "=== 3. Creating virtualenv at ${VENV_DIR} ==="
if [ ! -d "${VENV_DIR}" ]; then
  uv venv --python "$(command -v python3)" "${VENV_DIR}"
else
  echo "Virtualenv already exists at ${VENV_DIR}; reusing."
fi

echo "=== 4. Installing PyTorch (CUDA 12.4) + training dependencies ==="
# PyTorch cu124 wheels bundle their own CUDA 12.4 runtime & cuDNN, matching Kabre's L40S drivers.
uv pip install --python "${VENV_DIR}/bin/python" \
  --index-url https://download.pytorch.org/whl/cu124 \
  --extra-index-url https://pypi.org/simple \
  "torch>=2.5.0" \
  "torchvision"

uv pip install --python "${VENV_DIR}/bin/python" \
  "transformers>=5.19.0" \
  "safetensors>=0.4.5" \
  "pyarrow>=18.0.0" \
  "pyyaml>=6.0.2" \
  "Pillow>=10.0.0" \
  "soundfile>=0.12.0" \
  "accelerate>=1.0.0" \
  "huggingface_hub>=0.28.0" \
  "pytest>=8.0"

echo "=== 5. Verifying imports (login node has no GPU, CUDA check happens in Slurm) ==="
PYTHONPATH="${PROJECT_DIR}/src" "${VENV_DIR}/bin/python" -c "
import torch, torchvision, transformers, safetensors, pyarrow, yaml, PIL, soundfile, accelerate
print('torch:', torch.__version__, '| cuda build:', torch.version.cuda)
print('transformers:', transformers.__version__)
import lfm3_loop
print('lfm3_loop import OK!')
"

echo ""
echo "=== Setup complete! ==="
echo "Next steps:"
echo "  1. Ensure data & model are in ${DATA_DIR}/ (via scripts/kabre/sync.sh push-all from your laptop)."
echo "  2. Run a 50-step L40S smoke test:"
echo "       sbatch ${PROJECT_DIR}/scripts/kabre/slurm/smoke.slurm"
echo "  3. Launch a full training run on L40S (48h nukwa-long):"
echo "       sbatch --export=ALL,CONFIG=configs/phase1_loop_lora_gated.yaml ${PROJECT_DIR}/scripts/kabre/slurm/train.slurm"

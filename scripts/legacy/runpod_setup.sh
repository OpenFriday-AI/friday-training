#!/usr/bin/env bash
# RunPod Single-GPU Bootstrap Script for LFM3-Omni-2B Loop Adapter Training
# Recommended pod: 1x A100 80GB / H100 80GB / L40S 48GB (PyTorch 2.x CUDA template)
set -euo pipefail

echo "=== 1. Checking GPU & CUDA ==="
nvidia-smi

echo "=== 2. Installing Python dependencies ==="
pip install --upgrade pip
pip install --no-cache-dir \
  "torchvision" \
  "transformers>=5.19.0" \
  "safetensors>=0.4.5" \
  "pyarrow>=18.0.0" \
  "pyyaml>=6.0.2" \
  "Pillow>=10.0.0" \
  "accelerate>=1.0.0" \
  "pytest>=8.0"

echo "=== 3. Verifying CUDA + BF16 + lfm3_loop imports ==="
PYTHONPATH=src python3 -c "
import torch, transformers, safetensors, pyarrow
print('torch:', torch.__version__, '| cuda:', torch.cuda.is_available(), '| bf16:', torch.cuda.is_bf16_supported())
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0), f'({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)')
import lfm3_loop
print('lfm3_loop ready!')
"

echo ""
echo "=== Ready to Launch! ==="
echo "Run 1 (0-LoRA Gated + AdamW):"
echo "  PYTHONPATH=src python3 -m lfm3_loop.train --config configs/train_0lora_gated.yaml"
echo ""
echo "Resume after spot interruption:"
echo "  PYTHONPATH=src python3 -m lfm3_loop.train --config configs/train_0lora_gated.yaml --resume"

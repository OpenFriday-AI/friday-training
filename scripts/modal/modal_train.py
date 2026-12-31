"""Modal GPU Training App for Friday v1 (LFM3-Omni-2B Recurrent-Depth Loop Adapters).

Kabre (CNCA) is the primary compute cluster; Modal is retained as a backup GPU runner.
See `docs/running_on_modal.md` for full setup and cost notes.

One-time setup (from `friday-loop-train/`):
    1. `.venv/bin/modal setup`
    2. `.venv/bin/python scripts/data/pack_data_bundle.py`
    3. `.venv/bin/modal volume create friday-v1-data`
       `.venv/bin/modal volume create friday-v1-runs`
       `.venv/bin/modal volume put friday-v1-data data/processed_v1 /data/processed_v1`
       `.venv/bin/modal volume put friday-v1-data data/bundles/images.tar /images.tar`
    4. `.venv/bin/modal run scripts/modal/modal_train.py::prepare_volume`

Launch training (`--detach` so closing your laptop won't stop training):
    .venv/bin/modal run --detach scripts/modal/modal_train.py --config configs/phase1_loop_lora_gated.yaml --gpu l40s

Resume if interrupted:
    .venv/bin/modal run --detach scripts/modal/modal_train.py --config configs/phase1_loop_lora_gated.yaml --gpu l40s --resume

Download trained adapter + metrics:
    .venv/bin/modal volume get friday-v1-runs phase1_loop_lora_gated/best_adapter ./runs/phase1_loop_lora_gated/best_adapter
    .venv/bin/modal volume get friday-v1-runs phase1_loop_lora_gated/metrics.jsonl ./runs/phase1_loop_lora_gated/metrics.jsonl
"""

from __future__ import annotations

import os
import sys
import tarfile
from pathlib import Path

import modal

APP_NAME = "friday-v1-loop-train"
DATA_VOL_NAME = "friday-v1-data"
RUNS_VOL_NAME = "friday-v1-runs"

ROOT = Path(__file__).resolve().parents[2]

app = modal.App(APP_NAME)

data_vol = modal.Volume.from_name(DATA_VOL_NAME, create_if_missing=True)
runs_vol = modal.Volume.from_name(RUNS_VOL_NAME, create_if_missing=True)

train_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.5.0",
        "torchvision",
        "transformers>=5.19.0",
        "safetensors>=0.4.5",
        "pyarrow>=18.0.0",
        "pyyaml>=6.0.2",
        "Pillow>=10.0.0",
        "accelerate>=1.0.0",
        "huggingface_hub>=0.28.0",
        "soundfile>=0.12.0",
    )
    .add_local_dir(str(ROOT / "src"), remote_path="/app/src")
    .add_local_dir(str(ROOT / "configs"), remote_path="/app/configs")
)


@app.function(
    image=train_image,
    volumes={"/vol/data": data_vol},
    cpu=4.0,
    memory=8192,
    timeout=1800,
)
def prepare_volume(
    model_repo: str = "LiquidAI/LFM3-Omni-2B",
    unpack_images: bool = True,
) -> None:
    """CPU-only one-time setup: unpack `images.tar` and download `LFM3-Omni-2B` into the Volume."""
    from huggingface_hub import snapshot_download

    vol_root = Path("/vol/data")
    tar_path = vol_root / "images.tar"
    marker = vol_root / ".images_unpacked"

    if unpack_images and tar_path.is_file() and not marker.is_file():
        print(f"[Modal] Unpacking {tar_path} into {vol_root} ...", flush=True)
        with tarfile.open(tar_path, "r") as tf:
            tf.extractall(path=vol_root)
        marker.write_text("ok\n", encoding="utf-8")
        print("[Modal] Images unpacked!", flush=True)
    elif marker.is_file():
        print("[Modal] Images already unpacked, skipping.", flush=True)
    else:
        print(f"[Modal] Note: {tar_path} not found in volume (skipping image unpack).", flush=True)

    model_dir = vol_root / "models" / "LFM3-Omni-2B"
    if (model_dir / "model.safetensors").is_file() or any(model_dir.glob("*.safetensors")):
        print(f"[Modal] Model already present at {model_dir}, skipping download.", flush=True)
    else:
        print(f"[Modal] Downloading {model_repo} -> {model_dir} ...", flush=True)
        model_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=model_repo,
            local_dir=str(model_dir),
            token=os.environ.get("HF_TOKEN"),
        )
        print("[Modal] Model download complete!", flush=True)

    data_vol.commit()
    print("[Modal] Volume committed and ready for GPU training!", flush=True)


@app.function(
    image=train_image,
    gpu="A100-80GB",
    volumes={
        "/vol/data": data_vol,
        "/vol/runs": runs_vol,
    },
    timeout=6 * 3600,
)
def train_a100(config_rel: str, resume: bool = False, max_steps: int = 0) -> str:
    """Run Friday v1 training on 1x A100-80GB with automatic Volume persistence."""
    return _run_modal_train(config_rel=config_rel, resume=resume, max_steps=max_steps)


@app.function(
    image=train_image,
    gpu="L40S",
    volumes={
        "/vol/data": data_vol,
        "/vol/runs": runs_vol,
    },
    timeout=6 * 3600,
)
def train_l40s(config_rel: str, resume: bool = False, max_steps: int = 0) -> str:
    """Run Friday v1 training on 1x L40S-48GB (matches Kabre GPU) with automatic Volume persistence."""
    return _run_modal_train(config_rel=config_rel, resume=resume, max_steps=max_steps)


def _run_modal_train(config_rel: str, resume: bool = False, max_steps: int = 0) -> str:
    os.environ.setdefault("USE_HUB_KERNELS", "0")
    import torch
    import yaml

    sys.path.insert(0, "/app/src")
    from lfm3_loop.train import run_training

    print(
        f"[Modal GPU] {torch.cuda.get_device_name(0)} | "
        f"VRAM={torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB | "
        f"BF16={torch.cuda.is_bf16_supported()}",
        flush=True,
    )

    cfg_path = Path("/app") / config_rel
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    # Point base_dir + model_path to /vol/data and output_dir to /vol/runs/<run_name>
    cfg["base_dir"] = "/vol/data"
    cfg["model_path"] = "/vol/data/models/LFM3-Omni-2B"
    run_name = Path(cfg["output_dir"]).name
    cfg["output_dir"] = f"/vol/runs/{run_name}"

    if max_steps > 0:
        cfg["training"]["max_steps"] = int(max_steps)

    try:
        best_dir = run_training(cfg, resume=resume)
        return str(best_dir)
    finally:
        # Always persist checkpoints & metrics even on interruption/timeout
        runs_vol.commit()
        print(f"[Modal] Committed runs volume for {run_name}.", flush=True)


@app.local_entrypoint()
def main(
    config: str = "configs/phase1_loop_lora_gated.yaml",
    gpu: str = "l40s",
    resume: bool = False,
    max_steps: int = 0,
) -> None:
    """Launch training on Modal (`--gpu l40s` or `--gpu a100`, optional `--resume`, `--max-steps N`)."""
    gpu_low = gpu.strip().lower()
    if gpu_low == "a100":
        best = train_a100.remote(config_rel=config, resume=resume, max_steps=max_steps)
    elif gpu_low == "l40s":
        best = train_l40s.remote(config_rel=config, resume=resume, max_steps=max_steps)
    else:
        raise ValueError(f"Unsupported --gpu '{gpu}'. Choose 'l40s' or 'a100'.")
    print(f"Training finished! Best adapter saved in Modal Volume '{RUNS_VOL_NAME}' at: {best}")

# Running Training on Modal — **Backup GPU Runner**

> **Note:** Kabré (CNCA) is our **primary** compute cluster — see [running_on_kabre.md](running_on_kabre.md).  
> Modal (`scripts/modal/modal_train.py`) is kept as a clean, ready-to-use backup for urgent smoke tests or burst runs when Kabré queues are full.

## One-Time Setup (from `friday-loop-train/`)
```bash
# 1. Authenticate Modal CLI
.venv/bin/modal setup

# 2. Pack the exact images referenced by data/processed_v1/
.venv/bin/python scripts/data/pack_data_bundle.py

# 3. Create Volumes & upload the single canonical dataset + image tar
.venv/bin/modal volume create friday-v1-data
.venv/bin/modal volume create friday-v1-runs
.venv/bin/modal volume put friday-v1-data data/processed_v1 /data/processed_v1
.venv/bin/modal volume put friday-v1-data data/bundles/images.tar /images.tar

# 4. CPU-only volume prep: unpack images.tar & download LiquidAI/LFM3-Omni-2B
.venv/bin/modal run scripts/modal/modal_train.py::prepare_volume
```

## Launch Training
Always pass `--detach` so closing your laptop does not abort the job.

```bash
# Phase 1 on L40S (matches Kabré GPU hardware)
.venv/bin/modal run --detach scripts/modal/modal_train.py \
  --config configs/phase1_loop_lora_gated.yaml \
  --gpu l40s

# Quick smoke run (50 steps)
.venv/bin/modal run scripts/modal/modal_train.py \
  --config configs/phase1_0lora_gated.yaml \
  --gpu l40s \
  --max-steps 50

# Resume an interrupted run
.venv/bin/modal run --detach scripts/modal/modal_train.py \
  --config configs/phase1_loop_lora_gated.yaml \
  --gpu l40s \
  --resume
```

*(Pass `--gpu a100` for A100-80GB when memory headroom is needed.)*

## Download Results
```bash
.venv/bin/modal volume get friday-v1-runs phase1_loop_lora_gated/best_adapter ./runs/phase1_loop_lora_gated/best_adapter
.venv/bin/modal volume get friday-v1-runs phase1_loop_lora_gated/metrics.jsonl ./runs/phase1_loop_lora_gated/metrics.jsonl
```

## Notes
- `scripts/modal/modal_train.py` automatically maps `base_dir` and `model_path` to `/vol/data` and `output_dir` to `/vol/runs/<run_name>`.
- `runs_vol.commit()` executes in a `finally:` block so checkpoints and `metrics.jsonl` persist even on timeout or interruption.
- After syncing a new `data/processed_v1/` locally, re-upload with `modal volume put` and re-run `pack_data_bundle.py` if referenced images changed.

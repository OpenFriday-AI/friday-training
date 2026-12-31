# Running Training & Evals on Kabré (CNCA) — **Primary Compute**

> **Cluster:** Kabré (CeNAT, Costa Rica) — 7× L40S (`nukwa-04..10`, 48 GB VRAM, 20 cores, 256 GB RAM).  
> Always exclude V100 nodes (`nukwa-00..03`, 32 GB RAM).  
> **Backup Cloud Runner (Modal):** Use `.venv/bin/modal run --detach scripts/modal/modal_train.py --config <yaml> --gpu l40s` (first run `modal volume create friday-v1-data friday-v1-runs`, `modal volume put`, and `modal run scripts/modal/modal_train.py::prepare_volume`).

## Storage & Quotas
- `/home/$USER` — 10 GB quota (**keep clean**).
- `/work/$USER/friday-loop-train` — 100 GB (code, venv, logs, `runs/`, `eval_runs/`).
- `/data/$USER/friday-loop-train` — 100 GB (`models/`, `data/processed_v1/`, `images.tar`, `data/benchmarks/`).
- Configure `KABRE_USER` and `KABRE_HOST` in `.env` (copy from `.env.example`) before running `sync.sh`.

## Partitions
| Partition | Wall Time | Use Case |
|---|---|---|
| `nukwa-l40s` | 4h | Smoke tests, fast Tier-1 eval gates |
| `nukwa` | 24h | Single medium jobs |
| `nukwa-long` | 48h | Phase 1 array, full runs, 15-benchmark audits |

## One-Time Setup
```bash
# Local (from friday-loop-train/):
.venv/bin/python scripts/data/pack_data_bundle.py   # builds data/bundles/images.tar
bash scripts/kabre/sync.sh push-all                 # pushes code, processed_v1, images.tar, benchmarks, model

# Kabré login node:
cd /work/$USER/friday-loop-train && bash scripts/kabre/setup.sh
```

## Quick Launch Sequence (`Friday v1` Critical Path: `T=1` SFT First)
If you already synced earlier (before the `2026-12-31` cleanup), run `bash scripts/kabre/setup.sh` once on the Kabré login node so `soundfile>=0.12.0` is installed (fixes `librispeech_clean` without `ffmpeg`).

```bash
# 1. Local (from friday-loop-train/): push updated code/configs/scripts + canonical data/processed_v1/
bash scripts/kabre/sync.sh push-code
bash scripts/kabre/sync.sh push-data

# 2. (Once on Kabré login node) Ensure dependencies and verify.py + dataset-audit pass:
cd /work/$USER/friday-loop-train && bash scripts/kabre/setup.sh && .venv/bin/python scripts/verify.py all
.venv/bin/python scripts/verify.py dataset-audit --dataset-dir data/processed_v1

# 3. Smoke test (50 steps on nukwa-l40s, fast check before committing 48h nodes)
sbatch scripts/kabre/slurm/smoke.slurm
```

> **Primary execution order (`Friday v1`):** Full-LM `T=1` SFT ("Spectrum", `configs/stage2_full_sft_v5.yaml`) → MGPO ("Signal", `configs/stage3_rlvr_skydive.yaml`, trainer pending) → offline self-distillation → `Q4_K_M` eval gate (`evals/check_skydive_gate.py`).

## Optional Post-`v1` R&D — Looped Depth (`T=2`, `[8, 16)`) — Parked
Legacy pre-Skydive baseline shards are archived at `data/archive_pre_v1/`. Only run the commands below **after** `Friday v1` clears grounding gates (`screenspot_pro >= 0.45`, `osworld_g >= 0.60`) and hits a genuine reasoning ceiling:
```bash
sbatch --array=0,3 scripts/kabre/slurm/phase1_array.slurm
sbatch --array=1,2,4 scripts/kabre/slurm/phase1_array.slurm
```

## Phase 1 Training (`data/processed_v1/`) — Individual Commands
```bash
# Single run (or resume)
sbatch --export=ALL,CONFIG=configs/phase1_loop_lora_gated.yaml scripts/kabre/slurm/train.slurm
sbatch --export=ALL,CONFIG=configs/phase1_loop_lora_gated.yaml,RESUME=1 scripts/kabre/slurm/train.slurm
```

## Fast Eval Gate & Full 15-Benchmark Audit
> Pass env vars **before** `sbatch` (not inside `--export=...`), because Slurm splits `--export=` values on commas (which breaks `LOOP_STEPS_LIST="1,2,3"` and `ONLY=...`).

```bash
# Fast 6-benchmark Tier-1 gate + automated diagnostic report (~25-45 min on nukwa-l40s)
ADAPTER=runs/phase1_loop_lora_gated/best_adapter \
RUN_NAME=phase1_loop_lora_gated \
LOOP_STEPS_LIST="1,2,3" \
  sbatch scripts/kabre/slurm/phase1_eval_gate.slurm

# Control gate (T=1 only)
ADAPTER=runs/phase1_control_t1_lora_r32/best_adapter \
RUN_NAME=phase1_control_t1_lora_r32 \
LOOP_STEPS_LIST="1" \
  sbatch scripts/kabre/slurm/phase1_eval_gate.slurm

# Full 15-benchmark same-weights audit (T=1,2,3 sequentially on 1 L40S)
ADAPTER=runs/phase1_loop_lora_gated/best_adapter \
LOOP_STEPS_LIST="1,2,3" \
RUN_NAME=phase1_loop_lora_gated_full \
  sbatch scripts/kabre/slurm/eval.slurm

# Parallel 3-depth array (capped at 2 concurrent L40S nodes)
ADAPTER=runs/phase1_loop_lora_gated/best_adapter \
TAG=phase1_loop_lora_gated \
  sbatch scripts/kabre/slurm/eval_depths_array.slurm
```

## Monitor & Pull Results
```bash
squeue -u "$USER"
tail -f /work/$USER/friday-loop-train/logs/*.out
bash scripts/kabre/sync.sh pull-runs      # adapters + metrics (add --full for latest_ckpt/)
bash scripts/kabre/sync.sh pull-evals     # benchmark scoreboards
```

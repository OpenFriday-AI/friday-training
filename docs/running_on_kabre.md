# Running Training & Evals on Kabré (CNCA) — **Primary Compute**

> **Cluster:** Kabré (CeNAT, Costa Rica) — 7× L40S (`nukwa-04..10`, 48 GB VRAM, 20 cores, 256 GB RAM).  
> Always exclude V100 nodes (`nukwa-00..03`, 32 GB RAM).  
> For the backup cloud runner, see [running_on_modal.md](running_on_modal.md).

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

## Quick Launch Sequence (From Clean State)
If you already synced earlier (before the `2026-12-31` cleanup), run `bash scripts/kabre/setup.sh` once on the Kabré login node so `soundfile>=0.12.0` is installed (fixes `librispeech_clean` without `ffmpeg`).

```bash
# 1. Local (from friday-loop-train/): push updated code/configs/scripts + clean processed_v1 & images.tar
bash scripts/kabre/sync.sh push-code
bash scripts/kabre/sync.sh push-data

# 2. (Optional, once on Kabré login node) Remove old remote data/processed_v2 / data/processed_friday_v3 if present
#    and make sure soundfile>=0.12.0 is installed:
cd /work/$USER/friday-loop-train && bash scripts/kabre/setup.sh

# 3. Smoke test (50 steps on nukwa-l40s, fast check before committing 48h nodes)
sbatch scripts/kabre/slurm/smoke.slurm

# 4. Recommended first Phase 1 pair: T=1 LoRA control (0) + Per-Loop LoRA main (3)
sbatch --array=0,3 scripts/kabre/slurm/phase1_array.slurm

# 5. Remaining Phase 1 ablations: 0-LoRA gated (1), 0-LoRA LoopRes (2), Shared-Loop LoRA (4)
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

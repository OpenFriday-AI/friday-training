# Kabré (CNCA) L40S Quick Reference

## Hardware & Quotas
- **Target:** 7× L40S (`nukwa-04..10`: 48 GB VRAM, 20 cores, 256 GB RAM). Exclude V100s (`nukwa-00..03`, 32 GB RAM).
- **Storage:** `/home/$USER` (10 GB — keep empty) · `/work/$USER` (100 GB — code, venv, logs, `runs/`, `eval_runs/`) · `/data/$USER` (100 GB — `models/`, `data/`, `benchmarks/`).
- **Configuration:** Copy `.env.example` to `.env` and set `KABRE_USER` / `KABRE_HOST` before running `scripts/kabre/sync.sh`.
- **Partitions:** `nukwa-l40s` (4h: smoke & Tier-1) · `nukwa` (24h) · `nukwa-long` (48h: full train, arrays, 15-benchmark evals).

## One-Time Setup
```bash
# Local (friday-loop-train/):
bash scripts/kabre/sync.sh push-all

# Kabré login node:
cd /work/$USER/friday-loop-train && bash scripts/kabre/setup.sh
```

## Training Commands
```bash
# Sync code after local edits
bash scripts/kabre/sync.sh push-code

# 50-step smoke test (nukwa-l40s)
sbatch scripts/kabre/slurm/smoke.slurm

# Single full run (48h nukwa-long, L40S only; add RESUME=1 to resume)
sbatch --export=ALL,CONFIG=configs/train_0lora_loopres.yaml scripts/kabre/slurm/train.slurm

# 6-config ablation sweep (max 2 L40S nodes at once)
sbatch --array=0-5%2 scripts/kabre/slurm/ablation_array.slurm
```

## Benchmark Commands (15 Tier 1 + Tier 2 Benchmarks — Direct Batched)
> Pass env vars **before** `sbatch` (not inside `--export=...`), because Slurm splits `--export=` values on commas (which breaks `LOOP_STEPS_LIST="1,2,3"` and `ONLY=...`).

```bash
# Single-node full Same-Weights Depth Audit (loads model once, sweeps T=1, 2, 3 sequentially on 1 L40S!)
ADAPTER=runs/train_0lora_glm_damp_adamw/best_adapter \
LOOP_STEPS_LIST="1,2,3" \
RUN_NAME=0lora_glm_damp \
  sbatch scripts/kabre/slurm/eval.slurm

# 20-sample smoke eval across T=1, 2, 3 on nukwa-l40s (~10 min)
ADAPTER=runs/train_0lora_glm_damp_adamw/best_adapter \
LOOP_STEPS_LIST="1,2,3" \
RUN_NAME=smoke_eval \
LIMIT=20 \
  sbatch -p nukwa-l40s --time=00:30:00 scripts/kabre/slurm/eval.slurm

# Depth-array audit (T=1, 2, 3, capped at 2 concurrent L40S nodes)
ADAPTER=runs/train_0lora_glm_damp_adamw/best_adapter \
TAG=0lora_glm_damp \
  sbatch scripts/kabre/slurm/eval_depths_array.slurm

# Tier-1 only (7 benchmarks) on 1 L40S node (nukwa-l40s, 4h) across T=1, 2, 3
ADAPTER=runs/train_0lora_glm_damp_adamw/best_adapter \
LOOP_STEPS_LIST="1,2,3" \
RUN_NAME=0lora_glm_damp_t1 \
ONLY=gsm8k,humaneval_plus,ifeval,ocrbench,screenspot_v2,screenspot_pro,bfcl_v3 \
  sbatch -p nukwa-l40s --time=04:00:00 scripts/kabre/slurm/eval.slurm
```

## Monitor & Pull
```bash
squeue -u "$USER"                                     # Kabré queue
tail -f /work/$USER/friday-loop-train/logs/*.out      # Live logs
bash scripts/kabre/sync.sh pull-runs                  # Local: pull adapters + metrics
bash scripts/kabre/sync.sh pull-evals                 # Local: pull benchmark scoreboards
```

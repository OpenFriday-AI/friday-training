# AGENTS.md — LFM3 Recurrent-Depth & Kabré HPC Guidelines

## Mission
Retrofit `LFM3-Omni-2B` with recurrent-depth loop adapters (`T=1 → 2 → 3`) that trade modest test-time compute for deeper reasoning and 4-bit quantization resilience—with **zero `T=1` forgetting** and **zero base RAM/VRAM growth**—targeting `lfm3-rs` deployment and Milestone 6 paper ablations.

## Repo Layout
- `src/lfm3_loop/` — Loop wrapper, bridges, per-pass LoRA, optimizers, `train.py`
- `configs/` — Locked data/benchmark manifests & `train_*.yaml` experiment configs
- `evals/` — `run_benchmarks.py` & `serve_lfm3_loop.py` (`evals/legacy/` archived)
- `scripts/kabre/` — Primary HPC: `setup.sh`, `sync.sh`, `slurm/*.slurm`
- `scripts/data/` — Dataset/benchmark prep, bundling & distillation (`scripts/legacy/` archived)
- `rust_dataprep/` & `tests/` — Rust dedup/decontam crate & unit tests
- Gitignored: `models/`, `data/`, `runs/` (training), `eval_runs/` (benchmarks), `logs/`

## Kabré (CNCA) HPC Rules (`docs/kabre_workflow.md`)
- **Quotas:** `/home/$USER` is **10 GB** (keep empty). Put code, `uv` venv (`/work/$USER/envs/friday-loop`), `logs/`, `runs/`, `eval_runs/`, and `uv/pip/torch` caches in `/work/$USER` (**100 GB**); put `models/`, `data/`, `benchmarks/`, and `HF_HOME` in `/data/$USER` (**100 GB**).
- **L40S Only:** Exclude V100s (`nukwa-00..03`, 32 GB RAM). Use `nukwa-l40s` (4h) for smoke/Tier-1, or `nukwa` (24h) / `nukwa-long` (48h) with `--exclude=nukwa-00.cnca,nukwa-01.cnca,nukwa-02.cnca,nukwa-03.cnca` + `--mem=64G`.
- **Offline Compute:** Install/download on login node only. Jobs must export `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `USE_HUB_KERNELS=0`.
- **RAM-Disk Staging:** Stage data/model into `/dev/shm/friday_${USER}_${JOB_TAG}` via `_common.sh` (with `trap` cleanup); write all outputs directly to `/work`.
- **Smoke-First & Concurrency:** Pass `smoke.slurm` (50 steps) or `eval.slurm` (`LIMIT=10`) on `nukwa-l40s` before 48h runs. Cap arrays at 2 concurrent nodes (`--array=0-5%2`, `--array=0-2%2`).
- **Lifecycle:** `pytest` → `sync.sh push-code` → `smoke.slurm` → `train.slurm` → `eval_depths_array.slurm` → `sync.sh pull-runs/pull-evals`.

## Modeling & Research Roadmap Discipline
- **Staged Progression:**
  1. **`0-LoRA Loop`** (all 24 base + vision/audio layers frozen) — validate pure recurrence and bit-for-bit `T=1` parity.
  2. **`Full SFT + Loop`** (unfrozen 24L text backbone, frozen vision/audio + multimodal replay) — run post-SFT audio alignment gate (`librispeech_clean`) before Step 3.
  3. **`Frozen SFT+Loop + Per-Pass LoRA`** — compare `loop_step ≥ 1` (preserves `T=1`) vs. `loop_step = 0..T-1` for depth-specific and Stage 3 Dual-Mode specialization (`scripts/data/v3_harness_contract.py`), plus Shared-Loop and param-matched `T=1` LoRA controls.
- **Dual-Mode Skydive Contract Parity (`v3_harness_contract.py`):** Train two strictly disjoint 2B contracts matching `OpenFriday`:
  - **Docked Mode (`docked`):** `DOCKED_MODE_SYSTEM_PROMPT` + Core-24 + Knowledge-4 + MCP (`mcp__*`) with `<think>` enabled.
  - **Friday Mode (`friday_mode`):** `FRIDAY_MODE_SYSTEM_PROMPT` + 7 pure desktop tools (`click`, `drag`, `scroll`, `type_text`, `press_key`, `highlight`, `wait`), **zero `<think>`**, and mutually-exclusive `root ::= (tool-call | plain-text)` output (so non-tool replies natively pair with 24 kHz `LiquidCodec` audio or OLED text bubbles without external TTS or `output_mode` prompt hints).
- **Bridge & Optimizer Ablations:** Sweep `glm_damp`, `gated`, `loopres` (windowed block attention residuals + loop-aware keys), and `open`; compare **AdamW**, **Grokfast**, and **Muon** on identical seeds, data slices, and token budgets.
- **Cache, Symmetry & Inference Targets:** Isolate GQA KV + width-7 `Lfm3ShortConv` states by `(layer_idx, loop_step)` for generic `T ≥ 1`; loop symmetric tri-hybrid cycles (`L7–L14` / `L8–L15`) with `use_sandwich_norm = true`. Support Hybrid Multi-Pass KV (256-tok sliding window on `t ≥ 2`), training-free **LoopCD** (`LoopCD-Hidden` / `LoopCD-Logits`), and future post-hoc 1-layer EAGLE/MTP draft head + 64k–128k context extension on the 6 `full_attention` layers.
- **Per-Pass Collapse Audit:** Always report `pass1` vs. `pass2` `gate_mean`, `gate_open_frac`, `depth_attn_entropy`, and `rel_delta` alongside `val/nll_t{1,2,3}` (Modal Run 1 `glm_damp` gained `-0.211` NLL at `T=2` but collapsed on Pass 2: `pass2_gate_mean=0.005`, `T=3 ≈ T=2`). Require `val/nll_t3 < val/nll_t2` and `pass2_rel_delta > 0.02` to claim `T=3` scaling.

## Data, Eval & Safety
- **Data Hygiene:** Deterministic `rust_dataprep` SHA-256 + MinHash dedup, 12-gram contamination filtering against all Tier 1/2 + Jarvis benchmarks, strict LFM3 schema validation, and balanced multimodal replay.
- **Eval Rigor:** Track all hyperparameters in `configs/train_*.yaml` (CLI flags in `train.py` are for HPC paths/workers only). Select by `val/select_nll`; run same-weights `T=1/2/3` audits (`eval_depths_array.slurm`) with generous token caps, stop-only grading, truncation rate, and median tokens-to-solution across `BF16` (Milestone 3) and `BF16` vs. `Q4_K_M` ± `LoopCD` (Milestones 4/6).
- **Safe Dev:** Never commit heavy artifacts (`models/`, `data/`, `runs/`, `eval_runs/`, `*.safetensors`, `*.gguf`, `*.parquet`, `*.jsonl`) or run destructive git/fs commands; archive old scripts under `legacy/`. Verify with `pytest` (+ `cargo test` if touching Rust) and `bash -n` before pushing.

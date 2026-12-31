# AGENTS.md — Friday v1 (`LFM3-Omni-2B`) Recurrent-Depth & Compute Guidelines

## Mission
Train **Friday v1** on `LiquidAI/LFM3-Omni-2B` using the **single canonical dataset (`data/processed_v1/`)** and recurrent-depth loop adapters (`T=1 → 2 → 3`) that trade modest test-time compute for deeper reasoning and 4-bit quantization resilience — with **zero `T=1` forgetting** and **zero base RAM/VRAM growth**.

> **Versioning note:** Dataset version (`processed_v1` → **Friday v1**, next release `v1.5`) is distinct from the **OpenFriday harness contract version** (`v4.0.0` in `scripts/data/v4_friday_mode_contract.py`).

## Repo Layout
- `src/lfm3_loop/` — Loop wrapper, bridges, `per_pass`/`shared_loop`/`all_passes` LoRA, optimizers, `train.py`
- `configs/` — `dataset_manifest.yaml`, `benchmark_manifest.yaml`, `phase1_*.yaml` (recurrent-depth ablations), `phase2_*.yaml` (knowledge-delegation SFT track weights)
- `scripts/data/` — `build_processed_v1.py`, `prepare_dataset.py`, `generate_v4_procedural.py`, `pack_data_bundle.py`, `download_benchmarks.py`, `audit_friday_tokens.py`, `quarantine_loop_data.py`, contracts (`v4_friday_mode_contract.py`, legacy `v3_harness_contract.py`)
- `scripts/kabre/` — **Primary HPC:** `setup.sh`, `sync.sh`, `slurm/{phase1_array,phase1_eval_gate,train,smoke,eval,eval_depths_array}.slurm`
- `scripts/modal/` — **Backup cloud runner:** `modal_train.py`
- `scripts/teacher/` — Inactive teacher/distillation template (excluded from `processed_v1`)
- `evals/` — `run_benchmarks.py`, `serve_lfm3_loop.py`, `check_eval_gate.py`, `compare_quant_gap.py`, `knowledge_delegation_eval.py`, `desktop_generalization_eval.py`, `summarize_metrics.py`
- `rust_dataprep/` & `tests/` — Rust dedup/decontam crate & unit tests
- Gitignored: `models/`, `data/` (`processed_v1/`, `bundles/images.tar`, `raw/`, `benchmarks/{tier1,tier2,openfriday,sealed}`), `runs/`, `eval_runs/`, `logs/`

## Kabré (CNCA) HPC Rules — Primary (`docs/running_on_kabre.md`)
- **Quotas:** `/home/$USER` is **10 GB** (keep empty). Put code, `uv` venv (`/work/$USER/envs/friday-loop`), `logs/`, `runs/`, `eval_runs/`, and caches in `/work/$USER` (**100 GB**); put `models/`, `data/processed_v1/`, `images.tar`, `data/benchmarks/`, and `HF_HOME` in `/data/$USER` (**100 GB**).
- **L40S Only:** Exclude V100s (`nukwa-00..03`, 32 GB RAM). Use `nukwa-l40s` (4h) for smoke/eval gates, or `nukwa` (24h) / `nukwa-long` (48h) with `--exclude=nukwa-00.cnca,nukwa-01.cnca,nukwa-02.cnca,nukwa-03.cnca` + `--mem=64G`.
- **Offline Compute:** Install/download on login node only. Jobs must export `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `USE_HUB_KERNELS=0`.
- **RAM-Disk Staging:** `_common.sh` stages `data/processed_v1/`, `images.tar`, and `models/LFM3-Omni-2B` into `/dev/shm/friday_${USER}_${JOB_TAG}` with `trap` cleanup.
- **Smoke-First & Concurrency:** Pass `smoke.slurm` (50 steps) or `eval.slurm` (`LIMIT=20`) before 48h runs. Cap arrays at 2 concurrent nodes (`--array=0-4%2`, `--array=0-2%2`).
- **Lifecycle:** `pytest` → `pack_data_bundle.py` → `sync.sh push-code` / `push-data` → `phase1_array.slurm` → `phase1_eval_gate.slurm` → `sync.sh pull-runs`/`pull-evals`.
- **Modal Backup:** See `docs/running_on_modal.md` (`scripts/modal/modal_train.py`).

## Modeling & Research Discipline
- **Phased Progression:**
  1. **Phase 1 (Recurrent-Depth Architecture):** Compare `phase1_control_t1_lora_r32.yaml` (non-recurrent control), `phase1_0lora_gated.yaml`, `phase1_0lora_loopres.yaml`, `phase1_loop_lora_gated.yaml`, and `phase1_shared_loop_lora_gated.yaml` on `data/processed_v1/`.
  2. **Phase 2 (Knowledge Delegation & Full SFT):** Compare `phase2_knowledge_heavy.yaml` vs. `phase2_delegation_first.yaml` via `track_weights` on `data/processed_v1/` (with frozen vision/audio towers + SHA-256 verification + `librispeech_clean >= 0.955` parity gate).
  3. **Phase 3 (OpenFriday Specialization & Quant Rescue):** Evaluate `Core 24 + MCP` vs. legacy wrappers and direct `BF16` vs. `Q4_K_M` (`docs/phase3_quant_and_openfriday_audit.md`).
- **Dual-Mode Contract Parity (`v4_friday_mode_contract.py`):**
  - **Docked Mode (`docked`):** `DOCKED_MODE_SYSTEM_PROMPT` + Core-24 + Knowledge-4 + MCP (`mcp__*`) with `<think>` enabled.
  - **Friday Mode (`friday_mode`):** `FRIDAY_MODE_SYSTEM_PROMPT` + 7 pure desktop tools (`click`, `drag`, `scroll`, `type_text`, `press_key`, `highlight`, `wait`), **zero `<think>`**, mutually exclusive `root ::= (tool-call | plain-text)` output.
- **Per-Pass Collapse & Eval Gate:** Always report `pass1` vs. `pass2` `gate_mean`, `gate_open_frac`, `depth_attn_entropy`, and `rel_delta` alongside `val/nll_t{1,2,3}`. Never gate on `val/nll` alone — run `phase1_eval_gate.slurm` (`evals/check_eval_gate.py`) to verify zero errors, zero fake ```` ```output ```` hallucinations, zero `</think>` leaks, and real downstream accuracy vs. `T=1`.

## Data Hygiene & Safety
- All datasets feed one canonical `data/processed_v1/` built via `scripts/data/build_processed_v1.py` (TIR quarantine, zero `tinsel_alpha`, zero retired tools, `thinking`+`content` decontamination, Union-Find grouped split by `group_id` + `images_json` + procedural prompt).
- Never commit heavy artifacts (`models/`, `data/`, `runs/`, `eval_runs/`, `*.safetensors`, `*.gguf`, `*.parquet`, `*.jsonl`) or run destructive git/fs commands. Verify with `pytest` (+ `cargo test` if touching Rust) and `bash -n` before pushing.

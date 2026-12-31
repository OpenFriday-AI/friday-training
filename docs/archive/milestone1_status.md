> [!NOTE]
> **Historical snapshot — superseded by** [`../audit_processed_v1_2026_12_31.md`](../audit_processed_v1_2026_12_31.md) and [`../../README.md`](../../README.md). Retained for audit trail only.

# Milestone 1 Status & Architecture Decisions

**Target Backbone:** `LiquidAI/LFM3-Omni-2B` (local copy in `models/LFM3-Omni-2B/`)  
**Strategy:** Two-stage SFT — prove recurrent-depth looping (`L8–L15 × T`) on **Stage 1 General Multimodal + Agentic SFT** first, then specialize via **Stage 2 Friday Harness Distillation**.

---

## Completed

1. **Canonical LFM3-Omni-2B Schema Locked & Verified**
   - Documented in `docs/lfm3_schema.md` directly from `chat_template.jinja`, `tokenizer_config.json`, `processor_config.json`, and `config.json`.
   - Verified end-to-end against the local tokenizer via `scripts/verify_schema.py` (`<tools>`, `<|vision_start|><|image|><|vision_end|>`, `<think>...</think>`, XML `<tool_call><function=...><parameter=...>`, `<tool_response>`).
2. **Rust Data Engine (`rust_dataprep/`) Built & Tested**
   - PyO3 (`0.30`) + Maturin + Rayon crate installed in `.venv`.
   - Implements deterministic SHA-256 exact dedup, multithreaded 5-gram MinHash LSH near-dedup (`seed=42`, threshold `0.85`), 10-gram contamination detection, strict LFM3 JSON schema validation, and length-bucket assignment.
   - Verified with `cargo test` (5/5 passing) and `pytest tests/test_dataprep.py` (5/5 passing).
3. **Unified Multimodal + Agentic + Friday Distillation Dataset Built (`data/processed/`)**
   - Manifest & builders: `configs/dataset_manifest.yaml`, `scripts/download_datasets.py`, `scripts/build_option_b_aug.py`, `scripts/build_friday_distill_tasks.py`, `scripts/run_friday_distill.py` (containerized via `docker/Dockerfile.distill`).
   - Pipeline: `scripts/prepare_dataset.py` → `data/processed/dataset_report.json`:
     - `43,602` normalized → `43,550` schema-valid → **`8` contaminated dropped** across all 17 benchmarks (`9,458` eval prompts: Tier 1 + Tier 2 + `daily_tasks_20.json` + `daily_tasks_generalization.json`) → `43,316` after SHA-256 exact dedup → `39,110` after MinHash LSH (`0.85`) → **`38,887` final clean samples** (`37,721` train / `1,166` stratified val).
     - **Categories:** `tool_calling` 14,834 (38.1%) · `assistant_replay` 11,572 (29.8%) · `computer_use_gui` 8,908 (22.9%) · `terminal_coding` 3,573 (9.2%).
     - **Modality:** `text` 29,996 (77.1%) · `image_text` 8,891 (22.9%).
     - **Option A + B Additions Kept Post-Dedup:** `option_b/nemotron_science_think` (2,500), `option_b/desktop_gui#os_atlas_linux_extra` (1,337), `option_b/tool_abstention#tulu3_sft` (1,129), `friday_harness/tinsel_alpha` (104 verified trajectories across 21 domains; teacher eval ceiling on `daily_tasks_20.json` recorded at 17/20 = 85.0% first-try in `runs/tinsel_alpha_daily20/report.json`).
     - **Length-bucketed Parquet shards (exact text + LFM3 32×32 vision tokens):**
       - `train/bucket_le_1k.parquet`: 15,176 rows (avg 604.1 tok)
       - `train/bucket_1k_2k.parquet`: 11,280 rows (avg 1,388.6 tok)
       - `train/bucket_2k_4k.parquet`: 6,751 rows (avg 2,550.4 tok)
       - `train/bucket_4k_8k.parquet`: 4,514 rows (avg 6,598.6 tok)
       - `val/val.parquet`: 1,166 rows (stratified 3%)

4. **BF16 Benchmark Suite Downloaded, Audited & Baseline Recorded (`data/benchmarks/`, `runs/baseline_bf16/`)**
   - Plan & manifest: `docs/benchmark_plan.md`, `configs/benchmark_manifest.yaml`, `scripts/download_benchmarks.py`.
   - **15 / 15 public benchmarks + both Jarvis benchmarks** (`daily_tasks_20.json`, `daily_tasks_generalization.json`) prepped locally (Tier 1: `bfcl_v3`, `screenspot_v2`, `screenspot_pro`, `gsm8k`, `humaneval_plus`, `ifeval`, `ocrbench`; Tier 2: `osworld_g`, `math500`, `mbpp_plus`, `bbh`, `mmlu_pro`, `mmstar`, `docvqa`, `librispeech_clean`).
   - Rust 12-gram contamination audit across all 7,350 benchmark prompts vs. 32,809 train rows found only 7 hits (ready to purge cleanly before Milestone 3).
   - **Full 100% BF16 Baseline Completed (`13,258` samples):** Audited and recorded in `docs/baseline_bf16_results.md` and `runs/baseline_bf16/summary.json` (highlights: `librispeech_clean` 96.5%, `docvqa` 83.0%, `ifeval` 81.9%, `gsm8k` 78.8%, `ocrbench` 77.9%, `screenspot_v2` 71.4%, `bfcl_v3` 67.7% / 86.2% live, `mbpp_plus` 65.1%, `humaneval_plus` 56.1%, `math500` 52.4%, `mmstar` 51.3%, `bbh` 47.2%, `osworld_g` 31.6%, `mmlu_pro` 31.4%, `screenspot_pro` 8.1%).

---

## Pending (Milestone 1 Remaining)

1. **Stage 2 Friday Harness Distillation Dataset**
   - Execute diverse desktop, multi-domain, and error-recovery tasks inside `Jarvis/friday_harness` using SOTA teacher models (and optionally `LFM3-1.7B`, which received `Agentic RL`).
   - Filter strictly to `auditor.py`-verified passing `RunLedger` trajectories (capturing `Orchestrator` JSON plans, `SubAgentRunner` tool calls over Friday's 89 tools, and `GuiAgent` screenshots/actions).
   - Run through `rust_dataprep` (dedup + contamination check against `daily_tasks_20.json` / `daily_tasks_generalization.json`) and mix with Stage 1 replay for Stage 2 specialization.

---

## Key Architectural & Training Decisions Recorded

- **Why General SFT First (Stage 1) Before Friday Specialization (Stage 2):** Keeps the loop adapter from overfitting to a single prompt template while proving `T=1 → T=2 → T=3` depth scaling on diverse tool schemas, CLI traces, and GUI grounding. All sources are already normalized to LFM3's native `<tools>` / `<tool_call>` syntax used by `friday_harness`.
- **High Leverage on `LFM3-Omni-2B` Agentic SFT & Staged Order:** Per LiquidAI's training tree, `LFM3-Omni-2B` received `Mid-train (Omni) → SFT → (Text RL + Vision RL + Audio RL)` without `Agentic RL` or `MOPD` (unlike `LFM3-1.7B`). Follow the staged order: **(1) `0-LoRA Loop`** (frozen-base pure-recurrence baseline) → **(2) `Full SFT + Loop`** (unfrozen 24L text backbone with `vision_tower`, `audio_encoder`, and `depth_config` frozen + multimodal replay to build a strong agentic looped base) → **(2b) Audio Alignment Gate** (check `librispeech_clean` vs. `96.5%` baseline and voice-output quality after Step 2; only add a ~2k–3k audio replay alignment pass if audio drifts) → **(3) Freeze Step 2 + Per-Pass LoRA** (`t ≥ 2` vs. `t = 1..T`) for depth-specific and Stage 2 Friday specialization.
- **Length-Bucketed Batching (No Cross-Sample Packing in Milestone 1):** Bucketing (`≤1k`, `1k–2k`, `2k–4k`, `4k–8k`) avoids `ShortConv` (`conv_L_cache = 7`) cross-sample state bleed, cuts padding waste, and stabilizes loop-bridge gradients. Long multi-turn trajectories are prefix-trimmed cleanly via binary search to end on an `assistant` turn (never sliced mid-dialogue).
- **Context Length Extension (Future Stage 3 Stretch — 32k → 64k/128k):** `LFM3-Omni-2B`'s `config.json` already specifies `max_position_embeddings = 128000`, `rope_theta = 1,000,000`, and `partial_rotary_factor = 0.5` on its 6 `full_attention` layers (the other 18 layers are `ShortConv` and 256-window `sliding_attention`, which are $O(1)$ and length-invariant). Extending to 64k–128k is feasible as a post-Milestone-3 stage using LoRA on the 6 `full_attention` layers + 32k–64k long-context SFT on an 80 GB GPU.

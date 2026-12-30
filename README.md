# lfm3-loop-train — Recurrent-Depth Loop Adapter & Fine-Tuning Pipeline for LFM3

[![Python: >=3.10](https://img.shields.io/badge/Python-%3E%3D%203.10-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Rust: PyO3](https://img.shields.io/badge/Data%20Pipeline-Rust%20%2B%20PyO3-orange.svg?logo=rust)](https://pyo3.rs/)
[![Model: LFM3-1.7B / Omni-2B](https://img.shields.io/badge/Backbone-LiquidAI%20LFM3%20(24L%20Tri--Hybrid)-blueviolet.svg)](https://huggingface.co/LiquidAI)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

For Stage 3 planner data, follow the [Docked planner v1 collection and audit guide](docs/docked_plan_v1.md). The locked JSONL category is `docked_plan_v1`.

> **lfm3-loop-train** is the data curation, distillation, and recurrent-depth training repository for the **OpenFriday** ecosystem.  
> It retrofits a lightweight (~5–15 MB) **recurrent-depth loop adapter** (testing **0-LoRA pure recurrence** alongside optional per-pass LoRA) onto LiquidAI's 24-layer tri-hybrid **LFM3** backbone—trading modest test-time compute for deeper reasoning and 4-bit quantization resilience while keeping RAM/VRAM footprint constant for local laptops.

---

## Ecosystem Architecture

This project is **Repo 2 of 4** in the [OpenFriday-AI](https://github.com/OpenFriday-AI) local AI assistant stack:

1. **[`OpenFriday`](https://github.com/OpenFriday-AI/OpenFriday)** — Offline-first multimodal desktop assistant harness (UI, live voice mode, specialist subagents, and real-world desktop evaluation suite).
2. **`friday-loop-train` (this repo)** — High-speed Rust (`pyo3`) data curation/deduplication pipeline, SOTA teacher distillation, recurrent-depth loop adapter training, optimizer & gating ablations, and multi-depth (`T=1 / 2 / 3`, with/without LoopCD) evaluation.
3. **[`friday-inference`](https://github.com/OpenFriday-AI/friday-inference)** (`lfm3-rs`) — High-throughput async Rust (`tokio` + `axum` + `candle`/GGUF) inference server executing dynamic `T=1 / 2 / 3` looped LFM3 weights with per-loop virtual `ShortConv` + KV state caches and optional LoopCD decoding.
4. **[`friday-metrics-server`](https://github.com/OpenFriday-AI/friday-metrics-server)** — Lightweight opt-in telemetry ingestion API (`FastAPI` + SQLite WAL) and local `Streamlit` analytics dashboard over `friday_harness` `RunLedger` outputs.

---

## Why Recurrent Depth (Instead of MoE)?

On memory-constrained laptops (e.g., 16 GB RAM / integrated GPU), converting a dense model into a Mixture-of-Experts (MoE) multiplies total RAM/VRAM requirements. **Recurrent-depth looping** does the opposite:
- **Zero base-weight growth:** All 24 base layers stay frozen (~1.0–1.3 GB in `Q4_K_M`). With a 0-LoRA pure-recurrence adapter, `T=1` remains bit-for-bit identical to stock LFM3 (zero multimodal/chat forgetting).
- **Dynamic depth at inference:** Loop a symmetric middle block (`L8–L15`, two full `[conv, sliding_attn, conv, full_attn]` cycles) once (`T=1`, fast voice/chat), twice (`T=2`), or three times (`T=3`, deep planning/tool-calling/coding)—often reducing output reasoning tokens on hard tasks.
- **Quantization rescue:** Extra recurrent passes help recover reasoning accuracy lost under aggressive 4-bit quantization.

---

## Planned Architecture

```mermaid
flowchart LR
    subgraph DataLayer ["1. Data Pipeline (Rust PyO3 + Python)"]
        PUB["Public Datasets\n(Tool-Use, Code, Reasoning)"] --> DEDUP["Rust PyO3 Pipeline\n(MinHash / Exact Dedup + Schema Transform)"]
        SOTA["SOTA Teacher Distillation\n(Verified Traces + Replay)"] --> DEDUP
        DEDUP --> PACK["Tokenized Packed Shards\n(Arrow / Parquet)"]
    end

    subgraph TrainLayer ["2. Recurrent-Depth Training (PyTorch / Cloud GPU)"]
        PACK --> MODEL["Frozen LFM3 24L Backbone\n(L0–L7 → Loop[L8–L15 × T] → L16–L23)"]
        ADAPT["Loop Bridge Adapter (~5–15 MB)\n(0-LoRA Pure Recurrence vs. + Per-Pass LoRA)"] <--> MODEL
        OPT["Pluggable Optimizers\n(AdamW / Grokfast / Muon)"] --> ADAPT
    end

    subgraph EvalLayer ["3. Evaluation & Export"]
        MODEL --> EVAL["Ablation Suite\n(BF16 vs Q4_K_M · T=1/2/3 · +/- LoopCD)"]
        EVAL --> EXP["Export Adapter + Merged GGUF\n→ lfm3-rs & OpenFriday"]
    end
```

---

## Key Technical Components

### 1. Rust (`pyo3` + `maturin`) Data Pipeline
- Fast multithreaded exact & near-duplicate removal (SHA-256 / MinHash LSH).
- Deterministic schema normalization into LFM3's native `<tools>` / chat template format.
- Contamination filtering against evaluation benchmarks (`daily_tasks_20.json`, `daily_tasks_generalization.json`, coding evals).
- Multimodal replay mixing (preserving `LFM3-Omni-2B` vision/audio alignment when adapting the shared 24-layer backbone).

### 2. LFM3 Recurrent-Depth Wrapper (GLM-5.4, Inkling, Looped-Qwen4 & LoopRes Inspired)
- **Prelude → Looped Core → Coda (Generic Depth `T ≥ 1`):** Default target block `L8–L15` (8 layers = 2 complete tri-hybrid cycles) or `L6–L17` (12 layers = 3 cycles), preserving early syntax/conv layers and final vocabulary projection layers while supporting arbitrary loop depth `T ∈ {1, 2, 3, …}`.
- **Loop Bridge & Residual Mechanisms (4-Way Ablation):** Empirically compare four lightweight ways to connect passes across frozen core layers:
  1. **Zero-initialized per-token sigmoid gates** (GLM-5.4 style—smooth identity start and future early-exit signal, but vulnerable to *closed-gate collapse* if gradients starve).
  2. **Open-channel pure-recurrence adapter** (Looped-Qwen4 style—guaranteed gradient flow through the recurrent channel).
  3. **LoopRes (Windowed Block Attention Residuals with Loop-Aware Keys)** (NUS-HPC-AI-Lab style—depth-wise attention over block outputs within a sliding window of the latest $W$ loops, e.g. $W=1$, using trainable per-`(block, loop_step)` keys to prevent indistinguishable iterates and shortcut collapse).
  4. **Un-gated baseline** (control).
  Gate open rates, depth-attention weights, and pass-to-pass hidden state deltas are logged continuously during training.
- **Virtual Cache Isolation & Hybrid Multi-Pass KV:** Because half of LFM3's layers are stateful `Lfm3ShortConv` (`conv_L_cache = 7`) alongside GQA attention layers, each `(layer_idx, loop_step)` isolates its own rolling `conv_state` for arbitrary `loop_step ∈ {1..T}`. For `full_attention` layers inside the loop, we benchmark **GLM-5.4-style Hybrid Multi-Pass KV** (reusing Pass-1 full KV + a 256-token sliding window on passes `t ≥ 2`) to keep long-context RAM growth near zero.
- **Training-Free LoopCD (Loop-wise Contrastive Decoding):** Optionally contrast the final loop pass against an earlier pass—either `LoopCD-Hidden` (before `lm_head`, zero extra vocab projection cost) or `LoopCD-Logits`—to sharpen hard reasoning tokens and test whether `T=2 + LoopCD` can match `T=3` at lower latency.

### 3. Controlled Experiment & Ablation Suite
We treat every architectural choice as a hypothesis to validate empirically on LFM3-1.7B / Omni-2B:
- **Staged Training Progression:** **`0-LoRA Loop`** (100% frozen base weights, zero `T=1` forgetting) → **`Full SFT + Loop`** (unfrozen 24L text backbone with vision/audio encoders frozen + multimodal replay) → **Freeze SFT+Loop + Per-Pass LoRA** (`t ≥ 2` only vs. `t = 1..T` for depth-specific / Stage 2 specialization), verified at every step via a **same-weights depth-scaling check** (`T=1 → T=2 → T=3`) to rule out 1-pass shortcuts.
- **Loop Span:** `L8–L15` (8L) vs. `L6–L17` (12L) vs. `L0–L23` (all 24L).
- **Loop Bridge & Residual Design:** Un-gated loop vs. zero-initialized per-token gates vs. open-channel recurrence vs. **LoopRes** (windowed block attention residuals with trainable loop-aware keys, $W \in \{1, 2\}$), tracking gate/attention distributions to catch closed-gate or shortcut collapse.
- **Depth & Decoding Scaling:** `T=1` vs. `T=2` vs. `T=3`, with and without **LoopCD** (`LoopCD-Hidden` / `LoopCD-Logits`), reporting pass@1, **median tokens-to-solution**, truncation rates, and wall-clock latency.
- **Multi-Pass KV Memory Trade-off:** Full separate per-pass KV vs. Hybrid 256-token sliding KV on passes `t ≥ 2`.
- **Adaptive Depth (Stretch):** Token-level early exit using gate scores to skip looping on trivial tokens.
- **Optimizer Registry:** Plug-and-play A/B benchmarks of **AdamW**, **Grokfast** (EMA gradient filtering), and **Muon** on identical seeds, data slices, and token budgets.
- **Quantization Matrix:** Standardized evaluation across `BF16` vs. `Q4_K_M`, `T=1 / 2 / 3` (± LoopCD), and Baseline vs. `0-LoRA Loop` vs. `Full SFT + Loop` vs. `Frozen SFT+Loop + Per-Pass LoRA` (plus `LoRA-only` control).

---

## Metrics & KPI Evaluation

[`evals/summarize_metrics.py`](evals/summarize_metrics.py) is the primary KPI comparison tool for checking whether a model, loop adapter, or quantization change is actually improving. It aggregates `metrics.json` records emitted by OpenFriday's `RunLedger` across `(model_id, adapter_id, loop_depth, quantization)`.

```bash
# Scan OpenFriday's OS-native RunLedger dir + ./eval_runs
python3 evals/summarize_metrics.py

# Compare specific run folders (Markdown or machine-readable JSON)
python3 evals/summarize_metrics.py --runs-dir eval_runs/baseline_bf16 eval_runs/loop_t2
python3 evals/summarize_metrics.py --runs-dir eval_runs --json
```

Key KPIs reported per group:
- **Completion %:** Overall plus per-track (`CU %`, `Coding %`, `Other %`).
- **Completed-run tokens (`med/p90`):** `In`, `Cache`, **`Reason` (thinking tokens)**, `Out`, and `Total` (incomplete runs are excluded so timeouts never skew token medians).
- **Tool reliability:** `CU/Code/Other` call totals, plus `tool_errors`, `tool_retries`, and `schema_parse_errors` in `--json` mode.
- **Speed & failure modes:** Median wall-clock latency (`Med Lat (s)`), median decode throughput (`Med tok/s`), and counted `failure_reason` breakdown.

Full schema, platform default paths, and checkpoint-comparison guidance: **[docs/metrics.md](docs/metrics.md)**.

---

## Target Repository Layout

```text
lfm3-loop-train/
├── AGENTS.md                  # AI coding & ML engineering guidelines
├── README.md
├── docs/
│   ├── lfm3_schema.md         # Locked canonical LFM3-Omni-2B ChatML + multimodal schema
│   ├── metrics.md             # KPI comparison guide & RunLedger metrics.json schema
│   └── milestone1_status.md   # Milestone 1 completed/pending tracker & design decisions
├── configs/
│   └── dataset_manifest.yaml  # Verified 15-source Milestone 1 manifest (seed=42)
├── scripts/
│   ├── download_datasets.py   # Streaming + selective GUI dataset downloader
│   ├── prepare_dataset.py     # LFM3 normalization, Rust dedup/decontam & bucketed Parquet export
│   └── verify_schema.py       # Local LFM3-Omni-2B chat_template.jinja verification
├── rust_dataprep/             # PyO3 + Maturin + Rayon crate (dedup, decontam, schema validation)
├── src/lfm3_loop/
│   ├── modeling_loop.py       # LFM3 recurrent-depth wrapper & virtual cache manager
│   ├── adapters.py            # Loop bridge adapter + per-pass LoRA modules
│   ├── optimizers.py          # AdamW / Grokfast / Muon factory
│   ├── train.py               # Single-GPU training loop (gradient checkpointing, BF16)
│   └── export.py              # Adapter safetensors + GGUF conversion helpers
├── evals/                     # Automated eval runners & KPI aggregator (`summarize_metrics.py`)
└── tests/                     # Unit tests (rust_dataprep, cache isolation, loop equivalence)
```

---

## Roadmap

### Milestone 1 — Data Engine & Evaluation Prep *(In Progress)*
- [x] **Canonical LFM3-Omni-2B Schema:** Locked and verified against `models/LFM3-Omni-2B/chat_template.jinja` ([docs/lfm3_schema.md](docs/lfm3_schema.md), `scripts/verify_schema.py`).
- [x] **Rust Data Engine (`rust_dataprep`):** Built `pyo3` + `maturin` + `rayon` crate with deterministic SHA-256 exact dedup, MinHash LSH near-dedup, n-gram contamination filtering, strict LFM3 schema validation, and length bucketing (`cargo test` + `pytest` passing).
- [x] **Stage 1 General Multimodal + Agentic Dataset (`38,887` frozen paper split; `37,787` `processed_friday_v3` assistant split):** Downloaded, normalized, deduplicated, and decontaminated 15 sources into length-bucketed Parquet shards (`le_1k`, `1k_2k`, `2k_4k`, `4k_8k` + stratified `val`). Re-audit on 2026-12-29 confirmed **`0` 12-gram hits** against **`18,727` eval prompts** (including BFCL v3, BBH, and short ScreenSpot-Pro) and `0` token-audit errors on `processed_friday_v3`.
- [x] **Benchmark & Evaluation Plan (BF16-First):** Locked in [docs/benchmark_plan.md](docs/benchmark_plan.md) + [configs/benchmark_manifest.yaml](configs/benchmark_manifest.yaml); downloaded & prepped all 15 public benchmarks + OpenFriday daily tasks into `data/benchmarks/` with Rust 12-gram contamination audit.
- [x] **Stage 3 Core-24, Frozen `v4.0.0` Friday Mode & Zero-Teacher Procedural Dataset (`v4.0.1`):** Legacy `v3_harness_contract.py` (paper ablations) + frozen [v4_friday_mode_contract.py](scripts/data/v4_friday_mode_contract.py) (fingerprint `82858bfc...`, importing prompts/schemas/`tool-batch` GBNF directly from `OpenFriday`), zero-teacher generator (`scripts/data/generate_v4_procedural.py`) → **`data/processed_v4_procedural/` (`5,029` clean rows: `4,285` train / `744` val, `62` strictly editable text-input microbatches with `0` bogus menu/title-bar targets, `0` drops, `0` image overlap, `0` token-audit errors, SHA-256 verified)**, 4-pillar generator (`scripts/data/generate_stage3_trajectories.py`, teacher mode disabled by default), fixed 32K shard builder (`scripts/data/build_stage3_shards.py`), Suite B mixes (`configs/suite_b1_knowledge_heavy.yaml`, `configs/suite_b2_delegation_first.yaml`), sealed RQ2 & RQ3 harnesses, **`72 passed`** pytest suite, and [docs/pre_sft_audit_2026_12_29.md](docs/pre_sft_audit_2026_12_29.md).
- [ ] **Stage 2/3 Combined Dataset Scaling (No-Teacher + VibeThinker SSP/MGPO):** Confirmed 2026-12-29: **no external teacher API**. Combine clean `processed_friday_v3` (excluding `friday_harness/tinsel_alpha` and fixing its `177` train/val image overlaps via image-grouped splitting) + `processed_v4_procedural` + open audio/delta-frame/drag data if collected, persist `group_id`/`mode` columns in Parquet, run perceptual image & sub-12-gram audits, then launch Option A Dual-Mode SFT and VibeThinker-style sandboxed MGPO/RLVR.

### Milestone 2 — Loop Prototype
- [ ] Implement `Lfm3LoopedForCausalLM` / `Lfm3OmniLoopedForConditionalGeneration` with generic `T ≥ 1` virtual `ShortConv` + KV-cache slots (`L8–L15 × T`) and verify `T=1` matches stock `LFM3-Omni-2B` bit-for-bit.

### Milestone 3 — First Cloud Training Run (`0-LoRA Loop` → `Full SFT + Loop` → `+ Per-Pass LoRA`)
- [ ] Run controlled ablations on cloud GPU (40–80 GB recommended for multimodal `4k–8k` at `T=3`) in staged order: **(1) `0-LoRA Loop`** (frozen-base depth-scaling baseline) → **(2) `Full SFT + Loop`** (unfreezing the 24L text backbone with vision/audio encoders frozen + multimodal replay to bridge `LFM3-Omni-2B`'s missing `Agentic RL`) → **(3) Freeze Step 2 + Per-Pass LoRA** (`t ≥ 2` vs. `t = 1..T` for depth specialization and Stage 2 Friday specialization). Sweep bridge architectures (gated vs. open-channel vs. LoopRes) and `AdamW` vs. `Grokfast` / `Muon`, selecting checkpoints via held-out multi-depth `ΔNLL(T=1 → T)`.

### Milestone 4 — Quantization, LoopCD, Long-Context & Handoff
- [ ] Evaluate `Q4_K_M` across `T=1 / 2 / 3` (± `LoopCD`) against OpenFriday's benchmarks—tracking accuracy, median tokens-to-solution, truncation rate, and latency—and export artifacts for `lfm3-rs`.
- [ ] *(Stretch — Stage 3)* Extend `LFM3-Omni-2B` from 32k → **64k–128k** effective context length (backbone is already configured for `max_position_embeddings=128000`, `rope_theta=1e6`, `partial_rotary_factor=0.5`, with only 6/24 `full_attention` layers) via LoRA on the 6 `full_attention` layers + long-context SFT.

### Milestone 5 — Post-Hoc Speculative Drafting & Early-Exit Calibration
- [ ] Train a lightweight **1-layer post-hoc EAGLE / MTP draft head** on top of the **100% frozen** Milestone 3 looped winner (self-distilled from final hidden states + target logits, sharing `lm_head`) so `T=1` parity, multimodal alignment, and Milestone 3 depth-scaling ablations stay completely unconfounded.
- [ ] Benchmark lossless linear speculative verification across `T=1 / 2 / 3` (± `LoopCD`) with **hybrid adaptive gating** (`n ≥ 3–4` n-gram / prompt-lookup → EAGLE/MTP head → `k = 0` fallback via acceptance EMA), reporting acceptance rates and net `tok/s` on OpenFriday tool-calling, coding, and chat splits; export the draft head weights for `lfm3-rs`.
- [ ] *(Stretch)* If Milestone 3 validates clean per-token gate separation, calibrate token-level early-exit thresholds (`T=1` vs. `T=3`) on held-out evals for `lfm3-rs` Milestone 7.

### Milestone 6 — Research Paper & Reproducible Release *(Final Step)*
- [ ] Run the full controlled ablation matrix on **Kabré (CeNAT, Costa Rica — L40S GPUs)**: 0-LoRA bridges (`glm_damp`, `gated`, `loopres`, `open`), **Per-Loop LoRA** (`loop_step ≥ 1`), Shared-Loop LoRA control, parameter-matched `T=1` LoRA control, and `BF16` vs. `Q4_K_M` (`T=1 / 2 / 3 / 4`, ± `LoopCD`).
- [ ] Write and publish the final paper — ***Zero-Forgetting Depth Refinement: Retrofitting Frozen Multimodal Models with Recurrent Bridges and Per-Loop LoRA*** ([docs/paper_plan.md](docs/paper_plan.md)) — documenting zero catastrophic forgetting across audio, video, image, and text at `T=1` alongside test-time refinement gains at `T ≥ 2`.

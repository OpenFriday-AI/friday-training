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

## Repository Layout

> **Versioning note:** Dataset version (**`data/processed_v1/`** → **Friday v1**, next release `v1.5`) is distinct from the **OpenFriday harness contract version** (`v4.0.0` in `scripts/data/v4_friday_mode_contract.py`).

```text
friday-loop-train/
├── AGENTS.md                  # AI coding & ML guidelines (synced to Friday v1)
├── README.md
├── docs/
│   ├── audit_processed_v1_2026_12_31.md   # Current dataset & repo cleanup audit
│   ├── running_on_kabre.md                # Primary HPC setup, Slurm arrays & eval gates
│   ├── running_on_modal.md                # Backup Modal GPU runner guide
│   ├── phase3_quant_and_openfriday_audit.md # Direct BF16 vs Q4_K_M quant-gap protocol
│   ├── baseline_bf16_results.md           # Stock BF16 baseline (with hosted-API caveat)
│   ├── benchmark_plan.md                  # 15 public + OpenFriday eval plan
│   ├── docked_plan_v1.md                  # Docked planner v1 spec
│   ├── friday_mode_v4_sft_handoff.md      # Frozen v4.0.0 Friday Mode contract handoff
│   ├── lfm3_schema.md                     # Locked LFM3-Omni-2B ChatML + multimodal schema
│   ├── metrics.md                         # KPI comparison guide & RunLedger schema
│   ├── paper_plan.md                      # Research paper outline
│   └── archive/                           # Superseded historical snapshots
├── configs/
│   ├── dataset_manifest.yaml              # Verified raw open source manifest
│   ├── benchmark_manifest.yaml            # Tier 1/2 + OpenFriday benchmark manifest
│   ├── phase1_*.yaml                      # 5-way Phase 1 recurrent-depth matrix
│   └── phase2_*.yaml                      # Phase 2 knowledge-heavy vs delegation-first
├── scripts/
│   ├── data/                              # build_processed_v1, prepare_dataset, procedural gen, packer
│   ├── kabre/                             # Primary HPC: setup.sh, sync.sh, slurm/*.slurm
│   ├── modal/                             # Backup runner: modal_train.py
│   └── teacher/                           # Inactive distillation template (excluded from v1)
├── rust_dataprep/                         # PyO3 + Maturin + Rayon crate (dedup, decontam, schema)
├── src/lfm3_loop/                         # Loop wrapper, bridges, LoRA modes, optimizers, train.py
├── evals/                                 # Runners, gate checker, quant gap & KPI aggregator
└── tests/                                 # Unit & parity tests
```

---

## Compute Runners
- **Kabré (CNCA, Primary):** [docs/running_on_kabre.md](docs/running_on_kabre.md) (`scripts/kabre/slurm/phase1_array.slurm`, `phase1_eval_gate.slurm`).
- **Modal (Backup):** [docs/running_on_modal.md](docs/running_on_modal.md) (`scripts/modal/modal_train.py`).

## Roadmap

### Milestone 1 — Data Engine & Evaluation Prep *(Completed — Friday v1 Baseline Ready)*
- [x] **Canonical LFM3-Omni-2B Schema:** Locked and verified against `models/LFM3-Omni-2B/chat_template.jinja` ([docs/lfm3_schema.md](docs/lfm3_schema.md), `scripts/data/verify_schema.py`).
- [x] **Rust Data Engine (`rust_dataprep`):** Built `pyo3` + `maturin` + `rayon` crate with deterministic SHA-256 exact dedup, MinHash LSH near-dedup, n-gram contamination filtering, strict LFM3 schema validation, and length bucketing (`cargo test` + `pytest` passing).
- [x] **Single Canonical Dataset (`data/processed_v1/` — `41,744` clean rows, 2026-12-31):** Consolidated `general` (`36,722`), `openfriday_friday_mode` (`3,596`), `openfriday_docked` (`955`), and `knowledge_delegation` (`471`) with persisted `track` + `group_id` columns, repaired JSON-Schema `<tools>` (`9,397` rows) + `SWE-smith` tool schemas (`838` rows), TIR quarantine, zero `tinsel_alpha` / legacy tool calls, `thinking`+`content` decontamination, Union-Find grouped train/val split (`0` image overlap, `0` `group_id` overlap, `0` procedural prompt overlap), and **`0` `audit_friday_tokens` errors across all `41,744` rows (`121,050` turns, `48,332` calls)**. Packed `4,117` unique images (`693.0 MB`) into `data/bundles/images.tar`. Full audit: [docs/audit_processed_v1_2026_12_31.md](docs/audit_processed_v1_2026_12_31.md).
- [x] **Benchmark & Evaluation Suite (BF16-First):** Locked in [docs/benchmark_plan.md](docs/benchmark_plan.md) + [configs/benchmark_manifest.yaml](configs/benchmark_manifest.yaml); all 15 public benchmarks + `data/benchmarks/openfriday/` + `data/benchmarks/sealed/` ready.
- [x] **Phase 1 & Phase 2 Clean Configs:** Replaced legacy `train_*.yaml` / `v2_*.yaml` / `suite_b*.yaml` with `configs/phase1_*.yaml` (5-way recurrent-depth matrix on `data/processed_v1/`) and `configs/phase2_*.yaml` (knowledge-heavy vs. delegation-first track weights). Retired teacher artifacts into inactive `scripts/teacher/`.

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

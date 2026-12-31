# friday-loop-train — Skydive-Parity Training, Data & Eval Pipeline for `LFM3-Omni-2B`

[![Python: >=3.10](https://img.shields.io/badge/Python-%3E%3D%203.10-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Rust: PyO3](https://img.shields.io/badge/Data%20Pipeline-Rust%20%2B%20PyO3-orange.svg?logo=rust)](https://pyo3.rs/)
[![Model: LFM3-Omni-2B](https://img.shields.io/badge/Backbone-LiquidAI%20LFM3--Omni--2B-blueviolet.svg)](https://huggingface.co/LiquidAI/LFM3-Omni-2B)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

`friday-loop-train` builds zero-defect multimodal datasets (`rust_dataprep`), executes controlled training runs on Kabré L40S GPUs, and gates model promotions for the **OpenFriday** ecosystem on the frozen **`v5.0.0` Unified Contract** (imported directly from `OpenFriday`).

---

## Training Progression & Strict Gates

Every model promotion is mechanically gated by `evals/check_skydive_gate.py` against stock `LFM3-Omni-2B` BF16 baselines:

| Benchmark | Stock BF16 | Target (`Friday v1`) | Gate |
| :--- | ---: | ---: | :--- |
| `librispeech_clean` | `96.5%` | `>= 95.5%` | **Hard floor** (audio towers SHA-256 frozen) |
| `screenspot_pro` | `8.1%` | `>= 45.0%` | Dense desktop UI + `inspect_region` foveation |
| `osworld_g` | `31.6%` | `>= 60.0%` | Native OS grounding & precision motor control |
| `screenspot_v2` | `71.4%` | `>= 85.0%` | General GUI grounding |
| `bfcl_v3` / `ifeval` | `67.7%` / `81.9%` | `>= 75%` / `>= 82%` | Tool-calling & instruction fidelity |

### `Friday v1` Execution Plan (`T=1` First, Loops Parked)
1. **Stage 1 — `Friday v1` Dataset (`data/processed_v1/`, frozen `v5` contract):**
   - Built into `data/processed_v1/` via `scripts/data/build_v5_skydive_scaffold.py` (currently a 96-row token-audited `text_only_scaffold`; legacy pre-Skydive `v4` shards are archived read-only at `data/archive_pre_v1/`). Target mix covers 6 Skydive buckets: dense UI + `inspect_region` foveation, full motor (`drag`/`move_mouse`/`modifier`/`scroll`/`key_hold`) + recovery, multi-frame `(frame_t-1, frame_t, dt_ms)` ultrafast timing, paired TTS audio steering & `[INTERRUPTED]` barge-in, `draw_overlay` vector sketches, and `delegate_docked` / specialist MCP orchestration.
2. **Stage 2 — Full-LM `T=1` SFT ("Spectrum", `configs/stage2_full_sft_v5.yaml`):**
   - Unfrozen 24L text backbone + SHA-256-frozen vision/audio encoders (`librispeech_clean >= 0.955`), optimizing for output diversity / `Pass@K` to prime RL. Compatible natively with stock `llama-server` (including `/v1/realtime` streaming audio) and `lfm3-rs`.
3. **Stage 3 — MGPO ("Signal") + Offline Self-Distillation (`configs/stage3_rlvr_skydive.yaml`, trainer pending):**
   - MaxEnt-Guided Policy Optimization (`p ≈ 0.5` empirical Bernoulli-entropy prompt weighting) with deterministic CPU verifiers first (point-in-bbox/IoU, `inspect_region`, `v5` XML/`draw_overlay`, `[INTERRUPTED]` pivot), then resettable Docker sandbox rollouts (`OpenFriday/docker/`) + *Long-to-Short* shaping (`<= 400 ms/tick`), followed by offline self-distillation and `Q4_K_M` quantization.
4. **Optional Post-`v1` R&D — Looped Depth (`T=2`):**
   - `src/lfm3_loop/modeling_loop.py` and `phase1_*.yaml` (cycle-aligned `L8..L15`, `loop_start: 8, loop_end: 16`) are parked off the critical path. Revisit for **Docked Mode only** after `Friday v1` clears `screenspot_pro >= 0.45` and `osworld_g >= 0.60`.

---

## Repository Layout

See [docs/FEATURE_MAP.md](docs/FEATURE_MAP.md) for the live module index.

```text
friday-loop-train/
├── AGENTS.md                   # Research discipline, guardrails & exit gates
├── docs/
│   ├── FEATURE_MAP.md          # Enforced module -> contract -> verify index
│   ├── lfm3_schema.md          # Locked LFM3-Omni-2B ChatML + multimodal token schema
│   └── running_on_kabre.md     # Primary Kabré L40S HPC runbook + Modal backup
├── configs/                    # Phase 1 matrix, stage2_full_sft_v5.yaml, stage3_rlvr_skydive.yaml
├── rust_dataprep/              # PyO3 + Rayon SHA-256 dedup, MinHash LSH, 12-gram decontam
├── src/lfm3_loop/              # LFM3 loop wrapper, bridges, adapters, optimizers, train.py
├── scripts/
│   ├── data/                   # v5_contract.py, generate_v5_skydive.py, build_v5_skydive_scaffold.py, audit_friday_tokens.py
│   ├── kabre/                  # setup.sh, sync.sh, slurm/*.slurm
│   ├── modal/                  # Backup Modal GPU runner
│   ├── lint_guardrails.py      # AST, comment-ban, doc-link & FEATURE_MAP checks
│   └── verify.py               # Unified JSON verification CLI
├── evals/                      # Benchmark runners, check_skydive_gate.py, summarize_metrics.py
└── tests/                      # v5 contract parity, pipeline & eval-gate tests
```

---

## Verification

Run before any commit or Kabré sync:

```bash
.venv/bin/python scripts/verify.py all
.venv/bin/python scripts/verify.py dataset-audit --dataset-dir data/processed_v1
```

- **HPC & Cloud Runbook:** [docs/running_on_kabre.md](docs/running_on_kabre.md)
- **Token & Schema Reference:** [docs/lfm3_schema.md](docs/lfm3_schema.md)
- **Agent Guidelines:** [AGENTS.md](AGENTS.md)

## License

[MITNC-1.0](LICENSE) · Model weights: [LiquidAI Community License](https://huggingface.co/LiquidAI/LFM3-Omni-2B).

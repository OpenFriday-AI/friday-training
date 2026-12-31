# Benchmark & Evaluation Plan (BF16-First)

**Scope:** Evaluate `LFM3-Omni-2B` baselines and recurrent-depth checkpoints following the staged progression **`0-LoRA Loop` → `Full SFT + Loop` → `Frozen SFT+Loop + Per-Pass LoRA`** (`T = 1 / 2 / 3` ± `LoopCD`) in **`BF16` first**. Quantized (`Q4_K_M`) comparisons are deferred to Milestone 4 once BF16 depth-scaling and agentic gains are validated.

---

## Experimental Order

1. **`0-LoRA Loop` (Frozen-Base Baseline):** Freeze all 24 base layers and train only the loop bridge adapter (~5–15 MB). Verifies pure depth-scaling (`T=1 → T=2 → T=3`) with bit-for-bit `T=1` stock parity and zero multimodal risk.
2. **`Full SFT + Loop` (Stage 1 Agentic + Recurrent Base):** Unfreeze the 24-layer text backbone (keep `vision_tower`, `audio_encoder`, and `depth_config` speech-output head frozen) with multimodal replay and train jointly with the loop bridge. Builds a strong full-rank agentic + looped base (bridging `LFM3-Omni-2B`'s missing `Agentic RL`); verify it beats Step 1 without vision/audio regression.
   - **Post-Step-2 Audio Alignment Gate:** Because Stage 1 contains text + `image_text` (no audio), run `librispeech_clean` (baseline `96.5%`) and a quick speech-output spot check immediately after Step 2. If audio accuracy/WER holds near baseline, proceed directly to Step 3; if it drifts, run a short audio-alignment replay pass (~2,000–3,000 samples / ~6–8% mix: `gpt-omni/VoiceAssistant-400K`, `openslr/librispeech_asr` `train.clean.100`/`train.other.500`, `lmms-lab-audio/ClothoAQA` / `txya900619/audiocaps-16k`, plus optional stock `LFM3-Omni-2B` self-distilled speech-out turns if TTS degrades) to re-anchor the 24-layer backbone to the frozen audio towers before Step 3.
3. **Freeze Step 2 → `+ Per-Pass LoRA` (Depth / Stage 2 Specialization):** Freeze the SFT'd looped backbone from Step 2 and train lightweight per-pass LoRAs (comparing `t ≥ 2` only—preserving Step 2's `T=1` behavior—against all `t = 1..T`) for depth-specific specialization and/or OpenFriday Core-24 + MCP specialization.

---

## Evaluation Protocol (per `AGENTS.md`)

- **Same-Weights Depth-Scaling Audit:** Always evaluate the exact same checkpoint across `T=1`, `T=2`, and `T=3` to separate genuine recurrent-depth gains from 1-pass LoRA/SFT shortcuts.
- **Zero Contamination:** Every downloaded benchmark prompt is checked against `data/processed/train/*.parquet` via `rust_dataprep.find_contaminated_indices`.
- **Clean Metrics:** Report pass@1 / exact accuracy, **median tokens-to-solution**, truncation rate, and wall-clock latency with generous token caps and symmetric stop-only grading.

---

## Tier 1 — Fast Ablation Gate (BF16, ~10–15 min per checkpoint)

Run on every training ablation (bridge architecture, optimizer, `0-LoRA Loop` → `Full SFT + Loop` → `+ Per-Pass LoRA`):

| Benchmark | Source | Area | Metric |
| :--- | :--- | :--- | :--- |
| Held-out `val.parquet` | `data/processed/val/val.parquet` | Multi-depth NLL | `ΔNLL(T=1 → T=2 → T=3)` |
| **BFCL v3** (subset) | `gorilla-llm/Berkeley-Function-Calling-Leaderboard` | Tool calling, multi-turn, irrelevance | AST / execution accuracy |
| **ScreenSpot-v2** | `OS-Copilot/ScreenSpot-v2` | Desktop / Web / Mobile GUI grounding | Click-in-bbox accuracy |
| **ScreenSpot-Pro** | `likaixin/ScreenSpot-Pro` | High-res pro desktop apps (IDE/CAD/Office/OS) | Click-in-bbox accuracy |
| **GSM8K** | `openai/gsm8k` (`test`) | Multi-step arithmetic depth scaling | Exact match |
| **HumanEval+** | `evalplus/humanevalplus` | Function-level Python coding | pass@1 |
| **IFEval** | `google/IFEval` | Chat / instruction-following regression | Prompt-level strict accuracy |
| **OCRBench** | `echo840/OCRBench` | Vision / screen-text reading regression | Exact match score |

---

## Tier 2 — Full Evaluation Matrix (BF16, pre-release & Milestone 3 winner)

| Benchmark | Source | Area | Metric |
| :--- | :--- | :--- | :--- |
| **OpenFriday Daily Tasks 20** | `OpenFriday/scripts/daily_tasks_20.json` | End-to-end OpenFriday desktop harness | Auditor pass@1, tokens, latency |
| **OpenFriday Generalization** | `OpenFriday/scripts/daily_tasks_generalization.json` | OOD OpenFriday desktop tasks | Auditor pass@1, tokens, latency |
| **OSWorld-G** | `MMBench-GUI/OSWorld-G` (or `xlangai/OSWorld-G`) | Desktop GUI grounding | Click-in-bbox accuracy |
| **MATH-500** | `HuggingFaceH4/MATH-500` | Harder math depth scaling | Exact match |
| **MBPP+** | `evalplus/mbppplus` | Coding coverage | pass@1 |
| **BBH** | `lukaemon/bbh` / `maveriq/bigbenchhard` | Multi-step logic reasoning | Exact match |
| **MMLU-Pro** | `TIGER-Lab/MMLU-Pro` | General knowledge regression | 10-choice accuracy |
| **MMStar** | `Lin-Chen/MMStar` | General vision understanding regression | Accuracy |
| **DocVQA** | `lmms-lab/DocVQA` (`val`) | Document / screenshot reading regression | ANLS |
| **LibriSpeech (`test-clean`)** | `openslr/librispeech_asr` | Audio ASR retention (voice mode) | Word Error Rate (WER) |
| **MMAU** | `gamma-lab-umd/MMAU` (or audio QA fallback) | Audio reasoning retention | Accuracy |

---

## Local Storage Layout

All benchmarks are downloaded and prepped into `data/benchmarks/` (gitignored):

```text
data/benchmarks/
├── openfriday/
│   ├── daily_tasks_20.json
│   └── daily_tasks_generalization.json
├── tier1/
│   ├── bfcl_v3/
│   ├── screenspot_v2/
│   ├── screenspot_pro/
│   ├── gsm8k/
│   ├── humaneval_plus/
│   ├── ifeval/
│   └── ocrbench/
├── tier2/
│   ├── osworld_g/
│   ├── math500/
│   ├── mbpp_plus/
│   ├── bbh/
│   ├── mmlu_pro/
│   ├── mmstar/
│   ├── docvqa/
│   ├── librispeech_clean/
│   └── mmau/
└── benchmark_report.json
```

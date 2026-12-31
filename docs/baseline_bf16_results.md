# LFM3-Omni-2B BF16 Baseline Results (`baseline_bf16`)

**Date:** 2026-12-07  
**Model:** `LiquidAI/LFM3-Omni-2B` (BF16, `T=1`, greedy `temperature=0.0`)  
**Runner:** `evals/run_benchmarks.py`  
**Artifacts:** `runs/baseline_bf16/summary.json` + per-sample JSONL checkpoints (`13,258` samples across all 15 Tier 1 & Tier 2 public benchmarks)  
**Execution:** `humaneval_plus` and `mbpp_plus` evaluated locally via `llama-server`; remaining 13 benchmarks evaluated via Liquid AI's OpenAI-compatible API (`https://api.liquid.ai/openai/v1`, `model=lfm3-omni-2b`, `--workers 16`).  
> **Caveat (2026-12-30 audit):** Liquid AI's hosted API silently dropped the top-level OpenAI `tools` field on grounding tasks (`screenspot_v2`, `screenspot_pro`, `osworld_g`). Direct HF `AutoProcessor` BF16 `T=1` (same stock weights with native `<tools>`/`<tool_call>` XML) scores **`83.41%` on `screenspot_v2`** and **`14.29%` on `screenspot_pro`**. Always compare quantized/looped runs against **direct local BF16 `T=1`**, not the hosted API grounding numbers below.

---

## 1. Full 15-Benchmark Scoreboard

| Benchmark | Tier | Area | Modality | Samples | Metric | Score | Med. Tokens | Trunc. Rate |
| :--- | :---: | :--- | :--- | :---: | :--- | :---: | :---: | :---: |
| `humaneval_plus` | T1 | Coding | Text | 164 | `pass@1` | **56.10%** | 167.0 | 0.0% |
| `mbpp_plus` | T2 | Coding | Text | 378 | `pass@1` | **65.08%** | 56.0 | 0.3% |
| `ifeval` | T1 | Chat Regression | Text | 541 | `prompt_strict_acc` | **81.89%** | 168.0 | 8.3% |
| `mmlu_pro` | T2 | Knowledge | Text | 500 | `acc` | **31.40%** | 4.0 | 4.4% |
| `math500` | T2 | Reasoning | Text | 500 | `exact_match` | **52.40%** | 293.0 | 14.0% |
| `gsm8k` | T1 | Reasoning | Text | 1,319 | `exact_match` | **78.77%** | 151.0 | 0.6% |
| `bfcl_v3` *(see §2)* | T1 | Tool Calling | Text | 2,793 | `tool_acc` | **67.67%** | 44.0 | 0.4% |
| `bbh` *(stratified)* | T2 | Reasoning | Text | 500 | `exact_match` | **47.20%** | 123.0 | 3.8% |
| `ocrbench` | T1 | Vision OCR | Image+Text | 1,000 | `acc` | **77.90%** | 4.0 | 0.0% |
| `docvqa` | T2 | Vision Doc | Image+Text | 500 | `anls` | **82.98%** | 6.0 | 0.0% |
| `osworld_g` | T2 | GUI Grounding | Image+Text | 510 | `click_acc` | **31.57%** | 14.0 | 0.4% |
| `screenspot_v2` | T1 | GUI Grounding | Image+Text | 1,272 | `click_acc` | **71.38%** | 19.0 | 0.1% |
| `screenspot_pro` | T1 | GUI Grounding | Image+Text | 1,581 | `click_acc` | **8.10%** | 13.0 | 0.9% |
| `mmstar` | T2 | Vision QA | Image+Text | 1,500 | `acc` | **51.27%** | 46.0 | 4.1% |
| `librispeech_clean` | T2 | Audio ASR | Audio+Text | 200 | `1-wer` | **96.49%** | 25.0 | 0.0% |

---

## 2. `bfcl_v3` Per-Split Breakdown

| Split | Samples | Tool Accuracy | Tool Called Rate | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `BFCL_v3_live_simple` | 258 | **98.4%** | 98.4% | Strong single-function selection |
| `BFCL_v3_live_multiple` | 1,053 | **96.6%** | 99.1% | Strong multi-candidate selection |
| `BFCL_v3_live_irrelevance` | 882 | **70.0%** | 30.0% | Over-calls tools 30% of the time when irrelevant |
| **Live Single-Turn Subtotal** | **2,193** | **86.2%** | — | Reliable single-turn tool-calling baseline |
| `BFCL_v3_multi_turn_base` | 200 | **0.5%** | 0.5% | Requires external `involved_classes` + stateful multi-turn env |
| `BFCL_v3_multi_turn_miss_func` | 200 | **0.5%** | 0.5% | Requires external `involved_classes` + stateful multi-turn env |
| `BFCL_v3_multi_turn_miss_param` | 200 | **0.0%** | 0.0% | Requires external `involved_classes` + stateful multi-turn env |

---

## 3. Evaluation Audit & Runner Fixes Applied

During baseline verification, four harness/API issues were discovered and fixed in `evals/run_benchmarks.py`:

1. **`bbh` Stratification (`6,511 → 500`):** `load_bbh()` previously expanded all 6,511 examples across 27 BBH tasks instead of honoring `max_samples: 500`. Updated to deterministic stratified sampling (`seed=42`) across all 27 tasks.
2. **GUI Grounding Coordinate Parser (`parse_xy_coord`):** The model frequently outputs 4-number bounding boxes (`[x1, y1, x2, y2]`, `click(x1, y1, x2, y2)`) or JSON `point_2d: [x, y]`. Adding bbox-center + bracket parsing lifted `screenspot_v2` (`49.53% → 71.38%`), `osworld_g` (`18.24% → 31.57%`), and `screenspot_pro` (`7.08% → 8.10%`) via offline rescoring.
3. **Liquid AI Hosted API Tool & Audio Compatibility:**
   - The hosted `/openai/v1` endpoint for `lfm3-omni-2b` silently drops the top-level OpenAI `tools` field. `eval_bfcl` now injects LFM3's native `<tools>...</tools>` + `<tool_call>` XML schema into the system prompt for remote API runs (lifting `bfcl_v3` from `31.47% → 67.67%` overall and `86.2%` on live splits).
   - `eval_librispeech` now transcodes `.flac` to 16 kHz mono `.wav` in-memory via `ffmpeg` (`format: "wav"`), matching OpenAI `input_audio` requirements.
4. **LaTeX Normalization (`math500`):** Added stripping for `\left`, `\right`, and spacing commands (`\,`, `\!`, `\;`, `\:`) in `normalize_math_ans` (`52.00% → 52.40%`).
5. **Fast Resumable API Execution:** Added `--workers`, `--model`, `--api-key` (auto-loading `.env`), retry/backoff on `429`/`5xx`, clean abort on `401`/`402`/`403`, and deterministic stratified `--limit`.

---

## 4. Key Takeaways for Milestone 3 (Looped SFT & Agentic Specialization)

- **Already strong (regression-guard targets):** Audio ASR (`librispeech_clean`: 96.5%), Document/OCR (`docvqa`: 83.0%, `ocrbench`: 77.9%), instruction following (`ifeval`: 81.9%), grade-school math (`gsm8k`: 78.8%), and single-turn tool selection (`bfcl_v3_live_simple/multiple`: 96.6–98.4%).
- **Primary headroom targets for `T=1 → T=2 → T=3` looped recurrence + Stage 1/2 SFT:**
  1. **Dense Desktop GUI Grounding:** `screenspot_pro` (**8.10%**) and `osworld_g` (**31.57%**).
  2. **Deep Reasoning & Knowledge:** `mmlu_pro` (**31.40%**, 4-token direct answering without CoT), `bbh` (**47.20%**), `math500` (**52.40%**, 14% truncation at `max_tokens=1024`), and `mmstar` (**51.27%**).
  3. **Tool Abstention & Multi-Turn Agency:** `bfcl_v3_live_irrelevance` (**70.0%**) plus full multi-turn trajectories on `Jarvis/friday_harness` (`daily_tasks_20.json`).

---

## 5. Reproducing / Fast Ablation Command

```bash
# Fast ~5-minute stratified gate (200 samples/benchmark)
.venv/bin/python evals/run_benchmarks.py \
  --base-url https://api.liquid.ai/openai/v1 \
  --model lfm3-omni-2b \
  --run-name my_run \
  --limit 200 \
  --workers 16
```

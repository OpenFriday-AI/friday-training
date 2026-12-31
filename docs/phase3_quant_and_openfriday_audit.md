# Phase 3 Audit: OpenFriday `llama-server` (`Q4_K_M`) vs. Direct BF16 (`T=1`)

## Findings From `OpenFriday/` Source Inspection (2026-12-30)

1. **Both weights and multimodal projector are 4-bit quantized** (`OpenFriday/models/README.md`, `OpenFriday/scripts/download_models.py`, `OpenFriday/lfm3_inference_engines/engines/llamacpp_engine.py`):
   - Backbone: `LFM3-Omni-2B-Q4_K_M.gguf` (`~1.02 GB`)
   - Multimodal projector: **`mmproj-LFM3-Omni-2B-Q4_K_M.gguf`** (`~0.27 GB`)
   - On a 2B omni-modal model, quantizing `mmproj` to `Q4_K_M` hits dense visual grounding (`screenspot_v2`, `screenspot_pro`, `osworld_g`) and small-text OCR/DocVQA especially hard.
2. **Exact `llama-server` launch flags** (`OpenFriday/lfm3_inference_engines/engines/llamacpp_engine.py#L474-L495`):
   - `-m <model.gguf> -c <ctx_size> -np 1 -ngl <n_gpu_layers> -t <n_threads> --port <port> --host 127.0.0.1 --cache-reuse 256 --mmproj <mmproj.gguf> --mmproj-offload`
3. **Why our Kabré `T=1` BF16 run beat `baseline_bf16` on grounding:**
   - `baseline_bf16` ran grounding through **Liquid AI's hosted API**, which silently dropped the top-level OpenAI `tools` field (`docs/baseline_bf16_results.md#L54`), forcing freeform `click(x, y)` / bbox outputs (`screenspot_v2`: `77.12%` rescored; `screenspot_pro`: `8.73%` rescored).
   - Direct HF `AutoProcessor` BF16 passes the native `<tools>` / `<tool_call>` XML schema and yields **`83.41%` on `screenspot_v2`** and **`14.29%` on `screenspot_pro`** with **zero training** (exact same frozen stock weights).

## Apples-to-Apples Quantization-Gap Protocol

Measure the **real** `BF16 → Q4_K_M` drop using the exact same `evals/run_benchmarks.py` runner and patched parsers (do **not** compare against the hosted API `baseline_bf16`):

```bash
# 1. Start OpenFriday's local llama-server (Q4_K_M + mmproj Q4_K_M) on port 8089, then:
.venv/bin/python evals/run_benchmarks.py \
  --base-url http://127.0.0.1:8089 \
  --run-name openfriday_q4km_base \
  --only gsm8k,math500,mmstar,bfcl_v3,screenspot_v2,docvqa \
  --output-dir eval_runs

# 2. (Optional quick mmproj ablation) Swap ONLY mmproj to BF16/F16/Q8_0 on llama-server
#    to separate vision-projector quant loss from language-backbone quant loss.

# 3. Compute quant gap (and rescue ratio once Q4_K_M looped inference lands in friday-inference):
.venv/bin/python evals/compare_quant_gap.py \
  --bf16 eval_runs/<bf16_t1_run>/summary.json \
  --q4-base eval_runs/openfriday_q4km_base/summary.json \
  --json-out eval_runs/phase3_quant_gap.json

# With looped Q4_K_M results:
.venv/bin/python evals/compare_quant_gap.py \
  --bf16 eval_runs/<bf16_t1_run>/summary.json \
  --q4-base eval_runs/openfriday_q4km_base/summary.json \
  --q4-loop eval_runs/<q4km_t2_run>/summary.json \
  --json-out eval_runs/phase3_quant_rescue.json
```

## Quick OpenFriday Check (no training required)

- **Easy win to test before waiting for looped inference:** check if Liquid AI publishes an `F16` / `BF16` / `Q8_0` `mmproj` in `LiquidAI/LFM3-Omni-2B-GGUF`. Even keeping the backbone at `Q4_K_M` (~1.02 GB), upgrading only the ~0.27 GB projector can recover a large fraction of grounding/OCR loss at negligible RAM cost.

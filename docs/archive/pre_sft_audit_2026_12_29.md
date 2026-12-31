> [!NOTE]
> **Historical snapshot — superseded by** [`../audit_processed_v1_2026_12_31.md`](../audit_processed_v1_2026_12_31.md) and [`../../README.md`](../../README.md). Retained for audit trail only.

# Pre-SFT Repository & Data Audit (2026-12-29)

> **Scope:** Read-only audit across `friday-loop-train` and `OpenFriday` conducted before Stage-3 SFT & VibeThinker-style sandboxed MGPO/RLVR post-training.  
> **Frozen Contract:** `v4.0.0` (`scripts/data/v4_friday_mode_contract.py`), SHA-256 fingerprint: `82858bfc11b248b78157c70b197c6be83793668cf6d46e4b7f045977b5c437da`  
> **Key Decisions Locked:** **No external teacher API** — rely on existing/open datasets, procedural generation, and VibeThinker-style Spectrum-to-Signal (SSP) + sandboxed MGPO/RLVR. Runtime code in `OpenFriday` and `train.py` was **not** modified during this pass to keep active benchmark runs isolated.

---

## Summary of Data Coverage (`data/processed_friday_v3` vs `data/processed`)

| Dataset | Total Rows | `image_text` | `audio_text` | Multi-frame / Delta pairs | `computer_use_gui` (text-only) | `terminal_coding` | `tool_calling` | `assistant_replay` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `data/processed` | 38,887 | 8,891 | **0** | **0** | 8,908 (17) | 3,573 | 14,834 | 11,572 |
| `data/processed_friday_v3` | 37,787 | 8,891 | **0** | **0** | 8,906 (15) | 3,564 | 13,745 | 11,572 |

**GUI verification (`data/processed_friday_v3`):**
- All `8,891` referenced images exist on disk (`missing_imgs=0`) and all coordinates lie inside `[0, 1000]` (`coord_oob=0`).
- Action coverage gap: `click` = `4,934`, **0** `drag`/`scroll`/`type_text`/`press_key`/`highlight`/`wait` rows.
- Legacy retired tools still appear in 7 `friday_harness/tinsel_alpha` calls (`check_documentation`, `quick_answer`, `create_spreadsheet`, `lookup_tutorial`, `update_spreadsheet`).
- `1,100` skipped rows in `data/processed_friday_v3/dataset_report.json` (`1,096` external + `4` `friday_distill`), of which `1,054` (95.8%) are `Nanbeige/ToolMind` (`826` undeclared arg, `228` missing required arg).
- `data/processed_stage3_v1` and `data/raw/telemetry_verified.jsonl` (referenced by `configs/suite_b1_*.yaml` and `suite_b2_*.yaml`) do **not** exist yet.

---

## Current Loop Run Diagnostic (`runs/train_0lora_glm_damp_adamw`)

From `runs/train_0lora_glm_damp_adamw/metrics.jsonl` (step `5176`):
- `val/nll_t1 = 0.90795` → `val/nll_t2 = 0.69733` (`-0.21062`) → `val/nll_t3 = 0.69737` (`+0.00004` vs `T=2`).
- `loop/pass1_gate_mean ≈ 0.20–0.41` (`pass1_rel_delta ≈ 0.17–0.51`).
- **`loop/pass2_gate_mean ≈ 0.0022–0.0095`, `pass2_gate_open_frac = 0.0`** — pass 2 collapsed shut due to terminal-only loss at a single sampled `depth_t ∈ [2, 3]` and unregularized per-step `damp_proj` gates.

---

## Prioritized Faults & Fix Checklist

### Critical (Fix Before Launching Any SFT / Full-SFT Run)

| # | Location | Fault | Fix |
| --- | --- | --- | --- |
| C1 | `friday-loop-train/scripts/data/prepare_dataset.py:1182-1204` | **Decontamination silently misses BFCL v3, BBH, and short ScreenSpot-Pro prompts.** All 6 `BFCL_v3_*.json` files (2,793 rows) are JSONL (silently caught `JSONDecodeError`) with nested-list `question`; all 27 `bbh/samples.jsonl` wrap items under `examples`; `len >= 20` drops `597 / 1,581` `screenspot_pro` instructions (`davinci_macos.json` loads 0). Also looks for missing `OpenFriday/scripts/daily_tasks*.json`. | Parse `.json`/`.jsonl` per line, traverse nested `question`/`examples`, lower length threshold for GUI instructions, point directly at `data/benchmarks/jarvis` & `data/benchmarks/sealed`, and re-run decontamination check on all training shards. |
| C2 | `friday-loop-train/scripts/data/build_stage3_shards.py:72-82` | **Incompatible Parquet schema & missing `8k–32k` bucket.** Omits `modality` and `images_json` (required by `src/lfm3_loop/dataset.py:77-86`), hardcodes `num_images=0`, and calls `assign_length_bucket(token_count)` without `max_tokens=32768` (writes `8k–32k` rows to `bucket_None.parquet`). | Emit `modality` and `images_json`, support real image/delta-frame columns, pass `max_tokens=MAX_CONTEXT_TOKENS`. |
| C3 | `OpenFriday/friday_bridge/inference_connector.py:228` | **Raw audio silently dropped in Friday Mode (and Docked with context).** `effective_audio = audio_path if (not prompt or not prompt.strip()) else None` always evaluates to `None` because `LiveMotorContextBuilder` always prepends `"Live desktop state: ..."`. | Decouple `audio_path` gating from prompt non-emptiness; pass audio when `audio_path` is provided and backend supports it. |
| C4 | `OpenFriday/friday_bridge/inference_connector.py:31-32,140,244` | **`TypeError` crash** when `screen_metadata` is set without `system_prompt` (`get_compact_system_prompt(screen_ctx)` takes 0 args). | Accept optional `screen_ctx` arg or prepend/append outside the helper; also ensure `screen_metadata` never contradicts `0–1000` normalized coordinates in `friday_mode`. |
| C5 | `friday-loop-train/src/lfm3_loop/train.py:130,164-170` & `modeling_loop.py:48-50,306-308` | **Not Full-SFT ready & no selective vision/audio freeze.** `freeze_base: false` unfreezes vision/audio encoders and `depth_decoder`; `_save_atomic_checkpoint`/`_load_checkpoint` only persist `loop_bridge.*` + `lora.*`; `attach_loop_adapter` shifts `state_dict()` keys for tied `embed_tokens`/`lm_head`. | Add explicit module-level freeze (vision/audio/projector/depth_decoder frozen + SHA-256 immutability assertion before/after training) and full-weight safetensors save/load path before Stage 2. |
| C6 | Datasets (`processed`, `processed_friday_v3`) | **0 audio rows & 0 multi-frame delta pairs**, while `configs/suite_b2_delegation_first.yaml` sets `librispeech_clean >= 0.965` (above the `96.49%` BF16 baseline!). | Add audio replay data/loader support OR keep audio encoder+embeddings strictly frozen and track `librispeech_clean` regression parity (`>= 95.5%` / `<= 1 pp` drop gate). Add real/synthetic delta-frame pairs for Friday Mode v4. |

### High

| # | Location | Fault | Fix |
| --- | --- | --- | --- |
| H1 | `friday-loop-train/src/lfm3_loop/config.py:54` | Default `lora_targets` specifies `"out_proj"` instead of `"o_proj"`, silently skipping every `Lfm3Attention` output projection (`out_proj` only exists on `Lfm3ShortConv`). | Add `"o_proj"` to `lora_targets` (keep `"out_proj"` if targeting `ShortConv`). |
| H2 | `friday-loop-train/src/lfm3_loop/train.py:131-141,311-316,336-338` & `optimizers.py:80-91,112-186` | **Broken `--resume`:** restarts epoch from batch 0, drops CUDA/Python RNG (`depth_rng`, `BucketBatchSampler`), wipes `MuonWithAuxAdamW.aux_opt` and `GrokfastAdamW._ema`. | Persist batch offset + RNG states + `aux_opt.state_dict()` + `_ema` tensor dict. |
| H3 | `friday-loop-train/src/lfm3_loop/dataset.py:30-55,216-228` | Naive subsequence loss masking can unmask literal `<|im_start|>assistant\n` inside prompt-injected user/tool text; `truncation=True` after multimodal placeholder check can crash `masked_scatter`; missing shards are silently skipped; zero audio loading. | Parse turn boundaries strictly, filter/drop over-length multimodal rows instead of truncating, raise on missing shard paths. |
| H4 | `friday-loop-train/src/lfm3_loop/train.py:343-360,420` | Unflushed tail `grad_accum` carries across epoch boundaries and silently drops the final partial step. | Flush/step or zero `grad_accum` cleanly at each epoch end. |
| H5 | `friday-loop-train/scripts/data/generate_stage3_trajectories.py:390-495,586-690` | **Pillar 4 violates `friday_mode` contract** (uses `bash`/`read_file`/`web_search`, emits `<think>` text, uses `FRIDAY_V3_SPOKEN_SYSTEM_PROMPT`, puts `[INTERRUPTED]` on assistant turn); Pillars 1–2 tool results drift from `knowledge_tools.py` (`memory:m_402`, missing `query`/`count`/`summary`/`context_block`, `source_type: "web"` vs `"web_page"`); `--mode teacher` still present with silent `except: continue` and zero schema audit. | Rebuild Pillar 4 generator on top of `scripts/data/v4_friday_mode_contract.py`; align Pillars 1–2 outputs with `OpenFriday/friday_harness/knowledge_tools.py`; expand Core-24 coverage (only 5/24 called in dry-run); retire/gate `--mode teacher`. |
| H6 | `friday-loop-train/scripts/data/prepare_dataset.py:1208-1224` & `build_stage3_shards.py:130` | `dedup_key_text()` retains ~130 words of identical `system` boilerplate on non-planner rows, inflating MinHash Jaccard similarity on short trajectories and risking false-positive near-dedup collapses. | Strip `system` message inside `dedup_key_text()` consistently for all categories (also verify `10`-gram vs `12`-gram setting across docs/code). |

### Medium

| # | Location | Fault |
| --- | --- | --- |
| M1 | `OpenFriday/friday_harness/runtime/live_loop.py:678-680,716,762` | `pending_updates` is never cleared, permanently disabling the no-progress stall guard for the rest of the turn once any steering message arrives. |
| M2 | `OpenFriday/friday_harness/runtime/planning.py:26-30` | Omits `<|startoftext|>` BOS token vs `planner_records.py:32` (verify `llama-server` `add_bos` behavior). Also `build_stage3_shards.py:45-48,115-116` silently drops planner rows that carry extra metadata keys (`id`, `source`). |
| M3 | `OpenFriday/friday_bridge/inference_connector.py:28,268-270` | `/v1/chat/completions` emits `<think></think>` via `enable_thinking=False`, while `/completion` `assistant_prefix(False)` omits it. |
| M4 | `friday-loop-train/src/lfm3_loop/modeling_loop.py:59` & `adapters.py:395-405` | Trainable bridge/LoRA master weights stored in BF16 (rounding/underflow risk at `lr=2e-4–3e-4`; prefer FP32 master weights or AMP). |
| M5 | `friday-loop-train/src/lfm3_loop/cache.py:92-93` | Reusing a `LoopedHybridCache` while increasing `num_loops` (e.g., `T=2 → T=3`) leaves `loop_caches[2]` at length 0 vs `base_cache` at length `N`. |
| M6 | `friday-loop-train/scripts/data/audit_friday_tokens.py:103,107,117` | Expects top-level `manifest["sha256"]` (crashes on `data/processed/dataset_report.json`'s nested `manifest["shards"]`); skips `token_count` check whenever `num_images > 0`. *(Note: `<think>` balance false positive on `FRIDAY_MODE_SYSTEM_PROMPT` prose was already fixed in this pass.)* |
| M7 | `friday-loop-train/scripts/data/build_stage3_shards.py:113-116,155-162` | Silent `ValueError` bucket hides drop reasons; hash-based split is unstratified and can split `(variant N)` copies across train/val. |
| M8 | `configs/suite_b1_*.yaml`, `suite_b2_*.yaml`, `dataset_manifest.yaml` | Missing `data/processed_stage3_v1` & `telemetry_verified.jsonl`; `dataset_manifest.yaml` calls `xlam` both ungated and gated and omits `option_b/*` + `friday_harness/tinsel_alpha`. |
| M9 | `OpenFriday/friday_harness/runtime/context.py:337-340,567` | `est_tokens` ignores image, delta-image, and audio tokens. |

### Low

- **L1 (`train.py:290-297,383`):** `optimizer.betas` from YAML is ignored; logged `train/lr` reports only `param_groups[0]["lr"]`.
- **L2 (`OpenFriday/friday_harness/grammars.py:156,179,182,184`):** `param-value` forbids `</` (blocks typing HTML/XML closing tags); `plain-text ::= [^<]+` forbids `<` (blocks `"2 < 5"`).
- **L3 (`OpenFriday/friday_harness/runtime/turns.py:194-195`):** images attached only on `step_idx == 1`; Docked continuation steps lose visual context.
- **L4 (`docs/friday_assistant_goals.md`, `milestone1_status.md`, `README.md`, `benchmark_manifest.yaml`):** minor stale counts (`9,478` vs `9,458` eval prompts; `1,094` vs `1,096` external skips) and remaining `Jarvis/` path references.
- **L5 (Verified non-bug):** `MuonWithAuxAdamW` line 161 `ag["lr"] = group["lr"]` is safe (`group` is strictly the `aux` group scaled from `aux_lr` by `LambdaLR`).

---

## Fixes Completed in This Pass (2026-12-29)

### Code & ETL Fixes (All Verified Green)
- **Frozen `v4.0.0` contract:** `scripts/data/v4_friday_mode_contract.py` (whitelisted in `.gitignore`, fingerprint `82858bfc11b248b78157c70b197c6be83793668cf6d46e4b7f045977b5c437da`) + `tests/test_v4_contract_parity.py`.
- **C1 & H6 (`scripts/data/prepare_dataset.py`):** Fixed `load_eval_contamination_texts()` to parse JSONL `.json` files (BFCL v3), nested `question` / `examples` (BBH), and short GUI instructions (`>= 8` chars), skipping `.metadata`/`possible_answer`. Eval reference set grew from `9,458` → **`18,727` unique strings**. Re-scan confirmed **`0` 12-gram hits** in both `data/processed` (38,887 rows) and `data/processed_friday_v3` (37,787 rows). `dedup_key_text()` now strips boilerplate `system` prompts by default.
- **C2 & M2 & M7 (`scripts/data/build_stage3_shards.py`):** Emits `modality` + `images_json` matching `Lfm3ParquetDataset`, adds `assign_stage3_bucket()` (`8k_16k`, `16k_32k` — no `bucket_None`), tracks `drop_reasons`, accepts planner metadata keys, embeds no duplicate `<tools>` for Friday Mode v4, and splits train/val stratified by `(category, group_id)`.
- **C3, C4 & M3 (`OpenFriday/friday_bridge/inference_connector.py`):** Fixed `effective_audio` dropping raw audio clips whenever `"Live desktop state:"` is present; fixed `get_compact_system_prompt(screen_ctx)` `TypeError` and prevented contradictory pixel-coordinate injection when `normalized 0-1000` is active; aligned `assistant_prefix(False)` to `<|im_start|>assistant\n<think></think>`.
- **C5, H1, H2, H3, H4 & M5 (`src/lfm3_loop/`):** Added `"o_proj"` to default `lora_targets`; added `freeze_non_lm_towers()`, `snapshot_frozen_hashes()`, and `verify_frozen_hashes()` (verified at training end) plus `full_lm_weights.pt` save/load for `freeze_base=False`; implemented `state_dict()`/`load_state_dict()` for `MuonWithAuxAdamW.aux_opt` and `GrokfastAdamW._ema`; persisted CUDA/Python/`depth_rng` states + `batch_offset` on `--resume`; flushed tail `grad_accum` at epoch end; forwarded `optimizer.betas` and logged `train/aux_lr`; hardened `build_assistant_only_labels()` against spoofed `<|im_start|>assistant\n` inside `<tool_response>...</tool_response>`; raised loudly on missing shards and over-length multimodal batches (preventing `masked_scatter` crashes); guarded mid-sequence `num_loops` increase on reused `LoopedHybridCache` in `modeling_loop.py`.
- **H5 (`scripts/data/generate_stage3_trajectories.py`):** Rebuilt Pillar 4 directly on `v4_friday_mode_contract.py` (7 desktop tools, zero non-empty `<think>`, user-turn `[INTERRUPTED]`/`[USER_UPDATE]`, safe micro-batches); aligned Pillars 1–2 tool outputs with `OpenFriday/friday_harness/knowledge_tools.py` (`query`, `count`, `summary`, `memory://`, `source_type: "web_page"`); added `group_id` across all pillars; disabled `--mode teacher` unless `ALLOW_TEACHER_API=1`.
- **M1 & M2 (`OpenFriday/friday_harness/runtime/`):** Added `unhandled_updates` flag in `live_loop.py` so the no-progress stall guard re-arms while preserving `pending_updates` for session history; added `<|startoftext|>` BOS to `planning.py:plan_inputs()`.
- **M6 (`scripts/data/audit_friday_tokens.py`):** Supported both `manifest["sha256"]` and nested `manifest["shards"]` and ignored `<think>`/`<tool_call>` prose inside system prompts.
- **Verification Results (after Second-Pass Adversarial Audit & Fixes):**
  - `friday-loop-train` full pytest suite (`tests/test_critical_fixes.py` + all existing tests): **`70 passed in 31.69s`**.
  - `OpenFriday` targeted runtime/contract/planner/Skydive pytest suite: **`96 passed in 5.30s`**.
  - `audit_friday_tokens data/processed_friday_v3` (tightened system-prompt rules): **`{'rows': 37787, 'assistant_turns': 117156, 'calls': 45033} []` (0 errors)**.
  - `audit_friday_tokens data/processed` (frozen paper split, intentionally untouched): cleanly loads manifest and logs known legacy schema issues (`xlam` 1,483 undeclared args, `SWE-smith` 838 undeclared funcs, `ToolMind` 826+228, `tinsel_alpha` 74+13+2).

### Second-Pass Adversarial Audit Fixes Completed (2026-12-29)
- **`optimizers.py` (Critical):** `GrokfastAdamW.state_dict()` / `load_state_dict()` now keys `ema` by positional `(g_idx, p_idx)` instead of CPython `id(p)` so EMA buffers survive cross-process `--resume` (verified against a brand-new model & optimizer instance).
- **`modeling_loop.py` (Critical):** Added **`audio_projector`** and **`codebook_embedding`** to `NON_LM_TOWER_PREFIXES` (verified against all `379` non-LM keys in `models/LFM3-Omni-2B/model.safetensors`, zero `model.language_model.*` keys accidentally matched).
- **`modeling_loop.py` (High):** Mid-sequence `num_loops` guard now compares `loop_caches[t].get_seq_length(loop_attn_idx)` against `base_cache.get_seq_length(loop_attn_idx)` (first attention layer in `[loop_start, loop_end)`), catching stale `T=3 → T=2 → T=3` / `T=2 → T=1 → T=2` caches cleanly without false-triggering on `layer_idx=0` (`conv`).
- **`OpenFriday/friday_bridge/inference_connector.py` (High & Low):** Strips `<session_history>...</session_history>` before checking for a live `User:`/`[USER_UPDATE]` line so turn 2+ voice-only follow-ups never drop raw audio; added `<|startoftext|>` to `_build_chatml_prompt()` (verified `tokenizer.ggml.add_bos_token = 0` in both GGUFs — no double-BOS).
- **`OpenFriday/friday_harness/runtime/live_loop.py` (Medium):** Audio-only steering (`upd_audio is not None`) also sets `unhandled_updates = True` and resets `no_progress_streak = 0`.
- **`dataset.py` (High):** Derives `<tool_response>`/`</tool_response>` token IDs from `self.tokenizer` inside `Lfm3MultimodalCollator` (no hardcoded ID collisions).
- **`audit_friday_tokens.py` (High):** Uses `text.startswith("<|startoftext|><|im_start|>system\n")` and exempts only `("<think>", "<tool_call>")` prose from system prompts — keeping `<tools>`, `<tool_response>`, `<function=`, and `<parameter=` strictly balanced across the entire text.
- **`train.py` (High):** Added `_save_best_checkpoint()` helper so fallback `best_adapter/` save also writes `full_lm_weights.pt` when `freeze_base=False`; tracks `last_epoch`/`last_resume_offset` instead of clobbering `epoch=epochs` on `max_steps` early stop.
- **`build_stage3_shards.py` & `v4_friday_mode_contract.py` (Medium):** Raises `FileNotFoundError` on missing `--inputs`, rejects non-empty `thinking` in Friday Mode v4 records, rejects conflicting `group_id` on duplicate IDs, uses `inspect.signature(builder.build).parameters`, and clamps `max_actions_per_tick` to `[1, 5]`.

### Remaining Non-Code Items (Next Phase)
- **C6 (Data collection):** `data/processed_friday_v3` still has `0` audio rows and `0` delta-frame pairs, and `drag` in Friday Mode is `0` (no real drag screenshots yet; intentionally omitted rather than hallucinated). Collect/add open audio replay & multi-frame GUI data (or rely on SHA-256-frozen towers + `librispeech_clean` gate).
- **Slurm GPU directive check:** Verify removal of `#SBATCH --gres=gpu:1` across `scripts/kabre/slurm/*.slurm` is intentional for the target Kabré partition before submitting (the env-var-before-`sbatch` fix prevents `--export=` comma splitting on `LOOP_STEPS_LIST` / `ONLY`).
- **M4 (Optional polish):** FP32 master weights for loop bridge/LoRA adapters (`src/lfm3_loop/modeling_loop.py`, `adapters.py`) and smoothed multi-depth exit loss (*Closing the Loop*, `arXiv:2610.00673`).
- **L2–L4 (Minor polish):** Grammar `<` / `</` escaping (`OpenFriday/friday_harness/grammars.py`), Docked continuation images (`OpenFriday/friday_harness/runtime/turns.py`), and stale `Jarvis/` doc/config strings (`configs/suite_b*.yaml`, `configs/benchmark_manifest.yaml`, `docs/milestone1_status.md`, `docs/friday_assistant_goals.md`).

---

## End-of-Day Wrap-Up: Procedural v4 Expansion & Final Audits (2026-12-29)

### 1. Pool Expansion, Microbatch/Highlight Fix & Rebuild (`data/processed_v4_procedural/`)
Expanded `_OFFLINE_TOPICS` (`4 → 48`), `_SEARCH_TOPICS` (`4 → 36`), `_MEM_PREFS` (`4 → 36`), `_LOCAL_DOC_TOPICS` (`4 → 32`), `_URLS` (`4 → 20`), `_KEY_COMBOS` (`8 → 14`), `_TYPE_PHRASES` (`8 → 24`), `_OLD_FILES` (`6 → 16`), `_APPS` (`8 → 16`), planner `songs`/`files`/`topics`/`_BARE_PRONOUN_AMBIGUOUS` (`7 → 45`, removed artificial `({i})` suffixes), and Friday Mode steering/abstention/safety pools (`scripts/data/generate_v4_procedural.py`).

Also fixed two Track 2 bugs caught during end-of-day spot-check:
- **Microbatch target filter:** Tightened `input_cands` to strictly match editable text inputs (`search box/bar/field`, `input box/field`, `text box/field`, `address/url/location bar`, `name/description/comment field`) and reject non-input chrome (`navigation/menu/title/status/control bar`, `button`, `icon`, `menu`, `link`). Previously **`91/250` (`36.4%`)** microbatches paired `type_text` with Help menus, title bars, gift icons, or snapshot buttons; now **`bad_mb = 0/62`**.
- **Highlight label trimming:** `_extract_label()` now strips trailing purpose clauses (`to access...`) and trims on word boundaries instead of slicing mid-phrase (e.g. `'minimize the 7-Zip window'` instead of `'minimize the 7-Zip window to the'`).

- **Build:** `5,514` raw → `5,130` exact-dedup → **`5,029` clean** (`4,285` train / `744` val), **`0` drops**, **`0` `tinsel_alpha`**, **`0` fake planner suffixes**, **`0` `<think>` leaks in Friday Mode**, **`0` missing images**, **`bad_sha = []`** (all 6 Parquet SHA-256 checksums verified).
- **Modality / Buckets:** `image_text: 3,062`, `text: 1,967` · `le_1k: 547`, `1k_2k: 1,208`, `2k_4k: 3,274` (`0` `bucket_None`).
- **Token Audit (`audit_friday_tokens.py`):** `{'rows': 5029, 'assistant_turns': 6554, 'calls': 5247} []` (**0 errors**).
- **Category Counts (initial → final):**
  - `knowledge_delegation_abstention`: `8 → 158`
  - `knowledge_delegation_search`: `94 → 309`
  - `docked_plan_v1`: `127 → 266`
  - `friday_mode_v4_spoken_barge_in`: `70 → 214`
  - `docked_core24_ops`: `391 → 427`
  - `docked_core24_contrastive`: `275 → 273`
  - `friday_mode_v4_mechanics`: `320 → 320`
  - `friday_mode_v4_microbatch`: `250 (91 bogus) → 62 (0 bogus)`
  - `friday_mode_v4_highlight`: `600 → 600`
  - `friday_mode_v4_grounding`: `2,400 → 2,400`
- **Intentionally absent (not hallucinated):** `drag` in Friday Mode (`0`), audio rows (`0`), delta-frame pairs (`0`), and Docked `click`/`search` inside procedural track (covered in `processed_friday_v3`).

### 2. Full Cross-Repo Test Verification
- **`friday-loop-train`:** `pytest -q` → **`72 passed, 108 warnings in 39.77s`** (re-ran `test_v4_procedural.py` after Track 2 fix → **`1 passed in 6.62s`**)
- **`OpenFriday`:** `FRIDAY_HEADLESS=1 QT_QPA_PLATFORM=offscreen test_venv/bin/pytest -q tests/ Interface/tests/` → **`414 passed in 36.05s`**
- **`friday-metrics-server`:** `.venv/bin/pytest -q tests/` → **`11 passed, 1 warning in 1.04s`**

### 3. Deeper Contamination & Split-Leakage Audit Results (`18,727` eval refs)

| Dataset | Train / Val | `12-gram` hits | `10-gram` hits | `8-gram` hits | Train/Val Image Overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| `data/processed_v4_procedural` *(pre-microbatch fix)* | 4,455 / 768 | **0** | **0** | `2` (benign `GroundCUA` phrasing) | **0** |
| `data/processed_friday_v3` | 36,646 / 1,141 | **0** | **`12`** *(2 confirmed leaks!)* | `1,290` (`tulu3_sft` abstention: 1,129, `Llama-Nemotron#math`: 53, `GroundCUA`: 41, `tulu-3`: 25, `ToolMind`: 13) | **`177`** |

**Manually inspected `10-gram` / `8-gram` hits:**
- **Confirmed real leaks in `data/processed_friday_v3` (MUST drop before Stage 3 SFT):**
  - `nemotron_math_448` (`nvidia/Llama-Nemotron-Post-Training-Dataset#math`): matches **`MATH500`** verbatim (`"a regular hexagon can be divided into six equilateral triangles"`).
  - `tulu3_sft_ai2-adapt-dev/evol_codealpaca_heval_decontaminated_50518` (`allenai/tulu-3-sft-mixture`): contains **`HumanEval get_positive`** (`"1 2 4 5 6 2 5 6 get positive"`) despite its `"decontaminated"` dataset name.
  - Also review borderline math/tool matches: `nemotron_math_1324`, `nemotron_math_977`, `nemotron_math_1067`, `nemotron_math_1903`, `nemotron_math_337`, `nemotron_math_1425`, `xlam_75`, `hermes_f6734c2b-5d60-4d50-bd0a-3494259bde36` (`nemotron_math_1345`/`1666` matched benign `"0 1 2 3 4 5 6 7 8 9"`).
- **Verified benign in `data/processed_v4_procedural`:** Both `8-gram` hits are generic spatial phrases (`"text at the top left corner of the"`, `"located in the top right corner of the"`).

### 4. Follow-Up Audit Checklist (Contamination & Potential Bugs)
1. **Drop confirmed `10-gram` eval leaks & fix `processed_friday_v3` train/val image overlap (`177`) before combining into `v4` / `Suite B2`:** Switch decontamination default from `12-gram` to `10-gram` (with manual review of generic digit/schema hits), drop `nemotron_math_448` and `evol_codealpaca_heval_decontaminated_50518` (and review the 8 borderline hits), and re-group the combined dataset split by **both** `image_path` (all images in `images_json`) and `group_id` so multiple element clicks from the same screenshot never span train and val.
2. **Fix `v4_procedural` `train/val` prompt repeats (`31` observed pre-rebuild) & EN/ES code-switching:** Remove `:{i}` from `group_id` on recycled template families (`_APPS`, `_MEM_PREFS`, `_LOCAL_DOC_TOPICS`) so identical user prompts stay in the same split; translate `knowledge_delegation_search` / `memory_search` / `local_doc_search` answers/queries when `lang == "es"` (currently Spanish wrapper + English topic/answer).
3. **Persist `group_id` and `mode` columns in Parquet shards (`build_stage3_shards.py`):** Currently both fields are used before export and omitted from the Parquet schema (`has_group_id=False`), which blocks automated post-build group-leakage audits and Option B per-mode filtering.
4. **Spot-check remaining `8-gram` hits in `data/processed_friday_v3`:** Specifically inspect the `53` `Llama-Nemotron#math` and `41` `GroundCUA` hits (plus sample the `1,129` `tool_abstention#tulu3_sft` hits).
5. **Add semantic / image-perceptual decontamination:** Add perceptual hash (dHash / pHash) comparison between training GUI screenshots (`GroundCUA` / `OS-Atlas` / `Mind2Web` / `MiniWoB`) and eval screenshots (`ScreenSpot-v2`, `ScreenSpot-Pro`, `OSWorld-G`), plus normalized/embedding similarity checks for paraphrased math/tool/Spanish prompts.
6. **Known minor code/validator items to audit next:**
   - `prepare_dataset.py`: `_parse_json_or_jsonl` wraps unknown dicts as `[raw]` and warns on corrupt files instead of failing loudly.
   - `v4_friday_mode_contract.py`: Only type/range-checks `x, y, to_x, to_y`; extend validation to `text`, `clicks`, `seconds`, `key`, and `label`.
   - `generate_stage3_trajectories.py`: `--mode teacher` (disabled unless `ALLOW_TEACHER_API=1`) still carries the legacy Pillar 4 prompt.
   - `src/lfm3_loop/train.py`: `steps_per_epoch` does not subtract skipped `n_sup == 0` batches; trainable bridge/LoRA master weights are stored in BF16 instead of FP32 (`M4`).
   - `OpenFriday/friday_harness/runtime/context.py`: `est_tokens` ignores image, delta-image, and audio tokens (`M9`).
   - `OpenFriday/friday_harness/grammars.py` (`L2`) and `runtime/turns.py` (`L3`).
   - Audit `processed_v4_procedural` `knowledge_delegation_search` / `local_doc_search` / `memory_search` snippets for factual accuracy before blending large weights into Stage 3 SFT.
   - Re-check `scripts/kabre/slurm/*.slurm` `#SBATCH --gres=gpu:1` removal on the actual Kabré cluster queue before launching sweeps.

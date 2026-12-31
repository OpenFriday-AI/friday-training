# Friday v1 Cleanup & `data/processed_v1` Audit (2026-12-31)

## Summary

Consolidated fragmented datasets (`processed`, `processed_v2`, `processed_friday_v3`, `processed_v4_procedural`, `quarantine_v2`, `distill`, `modal_bundle`) into **one canonical dataset: `data/processed_v1/`** targeting **Friday v1** (`LiquidAI/LFM3-Omni-2B`). Future data releases increment cleanly with the model (`Friday v1.5`, etc.).

Every legacy experiment config (`train_*.yaml`, `v2_*.yaml`, `suite_b*.yaml`) and Slurm script (`ablation_array.slurm`, `ablation_v2_array.slurm`, `eval_gate_v2.slurm`) was replaced with phase-named equivalents (dropping ambiguous `RQ` numbering).

---

## 1. Borderline `10-gram` Evaluation Leak Inspection

Inspected all 12 flagged IDs against **`18,727` eval reference texts** across both `content` and `thinking`:

### Confirmed Real Leaks — **DROPPED**
1. **`nemotron_math_448`** (`nvidia/Llama-Nemotron-Post-Training-Dataset#math`): verbatim `MATH500` match inside `thinking` (`"a regular hexagon can be divided into six equilateral triangles"`). Previously slipped past `prepare_dataset.py` because `dedup_key_text()` ignored `m.get("thinking")` — **fixed** in `prepare_dataset.py`.
2. **`tulu3_sft_ai2-adapt-dev/evol_codealpaca_heval_decontaminated_50518`** (`allenai/tulu-3-sft-mixture`): OCR-corrupted copy of **HumanEval `get_positive`** (`"1 2 4 5 6 2 5 6 get positive"`).

### False Positives — **KEPT** (Generic Math / Asymptote / Schema Phrases)
- `nemotron_math_337`, `nemotron_math_1425`: Asymptote boilerplate (`label("$A$", A, N); label("$B$", B, SW); ...`) on distinct geometry problems.
- `nemotron_math_1345`, `nemotron_math_1666`: digit lists `0 1 2 3 4 5 6 7 8 9` / `1..10`.
- `xlam_75`: `"can you tell me the weather forecast for new york"` (5-day Celsius vs March 8 2023 query).
- `hermes_f6734c2b-5d60-4d50-bd0a-3494259bde36`: standard `get_current_weather` tool schema text.
- `nemotron_math_1324`, `nemotron_math_977`: `"what is the number of square centimeters in the area"` (square diagonal vs triangle area).
- `nemotron_math_1067`: `"is the area of the base and h is the"` (sphere in pyramid vs cone volume).
- `nemotron_math_1903`: `"the sum of cubes of the first n natural numbers"` (math factors vs Python coding problem).

---

## 2. `data/processed_v1/` Build & Verified Audit Results

Built via `scripts/data/build_processed_v1.py` (with `track` and `group_id` persisted in every Parquet shard).

| Metric | Value |
| --- | ---: |
| General input (`data/processed` legacy) | `38,887` |
| Procedural input (`data/raw/openfriday_procedural.jsonl`) | `5,514` |
| **Final clean rows** | **`41,744`** |
| Train / Val split | **`40,290` / `1,454`** |
| Text / Image+Text / Audio rows | `29,791` / `11,953` / `0` |
| Unique images packed in `data/bundles/images.tar` | **`4,117` (`693.0 MB`, `missing=0`)** |

### Rows by `track`
| Track | Total | Train | Val |
| --- | ---: | ---: | ---: |
| `general` | `36,722` | `35,647` | `1,075` |
| `openfriday_friday_mode` | `3,596` | `3,403` | `193` |
| `openfriday_docked` | `955` | `836` | `119` |
| `knowledge_delegation` | `471` | `404` | `67` |

### ETL Schema Repairs Applied (`scripts/data/prepare_dataset.py` + `build_processed_v1.py`)
- `repaired_tool_json_schema`: **`9,397`** rows (wrapped flat RapidAPI `xlam` params & normalized `"type": "dict"` into valid JSON Schema `{"type": "object", "properties": {...}, "required": [...]}` and re-rendered via `LFM3-Omni-2B` chat template).
- `repaired_swesmith_tools`: **`838`** rows (injected real `bash`, `str_replace_editor`, and `submit` JSON schemas into `TOOLS: []` SWE-smith trajectories and re-rendered; `225` over-8K rows dropped cleanly instead of truncating).

### Rows Dropped by Hygiene & Strict Schema Filter
- `code_output_fence`: `738` (`427` also `py_sympy_boxed`)
- `audit_reject:undeclared argument`: `825` (`ToolMind` / `xlam`)
- `audit_reject:missing required argument`: `233` (`ToolMind` / `xlam`)
- `over_max_length_after_repair`: `229` (mostly `SWE-smith` after adding real `<tools>` schemas)
- `excluded_source_tinsel_alpha`: `104`
- `legacy_retired_tool_call`: `13` (`check_documentation`, `quick_answer`, `create_spreadsheet`, `lookup_tutorial`, `update_spreadsheet`)
- `audit_reject:unbalanced <tool_call>`: `8`
- `audit_reject:tool observation boundary`: `7` (`interstellarninja`, `10/10` dropped)
- `audit_reject:unbalanced <tools>`: `5`
- `truly_empty_assistant`: `5`
- `audit_reject:tool instructions without schemas`: `3`
- `content_think_tag`: `3` (`2` also `rendered_think_mismatch`)
- `audit_reject:legacy tag`: `2`
- `verified_10gram_eval_leak`: `2`
- `audit_reject:undeclared function`: `1`, `audit_reject:unbalanced <tool_response>`: `1`

### Independent Post-Build Verification (All Zero-Defect)
- **`audit_friday_tokens data/processed_v1`:** **`{'rows': 41744, 'assistant_turns': 121050, 'calls': 48332} []` (`0` errors across 100% of rows)**
- `train_val_image_overlap = 0` *(was `177`)*
- `train_val_group_id_overlap = 0`
- `train_val_procedural_prompt_overlap = 0` *(was `31`)*
- `decontam_12gram_hits_dropped = 0` (checked across both `content` + `thinking`)
- `bad_leak = 0`, `bad_tinsel = 0`, `bad_legacy = 0`, `bad_fence = 0`, `bad_empty = 0`
- `missing_imgs = 0`

### Shard Checksums (`data/processed_v1/dataset_report.json`)
| Shard | Rows | Avg Tokens | SHA-256 |
| --- | ---: | ---: | --- |
| `val/val.parquet` | `1,454` | `1,947.4` | `5928a27de4faaf31b473610de6171e8324da2e3cefd18f9884779a6ad410abc9` |
| `train/bucket_le_1k.parquet` | `14,850` | `608.0` | `2b00277fae1b8038e6045fbc710e17449040e603191721261219c7203c52cb5a` |
| `train/bucket_1k_2k.parquet` | `12,063` | `1,421.9` | `f374ad5fdd134b0d1c2c8ec381d032c375438bdc582f6469e85fc8fff610d18d` |
| `train/bucket_2k_4k.parquet` | `9,346` | `2,626.4` | `e1e3d43d9ee962aa6a316a33780eca322c3a96a40161a8e6a997cea0ba477c7f` |
| `train/bucket_4k_8k.parquet` | `4,031` | `6,599.1` | `e87bfb4c3b71ebe0c17331c3b16614ca4d28d4317747d65841c922250ba96a5f` |

---

## 3. Repository & Naming Standardization

- **Configs (`configs/`):** `phase1_control_t1_lora_r32.yaml`, `phase1_0lora_gated.yaml`, `phase1_0lora_loopres.yaml`, `phase1_loop_lora_gated.yaml`, `phase1_shared_loop_lora_gated.yaml`, `phase2_knowledge_heavy.yaml`, `phase2_delegation_first.yaml`.
- **Compute guides:** [running_on_kabre.md](running_on_kabre.md) (**primary**) and [running_on_modal.md](running_on_modal.md) (backup; `scripts/modal/modal_train.py` restored from `34b0702^`).
- **Kabré Slurm scripts:** `phase1_array.slurm`, `phase1_eval_gate.slurm`, updated `_common.sh` / `train.slurm` / `smoke.slurm` / `sync.sh` / `setup.sh`.
- **Teacher template:** Moved `build_friday_distill_tasks.py` and `run_friday_distill.py` to `scripts/teacher/` (inactive; excluded from `processed_v1`).
- **Benchmarks:** Renamed `data/benchmarks/jarvis/` → `data/benchmarks/openfriday/`.
- **Preserved pilot artifacts:** `runs/train_0lora_glm_damp_adamw/` (now includes `data_processed_report.json` from job `659842`), `eval_runs/0lora_glm_damp_t{1,2,3}/`, and `eval_runs/baseline_bf16/`.
- **Retired/isolated to XDG Trash (`~/.local/share/Trash/files/friday_cleanup_2026_12_31/`):** `data/processed`, `data/processed_v2`, `data/quarantine_v2`, `data/processed_friday_v3`, `data/processed_v4_procedural`, `data/distill`, `data/modal_bundle`, `data/raw/v4_procedural.jsonl`, `eval_runs/tinsel_alpha_*`, `eval_runs/smoke_*`.

### Known Remaining Data Gaps (Intentional, Not Hallucinated)
- **Audio rows:** `0` (rely on SHA-256-frozen audio towers + `librispeech_clean` regression parity gate `>= 0.955`).
- **Friday Mode `drag` / multi-frame delta pairs:** `0` (no real screenshots yet).

---

## 4. Second-Pass Deep Audit & Remediation (2026-12-31)

A follow-up byte-level audit uncovered 9 real defects missed by the first pass — all fixed at the root cause in `prepare_dataset.py`, `audit_friday_tokens.py`, and `build_processed_v1.py`, then rebuilt cleanly into `data/processed_v1/` (previous snapshot moved to `~/.local/share/Trash/files/processed_v1_pre_deep_audit_2026_12_31/`).

### Defects Found & Fixed
| Defect | Before | After | Root-Cause Fix |
| --- | ---: | ---: | --- |
| Corrupted `yoonholee/terminalbench-trajectories` rows (0 tool defs/calls, 565/566 orphan `role=tool`, 529 dup `tbench_` IDs, 433 mid-dialogue `system`, 3 `\x00` bytes, `$31` placeholders) | `566` rows (`529` dup IDs) | **`0`** | Excluded in `build_processed_v1.py`; fixed empty `trial_id` fallback in `prepare_dataset.py` |
| `aguvis` split `('assistant'[thought], 'assistant'[action])` turns | `2,620` pairs | **`0`** | Merged thought into `<think>...</think>` on single canonical assistant turn and re-rendered |
| Invalid JSON Schema types inside `properties` (`ToolMind`: `float`, `int`, `dict`, `any`) + bogus Hermes `enum: [None]` | `20,071` bad types, `173` bogus enums | **`0`** | Made `normalize_parameters_schema()` recursive (`_normalize_schema_node`) and re-rendered `4,423` rows |
| Upstream arg type/enum mismatches, `required_not_in_properties`, conflicting duplicate tool names | `237` / `9` / `2` / `7` | **`0`** | Enforced recursively in `audit_friday_tokens.check_row()` and dropped failing rows |
| Retired legacy tools inside `<tools>` definitions (`tool_abstention`) | `36` rows | **`0`** | Blocked `LEGACY_RETIRED_TOOLS` in definitions as well as calls |
| Exact redundant duplicate rows (`messages+images+tools`) | `13` rows | **`0`** | Added global exact dedup by `(dedup_key_text, tools_json)` (keeps contrastive `tool_abstention` vs `tulu3` pairs) |
| Train/val leakage (ASCII-only prompt regex missed CJK/Cyrillic; duplicate image bytes under different paths) | `196` prompt / `34` exact / `5` img SHA-256 | **`0 / 0 / 0`** | Unicode-aware `_norm_prompt()` (`\w+` + `casefold()`), `dedup_key` SHA-256, and `img_sha256` bound in Union-Find |
| Vision token count drift vs `Lfm3VlImageProcessor.smart_resize` (`factor=32`) | `2,732` drifted (>64 tok) | **`0`** (`0` tok diff) | Fixed `estimate_lfm3_vision_tokens()` to mirror `smart_resize` and subtract replaced `<|image|>` placeholders (`9,333` rows resynced) |

### Final Verified `data/processed_v1/` State
- **Total rows:** **`40,874`** (`39,456` train / `1,418` val; `28,921` text / `11,953` image_text; `0` audio)
- **By track:** `general=35,852` (`34,752/1,100`), `openfriday_friday_mode=3,596` (`3,458/138`), `openfriday_docked=955` (`836/119`), `knowledge_delegation=471` (`410/61`)
- **`audit_friday_tokens data/processed_v1`:** **`{'rows': 40874, 'assistant_turns': 100277, 'calls': 47711} []` (`0` errors)**
- **Independent `deep_audit.py`:** **`0` per-row issues**, `0` duplicate IDs, `0` nulls, `0` template round-trip mismatches, `0` loss-mask span mismatches, `0` foreign template tokens, `0` train/val overlaps (group/path/SHA-256/prompt/dedup_key), `0` benchmark image SHA-256 leaks (`5,850` images), `0` 12-gram hits, `0` exact short-prompt/OpenFriday/sealed leaks
- **Images bundle (`data/bundles/images.tar`):** `4,117` unique images (`693.0 MB`, `missing=0`, `extra=0`)
- **`pytest -q`:** **`83 passed, 3 skipped`**

### Final Shard Checksums (`data/processed_v1/dataset_report.json`)
| Shard | Rows | Avg Tokens | SHA-256 |
| --- | ---: | ---: | --- |
| `val/val.parquet` | `1,418` | `2,000.1` | `9fd5fc93c59493a625b8a833cd57909be992a3f10b93eeb5a9e5435f81f9655f` |
| `train/bucket_le_1k.parquet` | `14,506` | `608.0` | `cd848a2432d420477143b813c64e376170f2c3795c1e4583ecbab9b52169b320` |
| `train/bucket_1k_2k.parquet` | `12,019` | `1,409.3` | `3cc230c79ce5f307ebf03d7adc38227f574a44e0af7fa7eb7054960ed2cc554d` |
| `train/bucket_2k_4k.parquet` | `9,185` | `2,585.5` | `13d08c0f40af21430c5ee5b1d8b1a319ed7c2e6494547cf1ae789f5be235d4a1` |
| `train/bucket_4k_8k.parquet` | `3,746` | `6,611.0` | `d5501caaddb472c33db771c3facfc057fcf08dabf7088b832befb5a0879e5684` |

---

## 5. Third-Pass LFM3-Omni Schema Verification & Remediation (2026-12-31)

An independent full-dataset check against `LFM3-Omni-2B`'s `chat_template.jinja`, `Lfm3OmniProcessor`, and live `OpenFriday` v4 contracts uncovered **1,225 non-canonical rows** missed by the previous auditor, plus one stale provenance path in `train.py`. All fixed at the root cause and rebuilt into `data/processed_v1/` (previous snapshot moved to `~/.local/share/Trash/files/processed_v1_pre_swesmith_fix_2026_12_31/`).

### Defects Found & Fixed
| Defect | Before | After | Root-Cause Fix |
| --- | ---: | ---: | --- |
| Legacy OpenHands `SWE-bench/SWE-smith-trajectories` rows (`tools=[]`, `BEGIN FUNCTION #1` prose, `7,634` bare `<function=...>` turns with no `<tool_call>`, `6,414` `role="user"` observations) | `1,220` rows (`26.5%` of `4k_8k`) | **`0`** (`1,220/1,220` converted) | Added `_convert_legacy_swesmith_row()` in `scripts/data/build_processed_v1.py` converting to canonical `<tools>`, structured `tool_calls`, and `role="tool"` `<tool_response>` (all 194 non-`OBSERVATION:` turns verified as silent-success tool outputs) |
| `Nanbeige/ToolMind` rows leaking `<tools>...</tools>` (`5` in `assistant.content` incl. fake tool calls/schema dumps, `12` prose quotes in `assistant.thinking`) | `17` rows | **`0`** | Hardened `scripts/data/audit_friday_tokens.py` to reject structural tags inside `assistant.content`, outside `<tool_call>...</tool_call>`, and `BEGIN FUNCTION #` / `<function=` when `tools=[]` |
| Stale provenance path in `src/lfm3_loop/train.py` (`data/processed/dataset_report.json`) | Stale | Fixed | Derived `dataset_report.json` from `cfg["data"]["train_shards"][0]` with `data/processed_v1/dataset_report.json` fallback |

### Final Verified `data/processed_v1/` State
- **Total rows:** **`40,857`** (`39,439` train / `1,418` val; `28,904` text / `11,953` image_text; `0` audio)
- **By track:** `general=35,835` (`34,759/1,076`), `openfriday_friday_mode=3,596` (`3,428/168`), `openfriday_docked=955` (`838/117`), `knowledge_delegation=471` (`414/57`)
- **`audit_friday_tokens data/processed_v1`:** **`{'rows': 40857, 'assistant_turns': 100198, 'calls': 55299} []` (`0` errors; `+7,588` net structured calls)**
- **Independent LFM3-Omni verifier:** **`0` issues** — `0` `chat_template.jinja` round-trip mismatches, `0` foreign/unexpected added tokens, `0` label-mask errors, `0` supervised vision tokens, `11,953/11,953` exact `Lfm3VlImageProcessor` token counts (`0` mismatches), `62/62` live `Lfm3OmniProcessor(...)` calls OK (`0` len diffs), `4,117/4,117` valid images (`images.tar`: `0` missing / `0` extra), `0` bucket mismatches, byte-exact live `OpenFriday` v4 parity (`friday_mode` `65af28b73105`, `docked`/KD `13f90d03ed45` + 1 MCP row).
- **`pytest -q`:** **`83 passed, 3 skipped`**

### Final Shard Checksums (`data/processed_v1/dataset_report.json`)
| Shard | Rows | Avg Tokens | SHA-256 |
| --- | ---: | ---: | --- |
| `val/val.parquet` | `1,418` | `1,912.3` | `f51d08a62e3c220d8addad6a79f446312435ec856451c0d6152199e06bd650bb` |
| `train/bucket_le_1k.parquet` | `14,621` | `609.2` | `d4352d5be79b5eba7d53194bc68e911bb2b34b5fabe694cc66d20ae8c94d228f` |
| `train/bucket_1k_2k.parquet` | `11,936` | `1,405.9` | `7d034b83c91f7cf338c1210f24646f0883b3f80a646461f43d73ddc5a71e2b1c` |
| `train/bucket_2k_4k.parquet` | `9,123` | `2,584.7` | `5bf8ba4ec6178dd14b06a1c7e406a0fd2e2b433b2709e1318f0ac0a3a841af6f` |
| `train/bucket_4k_8k.parquet` | `3,759` | `6,479.2` | `2c1a53ff54a035d917d64a3fcfe18a16803e66a6a423297cabb15525012b62a4` |

*Known non-blocking notes:* Stock `LFM3-Omni-2B` is non-reasoning (`<think></think>` empty); Friday intentionally mixes non-empty `<think>` on `general`/`openfriday_docked`/`knowledge_delegation` (`openfriday_friday_mode` stays 100% empty). `1,699` string tool args parse as JSON under LFM3's naive README `json.loads()` parser (use schema-aware parsing). `Lite-Coder/LiteCoder-SFT-Terminal-preview` (`940` rows) uses plain ChatML JSON-object shell actions (`tools=[]`). `10` `SWE-smith` `<tool_response>` turns contain harmless `pip` spinner `\x08` bytes.

---

## 6. Fourth-Pass Adversarial Audit & 3-Round Subagent Sign-Off (2026-12-31)

Following an automated adversarial audit and 3 rounds of independent subagent review, all remaining structural, content, leakage, and split defects were fixed at the root cause, rebuilt into `data/processed_v1/`, and signed off with **`VERDICT: 100% CLEAN`**.

### Additional Defects Found & Fixed
| Defect | Fixed | Root-Cause Fix |
| --- | ---: | --- |
| Leaked Hermes JSON calls in `Nanbeige/ToolMind` `assistant.content` (`159` turns incl. `5` `<function-call>`/`<function_call>` XML) & nested JSON Schema violations (`54` issues / `13` rows) | `122` rows dropped | Added recursive `_validate_arg_schema()`, `VARIANT_TOOL_TAG_RE`, and `HERMES_JSON_CALL_RE` in `scripts/data/audit_friday_tokens.py` |
| Redundant `OBSERVATION:\n` prefix on older `SWE-smith` `role="tool"` turns | `596` rows (`3,198` turns) | Normalized in `scripts/data/build_processed_v1.py` |
| Union-Find cluster percolation (`3,572` OS-Atlas rows merged via short generic GUI prompts like `"click on settings"`) | Max cluster `3,572 → 73` | Bound prompt keys only on text-only rows (`not imgs`) in `build_processed_v1.py` |
| Contradictory Hermes JSON `<tool_call>` system prompt in `NousResearch/hermes-function-calling-v1` | `908/908` repaired | Rewritten & re-rendered in `build_processed_v1.py`; guarded by `HERMES_SYS_CONTRADICTION_RE` |
| `Nanbeige/ToolMind` Hermes JSON drafts in `<think>` (`188`), `toolmind_1223` degenerate `'0'` loop (`1`), `toolmind_366` DeepSeek `<｜begin▁of▁sentence｜>` (`1`), OpenAI identity leaks (`6`) | `196` rows dropped | Enforced in `audit_friday_tokens.py` (`thinking` + `content` checks, `DEGENERATE_CHAR_RUN_RE`, `FOREIGN_SPECIAL_TOKEN_RE`, `DEVELOPER_IDENTITY_LEAK_RE`) |
| `v4_rewrapped_highlight` / `v4_rewrapped_microbatch` `"on:"` colon stripping & missing punctuation (`190` + `9`) + 3 bare `label="on:"` empty-target rows | `199` repaired, `3` dropped | Fixed `_extract_label()` + microbatch joining in `generate_v4_procedural.py`, repaired in `build_processed_v1.py`, rejected degenerate labels/prompts in `audit_friday_tokens.py` |
| `SWE-smith` train/val PR/instance leakage (`2` PRs) | `1,833/1,833` grouped | Grouped by `swesmith_pr:<stem>` in `build_processed_v1.py` (`0` PR overlap) |
| `audit_friday_tokens.py` shard `"content"`-key check (kept unit-test stub compatibility in `check_row()`) | Fixed | Strictly required `"content"` on every message inside `audit()` |

### Final Verified `data/processed_v1/` State (`VERDICT: 100% CLEAN`)
- **Total rows:** **`40,536`** (`39,130` train / `1,406` val; `28,586` text / `11,950` image_text; `0` audio)
- **`audit_friday_tokens.py data/processed_v1`:** **`{'rows': 40536, 'assistant_turns': 98320, 'calls': 54148} []` (`0` errors)**
- **Independent subagent Round 3:** **`VERDICT: 100% CLEAN`** — `0` shard/report/hash/null errors, `0` `chat_template.jinja` round-trip mismatches, `0` token_count/bucket mismatches, `0` label-mask/supervised-vision errors, `0` train/val overlaps (ID, `group_id`, `image_path`, `image_sha256`, `dedup_key`, text-only prompt, `SWE-smith` PR stem), `0` 12-gram benchmark leaks, `images.tar` `4,117` files (`0` missing / `0` size mismatch), exact live `OpenFriday` v4 parity (`FM=3,593/3,593`, `DK=688/689` + `1` MCP, `KG=471/471`, `PLAN=266/266`).
- **`pytest -q`:** **`83 passed, 3 skipped`**

### Final Shard Checksums (`data/processed_v1/dataset_report.json`)
| Shard | Rows | Avg Tokens | SHA-256 |
| --- | ---: | ---: | --- |
| `val/val.parquet` | `1,406` | `1,774.1` | `62e32bac066c790ff967f6ae0324b64e08f21da22a2ded80201a07b8b12144bb` |
| `train/bucket_le_1k.parquet` | `14,653` | `607.8` | `d9d72ca7b4cc304681c39ab08cea301e45c7155c5d72767cab9a98aa3c2a0460` |
| `train/bucket_1k_2k.parquet` | `11,804` | `1,406.2` | `c37374604b4c7c4b667655d762d7d4e69a15401ab6812a21df1f7f6206c1aff2` |
| `train/bucket_2k_4k.parquet` | `9,019` | `2,579.2` | `969c2c3bcf5e25d96bcbdbf74ffacf61aaed3011ebde419be100f48f3e776536` |
| `train/bucket_4k_8k.parquet` | `3,654` | `6,513.0` | `72694a89ba2f9a9e6a86b40cb7d7ec645f4bd2f6c651b285a1a935227ef5a033` |

*Documented intentional tradeoffs (non-defects):* `aguvis-stage2` (`2,620` rows, `pyautogui` `[0,1]` float actions), `LiteCoder` (`940` rows, raw JSON shell actions), `ToolMind` tool names with spaces/punctuation, `0` multi-frame delta rows, `534` text-only Friday Mode rows, small `docked_mcp` (`1`) / `docked_contrastive_search` (`110/1`) counts, and `741` intentional `tulu3_sft` vs `tool_abstention` contrastive pairs (`cross_split=0`).

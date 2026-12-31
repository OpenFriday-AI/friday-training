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

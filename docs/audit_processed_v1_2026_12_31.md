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
| **Final clean rows** | **`43,058`** |
| Train / Val split | **`41,579` / `1,479`** |
| Text / Image+Text / Audio rows | `31,105` / `11,953` / `0` |
| Unique images packed in `data/bundles/images.tar` | **`4,117` (`693.0 MB`, `missing=0`)** |

### Rows by `track`
| Track | Total | Train | Val |
| --- | ---: | ---: | ---: |
| `general` | `38,036` | `36,900` | `1,136` |
| `openfriday_friday_mode` | `3,596` | `3,426` | `170` |
| `openfriday_docked` | `955` | `839` | `116` |
| `knowledge_delegation` | `471` | `414` | `57` |

### Rows Dropped by Hygiene Filter
- `code_output_fence`: `738` (`427` also `py_sympy_boxed`)
- `excluded_source_tinsel_alpha`: `104`
- `legacy_retired_tool_call`: `13` (`check_documentation`, `quick_answer`, `create_spreadsheet`, `lookup_tutorial`, `update_spreadsheet`)
- `truly_empty_assistant`: `5`
- `content_think_tag`: `3` (`2` also `rendered_think_mismatch`)
- `verified_10gram_eval_leak`: `2`

### Independent Post-Build Verification (All Zero-Defect)
- `train_val_image_overlap = 0` *(was `177`)*
- `train_val_group_id_overlap = 0`
- `train_val_procedural_prompt_overlap = 0` *(was `31`)*
- `decontam_12gram_hits_dropped = 0` (checked across both `content` + `thinking`)
- `bad_leak = 0`, `bad_tinsel = 0`, `bad_legacy = 0`, `bad_fence = 0`, `bad_empty = 0`
- `procedural_token_audit_errors = 0`
- `missing_imgs = 0`

### Shard Checksums (`data/processed_v1/dataset_report.json`)
| Shard | Rows | Avg Tokens | SHA-256 |
| --- | ---: | ---: | --- |
| `val/val.parquet` | `1,479` | `1,924.5` | `9187677fd6338cf2ceb6460b9f2e798366755cc56970057c3959e9dcda46a7fa` |
| `train/bucket_le_1k.parquet` | `14,917` | `605.8` | `23aec86f7574047d88754523b582ff70945389ecf88dcf84e1de40714f71a10f` |
| `train/bucket_1k_2k.parquet` | `12,311` | `1,424.5` | `37738c7996099316e94b905d164f78c28b2c8d20c9c2f85e8876f53bf78c2ef0` |
| `train/bucket_2k_4k.parquet` | `9,847` | `2,637.6` | `1855c35a4c59e13a9b2777aecfa7154c73bf20de9487400630704a7d37b22ab7` |
| `train/bucket_4k_8k.parquet` | `4,504` | `6,594.6` | `86888ffa4da989351bb795f92b59918852bf7f572d3a0ef316e2448d796a8011` |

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

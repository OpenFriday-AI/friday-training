> [!NOTE]
> **Historical snapshot — superseded by** [`../audit_processed_v1_2026_12_31.md`](../audit_processed_v1_2026_12_31.md) and [`../../README.md`](../../README.md). Retained for audit trail only.

# Loop Data Quarantine (`data/processed_v2`, 2026-12-30)

## Why This Exists

The Kabré depth-scaling audit of `train_0lora_glm_damp_adamw` (job `659842`, `LFM3-Omni-2B`, `0-LoRA` `glm_damp` bridge trained on `data/processed/`) showed a textbook **`ΔNLL` vs. downstream accuracy disconnect**:

- `val/nll` dropped sharply (`0.908 → 0.697`), while **`13 / 14` valid benchmarks regressed** at `T=2/3`.
- On **`gsm8k`**, accuracy collapsed **`0.7885 → 0.5679` (`-22.1%`)** because looping triggered **fake Python/SymPy ```` ```output ```` blocks**:
  - `T=1`: `0 / 1,319` fake ```` ```output ```` blocks (`78.8%` acc)
  - `T=2`: **`803 / 1,319`** fake ```` ```output ```` blocks (`48.8%` acc; even plain-CoT rows dropped to `69.2%`)
  - `T=3`: **`860 / 1,319`** fake ```` ```output ```` blocks (`50.3%` acc)
- On **`math500`**, `100 / 500` (`T=2`) and `129 / 500` (`T=3`) outputs emitted fake ```` ```output ```` blocks (`0.5180 → 0.4500`, `-6.8%`).

Auditing `data/processed/` revealed the exact source: **Tool-Integrated Reasoning (`numinamath_tir_math_decontaminated`)** inside `allenai/tulu-3-sft-mixture` (and the `option_b/tool_abstention#tulu3_sft` subset). Out of **`743`** Tulu-3 `\boxed{}` math rows, **`734` (`98.8%`)** taught the model to write Python/SymPy code followed by a simulated ```` ```output ```` block — even though **no Python sandbox exists at eval time**.

`data/processed/` is kept **untouched** for reproducibility of `train_0lora_glm_damp_adamw`. All cleaned shards live in `data/processed_v2/`, and every dropped row is preserved in `data/quarantine_v2/`.

---

## Quarantine Rules (`scripts/data/quarantine_loop_data.py`)

| Rule Tag | What It Catches | Hits in `data/processed` |
|---|---|---:|
| `code_output_fence` | Assistant content contains ```` ```output ```` | `738` |
| `py_sympy_boxed` | Assistant content combines ```` ```python ````, SymPy, and `\boxed{}` | `427` *(subset of above)* |
| `exec_result_fence` | Assistant content contains ```` ```result ```` / ```` ```stdout ```` / ```` ```console ```` / ```` ```shell-output ```` | `0` |
| `truly_empty_assistant` | Assistant has empty text **and** no `tool_calls` *(tool-call-only rows are kept)* | `5` |
| `content_think_tag` | Literal `<think>` or `</think>` embedded in assistant `content` (outside structured `thinking` field) | `3` |
| `rendered_think_mismatch` | Imbalanced `<think>` vs. `</think>` counts in `rendered_text` | `2` *(subset of above)* |

### Dropped Rows by Source (`746` total, `1.92%`)

| Source | Category | Dropped Rows | Reason Tags |
|---|---|---:|---|
| `allenai/tulu-3-sft-mixture` | `assistant_replay` | `607` | `602` `code_output_fence` (`358` also `py_sympy_boxed`), `5` `truly_empty_assistant` |
| `option_b/tool_abstention#tulu3_sft` | `tool_calling` | `136` | `136` `code_output_fence` (`69` also `py_sympy_boxed`) |
| `yoonholee/terminalbench-trajectories` | `terminal_coding` | `1` | `content_think_tag`, `rendered_think_mismatch` |
| `Nanbeige/ToolMind` | `tool_calling` | `1` | `content_think_tag`, `rendered_think_mismatch` |
| `friday_harness/tinsel_alpha` | `tool_calling` | `1` | `content_think_tag` |

---

## Output Shards & Checksums (`data/processed_v2/`)

| Shard | Input Rows | Kept Rows | Dropped | Avg Tokens | SHA-256 |
|---|---:|---:|---:|---:|---|
| `train/bucket_le_1k.parquet` | `15,176` | `14,554` | `622` | `604.9` | `1a0abe984d8aa6207a4e94211448d0de791b81e1345bd31ead65afbee98640d7` |
| `train/bucket_1k_2k.parquet` | `11,280` | `11,187` | `93` | `1,389.3` | `3c627254a247fa43a189125e9d0c362a603d55e1162050a5844fe2c161b297eb` |
| `train/bucket_2k_4k.parquet` | `6,751` | `6,742` | `9` | `2,550.4` | `bde66645f079c5005c135671ef6f0eab7f489ee2bdedcc76c732b2975da8d7a0` |
| `train/bucket_4k_8k.parquet` | `4,514` | `4,513` | `1` | `6,599.1` | `7189083507b97626ce60345779082bff2fd0cc58b209b11de2433084ca916da1` |
| `val/val.parquet` | `1,166` | `1,145` | `21` | `1,907.6` | `915da4d3bfd17b84e513e8b5ea3d6653a7f9e89ea79a2953809e28cfc3e22552` |
| **Total** | **`38,887`** | **`38,141`** | **`746`** | — | *(see `data/processed_v2/dataset_report.json`)* |

- Post-quarantine re-scan (`--dry-run` on `data/processed_v2`): **`0` rows flagged (`0.0%`)**.
- Dropped rows saved to: `data/quarantine_v2/quarantined.parquet` (with `quarantine_reasons`, `source_shard`, `split`).
- Structured report: `data/quarantine_v2/quarantine_report.json`.

### Other Dataset Directories Audited (2026-12-30)

- **`data/processed_friday_v3/` (`37,787` rows):** Contains the **exact same `738` `code_output_fence` + `5` `truly_empty_assistant` rows** from `tulu-3-sft-mixture` / `option_b/tool_abstention#tulu3_sft` (plus the separate 10-gram leaks & 177 image overlaps already tracked in `docs/pre_sft_audit_2026_12_29.md`). Run `quarantine_loop_data.py` on it before any Stage 3 SFT.
- **`data/processed_v4_procedural/` (`5,029` rows):** **`0` `code_output_fence`**, **`0` `py_sympy_boxed`**, **`0` `truly_empty_assistant`**, **`0` `content_think_tag`**, **`0` `tinsel_alpha`**. (The `rendered_text` `<think>` count difference there is purely an example mention inside the Friday Mode system prompt — assistant turns are clean `<think></think><tool_call>...`.)

---

## Companion Eval Harness Fixes Landed Alongside This Quarantine

1. `evals/serve_lfm3_loop.py`: added `split_thinking()` so `<think>...</think>` reasoning goes into `"reasoning"` instead of polluting `"content"`.
2. `evals/run_benchmarks.py`:
   - `ffmpeg`-free audio decoding via `soundfile` + stdlib `wave` (`librispeech_clean` had 200/200 `FileNotFoundError: 'ffmpeg'` on `nukwa-04.cnca`).
   - `parse_xy_coord()` recovers malformed `<parameter=x>48, 85</parameter>` / 4-number bbox XML grounding outputs.
   - `extract_mc_letter()` strips `</think>` and no longer matches lowercase English `"a"` / `"I"`.
   - `score_bbh_answer()` strips `</think>` and uses word-boundary matching (stops `"no"` matching `"not"`).
   - `count_unresolved_errors()` writes `"errors"` into `summary.json` and warns loudly on stderr.
3. `scripts/kabre/setup.sh`: added `"soundfile>=0.12.0"` + import check.
4. `scripts/kabre/slurm/eval.slurm`: added non-fatal `module load ffmpeg 2>/dev/null || true` fallback.

---

## Reproducing & Syncing to Kabré

```bash
# Re-run quarantine (idempotent, never modifies input dir)
.venv/bin/python scripts/data/quarantine_loop_data.py \
  --input-dir data/processed \
  --output-dir data/processed_v2 \
  --quarantine-dir data/quarantine_v2

# Also clean data/processed_friday_v3 before Stage 3 SFT (optional)
.venv/bin/python scripts/data/quarantine_loop_data.py \
  --input-dir data/processed_friday_v3 \
  --output-dir data/processed_friday_v3_clean \
  --quarantine-dir data/quarantine_friday_v3

# Sync code + clean data/processed_v2 to Kabré
bash scripts/kabre/sync.sh push-code
bash scripts/kabre/sync.sh push-data-v2
```

When launching the next RQ1/RQ2/RQ3 loop ablations (`train_loop_lora_gated.yaml`, `train_0lora_loopres.yaml`, `train_0lora_gated.yaml`, and the `T=1` LoRA control), point `data.train_shards` / `data.val_shards` at `data/processed_v2/...` and gate checkpoints on **downstream Tier-1 accuracy vs. direct `T=1` parity** (plus `gate_mean > 0.05`) — never on `val/nll` alone.

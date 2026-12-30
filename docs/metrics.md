# Metrics & KPI Evaluation Guide

[`evals/summarize_metrics.py`](../evals/summarize_metrics.py) is the primary KPI aggregator for tracking whether a model checkpoint, loop adapter, or quantization change is actually improving on OpenFriday tasks. It was migrated from `OpenFriday/scripts/summarize_metrics.py` so training and evaluation live together.

It recursively scans one or more directories for `metrics.json` files emitted by OpenFriday's `RunLedger` (`friday_harness/ledger.py`), groups runs by `(model_id, adapter_id, loop_depth, quantization)`, and outputs a side-by-side Markdown comparison table or machine-readable JSON.

---

## Quick Usage

```bash
# Default scan: OS-native OpenFriday RunLedger runs/ dir + ./eval_runs
python3 evals/summarize_metrics.py

# Explicit run directories (e.g. comparing two checkpoints or legacy runs)
python3 evals/summarize_metrics.py --runs-dir eval_runs/baseline_bf16 eval_runs/loop_t2

# Pre-XDG legacy runs from older OpenFriday versions
python3 evals/summarize_metrics.py --runs-dir ~/.friday/runs

# Machine-readable JSON (includes tool_errors, tool_retries, schema_parse_errors)
python3 evals/summarize_metrics.py --runs-dir eval_runs --json
```

### Default Run Directories

When `--runs-dir` is omitted, `default_runs_dirs()` scans:
- **Linux:** `$XDG_STATE_HOME/friday/runs` (default `~/.local/state/friday/runs`)
- **macOS:** `~/Library/Application Support/OpenFriday/state/runs` (falls back to `~/.local/state/friday/runs` if only the legacy dir exists)
- **Windows:** `%LOCALAPPDATA%\OpenFriday\state\runs`
- **Local repo:** `./eval_runs`

---

## Tracked KPIs & Table Columns

| Column | Source Field | Meaning & Why It Matters |
| :--- | :--- | :--- |
| `Model` / `Adapter` / `Depth` / `Quant` | `provenance.*` | Grouping key for apples-to-apples comparisons (`T=1` vs `T=2` vs `T=3`, `BF16` vs `Q4_K_M`, base vs adapter). |
| `Runs` | `completed / total` | Fraction of runs marked completed in the group. |
| `Overall %` | `task.completed` | Primary end-to-end completion rate. |
| `CU %` / `Coding %` / `Other %` | `task.category` | Per-track completion rates (`computer_use`, `coding`, `other`). Prevents gains in one track from hiding regressions in another. |
| `In (med/p90)` | `tokens.input` | Input prompt tokens on **completed runs only** (median / p90). |
| `Cache (med/p90)` | `tokens.cache` | KV-cache / prefix-reused tokens on **completed runs only**. |
| `Reason (med/p90)` | `tokens.reasoning` | **Thinking / reasoning tokens** on completed runs. Key metric for checking whether recurrent depth (`T ≥ 2`) reduces overthinking on hard tasks. |
| `Out (med/p90)` | `tokens.output` | Output tokens on completed runs. |
| `Total (med/p90)` | `tokens.total` | Total token budget per completed run. |
| `Tools (CU/Code/Other)` | `tools.*` | Cumulative tool calls split by `computer_use`, `coding_terminal`, and `other_tools`. |
| `Med Lat (s)` | `task.wall_clock_sec` | Median end-to-end wall-clock latency across all runs in the group. |
| `Med tok/s` | `tokens.tokens_per_sec` | Median decode throughput (falls back to `tokens.output / task.wall_clock_sec` when `tokens_per_sec` is absent). |
| `Failures` | `task.failure_reason` | Counted failure breakdown on incomplete runs (e.g. `timeout:2, tool_error:1`). |

> **JSON-only counters:** In `--json` mode, each group's `tools` object also reports `tool_errors`, `tool_retries`, and `schema_parse_errors`. Always check these when evaluating tool-calling adapters—an adapter can keep completion flat while eliminating malformed XML/JSON calls.

---

## Expected `metrics.json` Schema

Matches the record written atomically by `OpenFriday/friday_harness/ledger.py` and `friday_harness/metrics.py`:

```json
{
  "provenance": {
    "model_id": "LFM3-Omni-2B",
    "adapter_id": "base",
    "loop_depth": 1,
    "quantization": "Q4_K_M",
    "loop_cd": false,
    "prompt_hash": "..."
  },
  "task": {
    "run_id": "...",
    "category": "computer_use",
    "completed": true,
    "verified_pass": true,
    "failure_reason": null,
    "rounds": 3,
    "wall_clock_sec": 12.4
  },
  "tokens": {
    "input": 1820,
    "cache": 1200,
    "reasoning": 190,
    "output": 240,
    "total": 2060,
    "ttft_sec": 0.42,
    "tokens_per_sec": 38.5
  },
  "tools": {
    "computer_use": 2,
    "coding_terminal": 0,
    "other_tools": 0,
    "tool_errors": 0,
    "tool_retries": 0,
    "schema_parse_errors": 0
  }
}
```

*Note:* `provenance.loop_cd`, `task.verified_pass`, and `tokens.ttft_sec` are emitted by `RunLedger` but are not yet broken out as columns by `summarize_metrics.py`. Keep `loop_cd=true` and `loop_cd=false` runs in separate `--runs-dir` folders when comparing LoopCD decoding.

---

## Reading Checkpoint Comparisons

A checkpoint is improving when, on the **same task slice and `--runs-dir` pairing**:
1. **Completion climbs** (`Overall %`, without regressing `CU %` or `Coding %`).
2. **Reasoning efficiency improves** (`Reason (med/p90)` drops or stays flat while accuracy rises—fewer rambling `<think>` loops).
3. **Reliability improves** (`schema_parse_errors`, `tool_errors`, and `tool_retries` trend toward zero in `--json`).
4. **Latency stays practical** (`Med Lat (s)` and `Med tok/s` remain within target laptop budgets, especially when comparing `T=1 → T=2 → T=3`).

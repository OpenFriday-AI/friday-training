#!/usr/bin/env python3
"""
Friday Training — Model Metrics & KPI Comparison Report
=======================================================
Recursively reads `metrics.json` files produced by OpenFriday's `RunLedger`
(`friday_harness/ledger.py`) and local `eval_runs/` directories, groups runs by
`(model_id, adapter_id, loop_depth, quantization)`, and outputs a Markdown
comparison table or `--json` summary.

Default scan directories (when `--runs-dir` is omitted):
- OpenFriday's OS-native state `runs/` directory (`XDG_STATE_HOME/friday/runs`
  when set, otherwise `~/.local/state/friday/runs` on Linux,
  `~/Library/Application Support/OpenFriday/state/runs` on macOS, or
  `%LOCALAPPDATA%/OpenFriday/state/runs` on Windows)
- `eval_runs` in the current working directory

Pass `--runs-dir ~/.friday/runs` explicitly if reading pre-XDG legacy runs.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union


GroupKey = Tuple[str, str, int, str]


def default_runs_dirs() -> List[str]:
    """Returns canonical OS-aware OpenFriday RunLedger dir plus local `eval_runs`."""
    xdg_state = (os.environ.get("XDG_STATE_HOME") or "").strip()
    if xdg_state:
        os_runs = Path(xdg_state) / "friday" / "runs"
    elif sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        state_root = Path(base) if base else Path.home() / "AppData" / "Local"
        os_runs = state_root / "OpenFriday" / "state" / "runs"
    elif sys.platform == "darwin":
        legacy = Path.home() / ".local" / "state" / "friday" / "runs"
        native = Path.home() / "Library" / "Application Support" / "OpenFriday" / "state" / "runs"
        os_runs = legacy if legacy.exists() and not native.exists() else native
    else:
        os_runs = Path.home() / ".local" / "state" / "friday" / "runs"
    return [str(os_runs), "eval_runs"]


def load_metrics_records(runs_dirs: Sequence[Union[str, Path]]) -> List[Dict[str, Any]]:
    """Recursively loads valid `metrics.json` records under the given directories."""
    records: List[Dict[str, Any]] = []
    seen_paths: set[Path] = set()
    for raw_dir in runs_dirs:
        root = Path(raw_dir).expanduser().resolve()
        if not root.exists():
            continue
        candidates = [root] if root.is_file() and root.name == "metrics.json" else sorted(root.rglob("metrics.json"))
        for path in candidates:
            if path in seen_paths:
                continue
            seen_paths.add(path)
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:
                print(f"Warning: skipping unreadable metrics file {path}: {exc}", file=sys.stderr)
                continue
            if isinstance(data, dict):
                records.append(data)
    return records


def _percentile(values: Sequence[float], pct: float) -> Optional[float]:
    """Computes linear-interpolated percentile in [0, 100], returning None when empty."""
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    frac = rank - low
    return ordered[low] * (1.0 - frac) + ordered[high] * frac


def _group_key(record: Mapping[str, Any]) -> GroupKey:
    prov = record.get("provenance") if isinstance(record.get("provenance"), Mapping) else {}
    model_id = str(prov.get("model_id") or "unknown")
    adapter_id = str(prov.get("adapter_id") or "base")
    try:
        loop_depth = int(prov.get("loop_depth") or 0)
    except (TypeError, ValueError):
        loop_depth = 0
    quantization = str(prov.get("quantization") or "none")
    return (model_id, adapter_id, loop_depth, quantization)


def summarize_metrics(records: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregates `metrics.json` records grouped by `(model_id, adapter_id, loop_depth, quantization)`."""
    grouped: Dict[GroupKey, List[Mapping[str, Any]]] = defaultdict(list)
    for rec in records:
        grouped[_group_key(rec)].append(rec)

    summaries: List[Dict[str, Any]] = []
    for key in sorted(grouped.keys()):
        model_id, adapter_id, loop_depth, quantization = key
        items = grouped[key]
        total_runs = len(items)
        completed_runs = 0

        cat_counts: Dict[str, Dict[str, int]] = {
            "computer_use": {"total": 0, "completed": 0},
            "coding": {"total": 0, "completed": 0},
            "other": {"total": 0, "completed": 0},
        }
        completed_tokens: Dict[str, List[float]] = {
            "input": [],
            "cache": [],
            "reasoning": [],
            "output": [],
            "total": [],
        }
        tool_totals: Dict[str, int] = {
            "computer_use": 0,
            "coding_terminal": 0,
            "other_tools": 0,
            "tool_errors": 0,
            "tool_retries": 0,
            "schema_parse_errors": 0,
        }
        failure_counter: Counter[str] = Counter()
        wall_clocks: List[float] = []
        tps_values: List[float] = []

        for rec in items:
            task = rec.get("task") if isinstance(rec.get("task"), Mapping) else {}
            tokens = rec.get("tokens") if isinstance(rec.get("tokens"), Mapping) else {}
            tools = rec.get("tools") if isinstance(rec.get("tools"), Mapping) else {}

            is_completed = bool(task.get("completed"))
            if is_completed:
                completed_runs += 1

            raw_cat = str(task.get("category") or "other").strip().lower()
            cat = raw_cat if raw_cat in cat_counts else "other"
            cat_counts[cat]["total"] += 1
            if is_completed:
                cat_counts[cat]["completed"] += 1

            if is_completed:
                for tok_field in completed_tokens:
                    val = tokens.get(tok_field)
                    if val is not None and not isinstance(val, bool):
                        try:
                            completed_tokens[tok_field].append(float(val))
                        except (TypeError, ValueError):
                            pass

            for tool_field in tool_totals:
                val = tools.get(tool_field)
                if val is not None and not isinstance(val, bool):
                    try:
                        tool_totals[tool_field] += int(val)
                    except (TypeError, ValueError):
                        pass

            if not is_completed:
                reason = str(task.get("failure_reason") or "other_error")
                failure_counter[reason] += 1

            wc = task.get("wall_clock_sec")
            wc_float: Optional[float] = None
            if wc is not None and not isinstance(wc, bool):
                try:
                    wc_float = float(wc)
                    wall_clocks.append(wc_float)
                except (TypeError, ValueError):
                    wc_float = None

            tps = tokens.get("tokens_per_sec")
            if tps is not None and not isinstance(tps, bool):
                try:
                    tps_values.append(float(tps))
                except (TypeError, ValueError):
                    pass
            elif wc_float is not None and wc_float > 0:
                out_tok = tokens.get("output")
                try:
                    if out_tok is not None and float(out_tok) > 0:
                        tps_values.append(float(out_tok) / wc_float)
                except (TypeError, ValueError):
                    pass

        categories_out: Dict[str, Dict[str, Any]] = {}
        for cat_name, counts in cat_counts.items():
            tot = counts["total"]
            comp = counts["completed"]
            categories_out[cat_name] = {
                "total": tot,
                "completed": comp,
                "completion_pct": round((comp / tot) * 100.0, 1) if tot > 0 else None,
            }

        token_stats_out: Dict[str, Dict[str, Optional[float]]] = {}
        for tok_field, vals in completed_tokens.items():
            med = _percentile(vals, 50.0)
            p90 = _percentile(vals, 90.0)
            token_stats_out[tok_field] = {
                "median": round(med, 1) if med is not None else None,
                "p90": round(p90, 1) if p90 is not None else None,
            }

        med_wc = _percentile(wall_clocks, 50.0)
        med_tps = _percentile(tps_values, 50.0)

        summaries.append({
            "group": {
                "model_id": model_id,
                "adapter_id": adapter_id,
                "loop_depth": loop_depth,
                "quantization": quantization,
            },
            "total_runs": total_runs,
            "completed_runs": completed_runs,
            "completion_pct": round((completed_runs / total_runs) * 100.0, 1) if total_runs > 0 else 0.0,
            "categories": categories_out,
            "tokens_completed": token_stats_out,
            "tools": tool_totals,
            "failure_reasons": dict(failure_counter.most_common()),
            "median_wall_clock_sec": round(med_wc, 3) if med_wc is not None else None,
            "median_tokens_per_sec": round(med_tps, 2) if med_tps is not None else None,
        })

    return summaries


def _fmt_pct(pct: Optional[float]) -> str:
    return f"{pct:.1f}%" if pct is not None else "-"


def _fmt_med_p90(stat: Mapping[str, Optional[float]]) -> str:
    med = stat.get("median")
    p90 = stat.get("p90")
    if med is None and p90 is None:
        return "-"
    med_s = f"{med:.0f}" if med is not None else "-"
    p90_s = f"{p90:.0f}" if p90 is not None else "-"
    return f"{med_s}/{p90_s}"


def format_markdown_report(summaries: Sequence[Mapping[str, Any]]) -> str:
    """Formats grouped metrics summaries as a Markdown comparison table."""
    if not summaries:
        return "No `metrics.json` records found."

    headers = [
        "Model",
        "Adapter",
        "Depth",
        "Quant",
        "Runs",
        "Overall %",
        "CU %",
        "Coding %",
        "Other %",
        "In (med/p90)",
        "Cache (med/p90)",
        "Reason (med/p90)",
        "Out (med/p90)",
        "Total (med/p90)",
        "Tools (CU/Code/Other)",
        "Med Lat (s)",
        "Med tok/s",
        "Failures",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for row in summaries:
        grp = row["group"]
        cats = row["categories"]
        toks = row["tokens_completed"]
        tools = row["tools"]
        failures = row["failure_reasons"]
        fail_str = ", ".join(f"{k}:{v}" for k, v in failures.items()) if failures else "none"
        lat_str = f"{row['median_wall_clock_sec']:.2f}" if row["median_wall_clock_sec"] is not None else "-"
        tps_str = f"{row['median_tokens_per_sec']:.1f}" if row["median_tokens_per_sec"] is not None else "-"
        tools_str = f"{tools['computer_use']}/{tools['coding_terminal']}/{tools['other_tools']}"

        cells = [
            str(grp["model_id"]),
            str(grp["adapter_id"]),
            str(grp["loop_depth"]),
            str(grp["quantization"]),
            f"{row['completed_runs']}/{row['total_runs']}",
            _fmt_pct(row["completion_pct"]),
            _fmt_pct(cats["computer_use"]["completion_pct"]),
            _fmt_pct(cats["coding"]["completion_pct"]),
            _fmt_pct(cats["other"]["completion_pct"]),
            _fmt_med_p90(toks["input"]),
            _fmt_med_p90(toks["cache"]),
            _fmt_med_p90(toks["reasoning"]),
            _fmt_med_p90(toks["output"]),
            _fmt_med_p90(toks["total"]),
            tools_str,
            lat_str,
            tps_str,
            fail_str,
        ]
        lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Summarize and compare OpenFriday RunLedger metrics.json files across model/adapter runs."
    )
    parser.add_argument(
        "--runs-dir",
        nargs="+",
        default=None,
        help=(
            "One or more directories to recursively scan for metrics.json. "
            "Defaults to OpenFriday's OS-native RunLedger dir plus ./eval_runs."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit machine-readable JSON instead of a Markdown comparison table.",
    )
    args = parser.parse_args(argv)

    runs_dirs = args.runs_dir if args.runs_dir is not None else default_runs_dirs()
    records = load_metrics_records(runs_dirs)
    summaries = summarize_metrics(records)
    if args.json:
        print(json.dumps({"groups": summaries, "total_files": len(records)}, indent=2))
    else:
        print(format_markdown_report(summaries))
    return 0


if __name__ == "__main__":
    sys.exit(main())

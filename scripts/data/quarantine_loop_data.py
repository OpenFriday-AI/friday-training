#!/usr/bin/env python3
"""Deterministic quarantine filter for loop/SFT training Parquet shards.

Keeps the original input directory untouched for reproducibility, writes cleaned
shards with identical Arrow schema to `--output-dir`, and saves every dropped row
plus a structured JSON report to `--quarantine-dir`.

Rules quarantined by default (derived from the 2026-12-30 `0lora_glm_damp` audit):
  - `code_output_fence`: assistant content contains fake execution output blocks
    (```` ```output ````) when no Python sandbox exists at eval time.
  - `exec_result_fence`: assistant content contains ```` ```result ```` /
    ```` ```stdout ```` / ```` ```console ```` / ```` ```shell-output ````.
  - `py_sympy_boxed`: assistant content combines Python/SymPy code blocks with
    `\\boxed{}` math answers (tool-integrated math format mismatch).
  - `truly_empty_assistant`: no assistant text content AND no assistant `tool_calls`.
  - `content_think_tag`: literal `<think>` or `</think>` embedded inside assistant
    `content` text (outside the structured `thinking` field).
  - `rendered_think_mismatch`: imbalanced `<think>` vs `</think>` counts inside
    `rendered_text` (only when `content_think_tag` is checked / enabled).

Usage:
  python scripts/data/quarantine_loop_data.py \
    --input-dir data/processed_v1 \
    --output-dir data/processed_v1_clean \
    --quarantine-dir data/quarantine_v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

OUTPUT_FENCE_RE = re.compile(r"```output\b", re.IGNORECASE)
EXEC_RESULT_RE = re.compile(r"```(?:result|stdout|console|shell-output)\b", re.IGNORECASE)
PY_FENCE_RE = re.compile(r"```python\b", re.IGNORECASE)
SYMPY_RE = re.compile(r"\bimport\s+sympy\b|\bsp\.simplify\b|\bsp\.solve\b|\bsp\.symbols\b", re.IGNORECASE)
BOXED_RE = re.compile(r"\\boxed\{")


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_assistant_parts(messages_json: str | None) -> tuple[list[str], list[Any]]:
    if not messages_json:
        return [], []
    try:
        msgs = json.loads(messages_json)
    except Exception:
        return [], []
    if not isinstance(msgs, list):
        return [], []
    texts: list[str] = []
    tool_calls: list[Any] = []
    for m in msgs:
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        content = m.get("content", "")
        if isinstance(content, list):
            parts = [
                str(p.get("text", ""))
                for p in content
                if isinstance(p, dict) and p.get("type") == "text"
            ]
            content = " ".join(parts)
        texts.append(str(content or ""))
        tcs = m.get("tool_calls") or []
        if isinstance(tcs, list):
            tool_calls.extend(tcs)
    return texts, tool_calls


def classify_row_reasons(row: dict[str, Any], *, check_rendered_think_balance: bool = True) -> list[str]:
    """Return list of quarantine reason tags for a Parquet row (empty = clean)."""
    reasons: list[str] = []
    a_texts, a_tcs = _extract_assistant_parts(row.get("messages_json"))
    joined = "\n".join(a_texts)

    if OUTPUT_FENCE_RE.search(joined):
        reasons.append("code_output_fence")
    if EXEC_RESULT_RE.search(joined):
        reasons.append("exec_result_fence")
    if PY_FENCE_RE.search(joined) and SYMPY_RE.search(joined) and BOXED_RE.search(joined):
        reasons.append("py_sympy_boxed")
    if not joined.strip() and not a_tcs:
        reasons.append("truly_empty_assistant")
    if any(("<think>" in t or "</think>" in t) for t in a_texts):
        reasons.append("content_think_tag")
    if check_rendered_think_balance:
        rt = str(row.get("rendered_text") or "")
        if rt and rt.count("<think>") != rt.count("</think>"):
            reasons.append("rendered_think_mismatch")

    return reasons


def run_quarantine(
    input_dir: Path,
    output_dir: Path,
    quarantine_dir: Path,
    *,
    dry_run: bool = False,
    check_rendered_think_balance: bool = True,
) -> dict[str, Any]:
    shards = sorted(input_dir.rglob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No .parquet shards found under {input_dir}")

    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)
        quarantine_dir.mkdir(parents=True, exist_ok=True)

    reason_counts: Counter[str] = Counter()
    by_source_dropped: dict[str, Counter[str]] = defaultdict(Counter)
    by_category_dropped: Counter[str] = Counter()
    by_split_dropped: Counter[str] = Counter()
    by_split_kept: Counter[str] = Counter()
    kept_by_category: Counter[str] = Counter()
    kept_by_modality: Counter[str] = Counter()
    kept_by_bucket: Counter[str] = Counter()
    kept_by_source: Counter[str] = Counter()
    shard_stats: dict[str, dict[str, Any]] = {}
    quarantined_rows: list[dict[str, Any]] = []
    sample_previews: dict[str, list[dict[str, str]]] = defaultdict(list)

    total_in = 0
    total_kept = 0
    total_dropped = 0

    for shard in shards:
        rel = shard.relative_to(input_dir)
        rel_str = rel.as_posix()
        split = "val" if "val" in rel.parts else "train"
        tbl = pq.read_table(shard)
        rows = tbl.to_pylist()
        kept_indices: list[int] = []
        dropped_in_shard = 0

        for idx, row in enumerate(rows):
            total_in += 1
            reasons = classify_row_reasons(
                row,
                check_rendered_think_balance=check_rendered_think_balance,
            )
            src = str(row.get("source") or "unknown")
            cat = str(row.get("category") or "unknown")

            if reasons:
                total_dropped += 1
                dropped_in_shard += 1
                by_split_dropped[split] += 1
                by_category_dropped[cat] += 1
                for rtag in reasons:
                    reason_counts[rtag] += 1
                    by_source_dropped[src][rtag] += 1
                    if len(sample_previews[rtag]) < 3:
                        a_texts, _ = _extract_assistant_parts(row.get("messages_json"))
                        sample_previews[rtag].append(
                            {
                                "shard": rel_str,
                                "id": str(row.get("id") or ""),
                                "source": src,
                                "category": cat,
                                "preview": ("\n".join(a_texts))[:220],
                            }
                        )
                q_row = dict(row)
                q_row["quarantine_reasons"] = ",".join(reasons)
                q_row["source_shard"] = rel_str
                q_row["split"] = split
                quarantined_rows.append(q_row)
            else:
                total_kept += 1
                kept_indices.append(idx)
                by_split_kept[split] += 1
                kept_by_category[cat] += 1
                kept_by_modality[str(row.get("modality") or "unknown")] += 1
                kept_by_bucket[str(row.get("length_bucket") or "unknown")] += 1
                kept_by_source[src] += 1

        kept_tbl = tbl.take(pa.array(kept_indices, type=pa.int64()))
        avg_tokens = 0.0
        if len(kept_tbl) > 0 and "token_count" in kept_tbl.column_names:
            tok_vals = kept_tbl["token_count"].to_pylist()
            avg_tokens = round(sum(float(v or 0) for v in tok_vals) / len(tok_vals), 1)

        entry: dict[str, Any] = {
            "input_rows": len(rows),
            "rows": len(kept_tbl),
            "dropped": dropped_in_shard,
            "avg_tokens": avg_tokens,
        }
        if not dry_run:
            out_path = output_dir / rel
            out_path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(kept_tbl, out_path)
            entry["sha256"] = sha256_file(out_path)
        shard_stats[rel_str] = entry

    q_report: dict[str, Any] = {
        "input_dir": input_dir.as_posix(),
        "output_dir": output_dir.as_posix(),
        "quarantine_dir": quarantine_dir.as_posix(),
        "dry_run": dry_run,
        "counts": {
            "input_total": total_in,
            "kept_total": total_kept,
            "dropped_total": total_dropped,
            "drop_rate_pct": round(100.0 * total_dropped / max(1, total_in), 2),
            "train_kept": by_split_kept["train"],
            "train_dropped": by_split_dropped["train"],
            "val_kept": by_split_kept["val"],
            "val_dropped": by_split_dropped["val"],
        },
        "reason_counts": dict(reason_counts.most_common()),
        "dropped_by_category": dict(by_category_dropped.most_common()),
        "dropped_by_source": {
            src: dict(cnts) for src, cnts in sorted(by_source_dropped.items())
        },
        "shards": shard_stats,
        "sample_previews": dict(sample_previews),
    }

    dataset_report: dict[str, Any] = {
        "derived_from": input_dir.as_posix(),
        "quarantine_report": (quarantine_dir / "quarantine_report.json").as_posix(),
        "counts": {
            "input_total": total_in,
            "quarantined_dropped": total_dropped,
            "final_total": total_kept,
            "train_total": by_split_kept["train"],
            "val_total": by_split_kept["val"],
        },
        "by_category": dict(kept_by_category.most_common()),
        "by_modality": dict(kept_by_modality.most_common()),
        "by_bucket": dict(kept_by_bucket.most_common()),
        "by_source": dict(kept_by_source.most_common()),
        "shards": shard_stats,
    }

    if not dry_run:
        if quarantined_rows:
            q_tbl = pa.Table.from_pylist(quarantined_rows)
            pq.write_table(q_tbl, quarantine_dir / "quarantined.parquet")
        (quarantine_dir / "quarantine_report.json").write_text(
            json.dumps(q_report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (output_dir / "dataset_report.json").write_text(
            json.dumps(dataset_report, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return q_report


def main() -> int:
    parser = argparse.ArgumentParser(description="Quarantine style-contaminated rows from Parquet shards.")
    parser.add_argument("--input-dir", type=Path, default=Path("data/processed_v1"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed_v1_clean"))
    parser.add_argument("--quarantine-dir", type=Path, default=Path("data/quarantine_v1"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--skip-rendered-think-balance",
        action="store_true",
        help="Disable rendered_text <think>/</think> imbalance check (e.g. for prompts mentioning <think>).",
    )
    args = parser.parse_args()

    report = run_quarantine(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        quarantine_dir=args.quarantine_dir,
        dry_run=args.dry_run,
        check_rendered_think_balance=not args.skip_rendered_think_balance,
    )
    print(json.dumps(report["counts"], indent=2))
    print("Reason counts:", json.dumps(report["reason_counts"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

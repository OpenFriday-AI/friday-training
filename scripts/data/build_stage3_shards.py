#!/usr/bin/env python3
"""
Build, Deduplicate, Decontaminate, and Audit Stage-3 Parquet Shards (`friday-loop-train`).

Takes Stage-3 synthetic JSONL shards (and optional anonymized `friday-metrics-server`
exports), renders them using the official `LFM3-Omni-2B` chat template, enforces the
32,768-token context budget, runs `rust_dataprep` (SHA-256 exact dedup, 5-gram MinHash
LSH 0.85, 12-gram benchmark decontamination across all public + sealed RQ2/RQ3 eval
suites), writes length-bucketed Parquet shards + `dataset_report.json`, and validates
every row with `audit_friday_tokens.check_row`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import rust_dataprep
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data.audit_friday_tokens import check_row  # noqa: E402
from scripts.data.prepare_dataset import (  # noqa: E402
    dedup_key_text,
    load_eval_contamination_texts,
)

from scripts.data.docked_plan import PLAN_CATEGORY  # noqa: E402
from scripts.data.planner_records import planner_record, request_key  # noqa: E402

MAX_CONTEXT_TOKENS = 32_768


def _render_record(rec: dict[str, Any], tokenizer: Any) -> dict[str, Any] | None:
    if rec.get("category") == PLAN_CATEGORY and ("request" in rec or "goals" in rec):
        if set(rec) != {"category", "request", "goals"}:
            raise ValueError("Expected only category, request and goals")
        rec = planner_record(rec["request"], rec["goals"])
    messages = rec.get("messages") or []
    tools = rec.get("tools") or []
    if not messages or not any(m.get("role") == "assistant" for m in messages):
        return None

    rendered = tokenizer.apply_chat_template(
        messages,
        tools=tools if tools else None,
        tokenize=False,
        add_generation_prompt=False,
        preserve_thinking=True,
    )
    if rec.get("category") == PLAN_CATEGORY:
        prefix = tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        if not rendered.startswith(prefix) or len(tokenizer.encode(rendered[len(prefix):], add_special_tokens=False)) > 96:
            raise ValueError("Planner target exceeds generation budget or prefix mismatch")
    token_ids = tokenizer.encode(rendered, add_special_tokens=False)
    token_count = len(token_ids)
    if token_count > MAX_CONTEXT_TOKENS:
        return None

    row = {
        "id": str(rec.get("id") or hashlib.sha256(rendered.encode("utf-8")).hexdigest()[:16]),
        "source": str(rec.get("source") or "stage3_synthetic"),
        "category": str(rec.get("category") or "stage3"),
        "rendered_text": rendered,
        "messages_json": json.dumps(messages, ensure_ascii=False),
        "tools_json": json.dumps(tools, ensure_ascii=False),
        "token_count": int(token_count),
        "num_images": 0,
        "length_bucket": rust_dataprep.assign_length_bucket(int(token_count)),
    }
    # Validate LFM3 structural markers & schema alignment immediately
    check_row(row)
    return row


def build_stage3_shards(
    *,
    input_jsonls: list[Path],
    output_dir: Path,
    model_dir: Path = ROOT / "models" / "LFM3-Omni-2B",
    val_fraction: float = 0.15,
    minhash_threshold: float = 0.85,
    decontam_ngram: int = 12,
) -> dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)

    raw_records: list[dict[str, Any]] = []
    for path in input_jsonls:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            raw_records.append(json.loads(line))

    rendered_rows: list[dict[str, Any]] = []
    targets: dict[str, str] = {}
    dropped_over_budget_or_invalid = 0
    for rec in raw_records:
        try:
            row = _render_record(rec, tokenizer)
        except ValueError:
            row = None
        if row is None:
            dropped_over_budget_or_invalid += 1
        else:
            if row["category"] == PLAN_CATEGORY:
                messages = json.loads(row["messages_json"])
                key = request_key(messages[1]["content"])
                target = messages[2]["content"]
                if targets.setdefault(key, target) != target:
                    raise ValueError(f"Conflicting planner targets for record {row['id']}")
            rendered_rows.append(row)

    # 1. Exact SHA-256 deduplication via rust_dataprep
    texts = [
        dedup_key_text({"messages": json.loads(r["messages_json"])[1 if r["category"] == PLAN_CATEGORY else 0:],
                        "images": []})
        for r in rendered_rows
    ]
    exact_keep = rust_dataprep.exact_dedup_indices(texts)
    after_exact = [rendered_rows[i] for i in exact_keep]
    texts_after_exact = [texts[i] for i in exact_keep]

    # 2. 5-gram MinHash LSH near-deduplication (128 perms, 16 bands, threshold=0.85)
    minhash_keep = rust_dataprep.minhash_dedup_indices(
        texts_after_exact, 128, 16, minhash_threshold, 42
    )
    after_minhash = [after_exact[i] for i in minhash_keep]
    texts_after_minhash = [texts_after_exact[i] for i in minhash_keep]

    # 3. 12-gram benchmark decontamination across all public + sealed eval suites
    eval_texts = load_eval_contamination_texts(ROOT.parent, base_dir=ROOT)
    contaminated = set(
        rust_dataprep.find_contaminated_indices(
            texts_after_minhash, eval_texts, decontam_ngram
        )
    ) if eval_texts else set()
    clean_rows = [r for i, r in enumerate(after_minhash) if i not in contaminated]

    # Deterministic train/val split
    val_rows: list[dict[str, Any]] = []
    train_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(clean_rows):
        h = int(hashlib.sha256(row["id"].encode("utf-8")).hexdigest()[:8], 16)
        if len(clean_rows) >= 4 and (h % 100) < int(round(val_fraction * 100)):
            val_rows.append(row)
        else:
            train_rows.append(row)
    if not val_rows and len(train_rows) >= 2:
        val_rows.append(train_rows.pop())

    output_dir.mkdir(parents=True, exist_ok=True)
    sha_map: dict[str, str] = {}

    for split_name, split_rows in (("train", train_rows), ("val", val_rows)):
        split_dir = output_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in split_rows:
            by_bucket[str(r["length_bucket"])].append(r)

        for bucket, b_rows in sorted(by_bucket.items()):
            shard_path = split_dir / f"bucket_{bucket}.parquet"
            table = pa.Table.from_pylist(b_rows)
            pq.write_table(table, str(shard_path))
            rel = str(shard_path.relative_to(output_dir))
            sha_map[rel] = hashlib.sha256(shard_path.read_bytes()).hexdigest()

    report = {
        "max_context_tokens": MAX_CONTEXT_TOKENS,
        "raw_count": len(raw_records),
        "dropped_invalid_or_over_budget": dropped_over_budget_or_invalid,
        "after_exact_dedup": len(after_exact),
        "after_minhash_dedup": len(after_minhash),
        "eval_reference_texts": len(eval_texts),
        "contaminated_dropped": len(contaminated),
        "clean_total": len(clean_rows),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "category_counts": dict(Counter(r["category"] for r in clean_rows)),
        "sha256": sha_map,
    }
    (output_dir / "dataset_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build, dedup, decontaminate, and write Stage-3 Parquet shards"
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="One or more Stage-3 JSONL files",
    )
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "data" / "processed_stage3_v1"),
        help="Output directory for Parquet shards and dataset_report.json",
    )
    parser.add_argument(
        "--model-dir",
        default=str(ROOT / "models" / "LFM3-Omni-2B"),
        help="Local LFM3-Omni-2B model/tokenizer directory",
    )
    args = parser.parse_args()

    report = build_stage3_shards(
        input_jsonls=[Path(p).expanduser().resolve() for p in args.inputs],
        output_dir=Path(args.out_dir).expanduser().resolve(),
        model_dir=Path(args.model_dir).expanduser().resolve(),
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

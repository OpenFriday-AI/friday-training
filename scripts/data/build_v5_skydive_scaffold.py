#!/usr/bin/env python3
"""Canonical builder for the `Friday v1` (`v5` contract) `data/processed_v1/` scaffold."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data.build_stage3_shards import assign_stage3_bucket  # noqa: E402
from scripts.data.generate_v5_skydive import generate_v5_skydive_records  # noqa: E402
from scripts.data.v5_contract import CONTRACT_VERSION, verify_v5_contract_alignment  # noqa: E402

PARQUET_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("source", pa.string()),
        ("track", pa.string()),
        ("category", pa.string()),
        ("group_id", pa.string()),
        ("modality", pa.string()),
        ("length_bucket", pa.string()),
        ("token_count", pa.int32()),
        ("num_images", pa.int16()),
        ("images_json", pa.string()),
        ("tools_json", pa.string()),
        ("messages_json", pa.string()),
        ("rendered_text", pa.string()),
    ]
)


def _row_dedup_hash(rec: dict[str, Any]) -> str:
    blob = json.dumps(
        {"messages": rec.get("messages", []), "tools": rec.get("tools", [])},
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normed: list[dict[str, Any]] = []
    for msg in messages:
        updated = dict(msg)
        calls = updated.get("tool_calls")
        if isinstance(calls, list):
            norm_calls: list[dict[str, Any]] = []
            for call in calls:
                fn = call.get("function") if isinstance(call, dict) and isinstance(call.get("function"), dict) else call
                name = str(fn["name"])
                raw_args = fn.get("arguments", {})
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                norm_calls.append({"function": {"name": name, "arguments": args}})
            updated["tool_calls"] = norm_calls
        normed.append(updated)
    return normed


def _to_parquet_row(rec: dict[str, Any], tokenizer: Any) -> dict[str, Any]:
    tools = list(rec.get("tools") or [])
    messages = _normalize_messages(list(rec.get("messages") or []))
    images = list(rec.get("images") or [])
    sys_embeds_tools = (
        bool(messages)
        and messages[0].get("role") == "system"
        and isinstance(messages[0].get("content"), str)
        and "<tools>\n" in messages[0]["content"]
    )
    rendered = str(
        tokenizer.apply_chat_template(
            messages,
            tools=None if sys_embeds_tools else (tools or None),
            tokenize=False,
            add_generation_prompt=False,
            preserve_thinking=True,
        )
    )
    token_count = len(tokenizer.encode(rendered, add_special_tokens=False))
    return {
        "id": str(rec["id"]),
        "source": str(rec.get("source") or "v5_skydive_procedural"),
        "track": str(rec.get("track") or "openfriday_friday_mode"),
        "category": str(rec.get("category") or "unknown"),
        "group_id": str(rec.get("group_id") or rec["id"]),
        "modality": "multimodal" if images else "text",
        "length_bucket": str(assign_stage3_bucket(token_count)),
        "token_count": int(token_count),
        "num_images": len(images),
        "images_json": json.dumps(images, ensure_ascii=False),
        "tools_json": json.dumps(tools, ensure_ascii=False),
        "messages_json": json.dumps(messages, ensure_ascii=False),
        "rendered_text": rendered,
    }


def _write_shard(path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=PARQUET_SCHEMA)
    pq.write_table(table, path)
    avg_tokens = round(sum(int(r["token_count"]) for r in rows) / max(1, len(rows)), 1)
    return {
        "rows": len(rows),
        "avg_tokens": avg_tokens,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def build_friday_v1_scaffold(
    *,
    output_dir: Path,
    count_per_bucket: int = 32,
    val_ratio: float = 0.1,
    seed: int = 42,
    model_dir: Path = ROOT / "models" / "LFM3-Omni-2B",
) -> dict[str, Any]:
    """Build grouped, deduplicated, token-audited `Friday v1` Parquet shards with zero group leakage."""
    contract_info = verify_v5_contract_alignment()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    raw_records = generate_v5_skydive_records(count_per_bucket=count_per_bucket, seed=seed)

    seen_hashes: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for rec in raw_records:
        h = _row_dedup_hash(rec)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        deduped.append(rec)

    groups = sorted({str(r.get("group_id") or r["id"]) for r in deduped})
    val_cutoff = max(1, int(round(len(groups) * val_ratio)))
    val_groups = set(groups[:val_cutoff])

    train_rows = [_to_parquet_row(r, tokenizer) for r in deduped if str(r.get("group_id") or r["id"]) not in val_groups]
    val_rows = [_to_parquet_row(r, tokenizer) for r in deduped if str(r.get("group_id") or r["id"]) in val_groups]

    assert not ({r["group_id"] for r in train_rows} & {r["group_id"] for r in val_rows})

    train_rel = "train/v5_skydive.parquet"
    val_rel = "val/val.parquet"
    shards = {
        train_rel: _write_shard(output_dir / train_rel, train_rows),
        val_rel: _write_shard(output_dir / val_rel, val_rows),
    }

    category_counts: dict[str, int] = {}
    for rec in deduped:
        cat = str(rec.get("category") or "unknown")
        category_counts[cat] = category_counts.get(cat, 0) + 1

    num_images_total = sum(int(r["num_images"]) for r in train_rows + val_rows)
    report = {
        "dataset_version": "processed_v1",
        "model_target": "Friday v1",
        "contract_version": CONTRACT_VERSION,
        "contract_fingerprint": contract_info["fingerprint"],
        "modality_summary": "text_only_scaffold" if num_images_total == 0 else "multimodal",
        "total_clean": len(deduped),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "num_images": num_images_total,
        "train_val_group_overlap": 0,
        "category_counts": category_counts,
        "shards": shards,
    }
    (output_dir / "dataset_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Build canonical Friday v1 `data/processed_v1/` Parquet scaffold.")
    parser.add_argument("--output-dir", default="data/processed_v1")
    parser.add_argument("--count-per-bucket", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = build_friday_v1_scaffold(
        output_dir=ROOT / args.output_dir,
        count_per_bucket=args.count_per_bucket,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

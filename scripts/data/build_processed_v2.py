#!/usr/bin/env python3
"""Canonical builder for `data/processed_v2/` on the frozen v5 Unified Skydive Contract."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data.generate_v5_skydive import generate_v5_skydive_records  # noqa: E402
from scripts.data.v5_contract import CONTRACT_VERSION, verify_v5_contract_alignment  # noqa: E402


def _row_dedup_hash(rec: dict[str, Any]) -> str:
    blob = json.dumps(
        {"messages": rec.get("messages", []), "tools": rec.get("tools", [])},
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def build_processed_v2(
    *,
    output_dir: Path,
    count_per_bucket: int = 32,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, Any]:
    """Build grouped, deduplicated `processed_v2` JSONL/Parquet shards with zero group leakage."""
    contract_info = verify_v5_contract_alignment()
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

    train_rows = [r for r in deduped if str(r.get("group_id") or r["id"]) not in val_groups]
    val_rows = [r for r in deduped if str(r.get("group_id") or r["id"]) in val_groups]

    assert not ({r["group_id"] for r in train_rows} & {r["group_id"] for r in val_rows})

    train_dir = output_dir / "train"
    val_dir = output_dir / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    train_jsonl = train_dir / "v5_skydive.jsonl"
    val_jsonl = val_dir / "val.jsonl"
    train_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8")
    val_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8")

    category_counts: dict[str, int] = {}
    for rec in deduped:
        cat = str(rec.get("category") or "unknown")
        category_counts[cat] = category_counts.get(cat, 0) + 1

    report = {
        "dataset_version": "processed_v2",
        "contract_version": CONTRACT_VERSION,
        "contract_fingerprint": contract_info["fingerprint"],
        "total_clean": len(deduped),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "train_val_group_overlap": 0,
        "category_counts": category_counts,
    }
    (output_dir / "dataset_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Build canonical data/processed_v2 shards on v5 contract.")
    parser.add_argument("--output-dir", default="data/processed_v2")
    parser.add_argument("--count-per-bucket", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = build_processed_v2(
        output_dir=ROOT / args.output_dir,
        count_per_bucket=args.count_per_bucket,
        seed=args.seed,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

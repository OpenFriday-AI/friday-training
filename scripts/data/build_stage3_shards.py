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


def assign_stage3_bucket(token_count: int) -> str:
    """Assign length bucket across full 32K context window (no `bucket_None`)."""
    if token_count <= 1024:
        return "le_1k"
    if token_count <= 2048:
        return "1k_2k"
    if token_count <= 4096:
        return "2k_4k"
    if token_count <= 8192:
        return "4k_8k"
    if token_count <= 16384:
        return "8k_16k"
    return "16k_32k"


def _render_record(rec: dict[str, Any], tokenizer: Any) -> dict[str, Any]:
    if rec.get("category") == PLAN_CATEGORY and ("request" in rec or "goals" in rec):
        allowed_extra = {"id", "source", "category", "request", "goals", "group_id"}
        if not {"category", "request", "goals"}.issubset(rec) or (set(rec) - allowed_extra):
            raise ValueError("unexpected_planner_keys")
        built_plan = planner_record(rec["request"], rec["goals"])
        for opt_k in ("id", "source", "group_id"):
            if opt_k in rec and opt_k not in built_plan:
                built_plan[opt_k] = rec[opt_k]
        rec = built_plan

    messages = rec.get("messages") or []
    tools = rec.get("tools") or []
    if not messages or not any(m.get("role") == "assistant" for m in messages):
        raise ValueError("missing_assistant_turn")

    # If the system message already embeds `<tools>...</tools>` (e.g. Friday Mode v4
    # exact runtime prefix), pass `tools=None` to avoid duplicating `<tools>`.
    sys_content = str(messages[0].get("content") or "") if messages and messages[0].get("role") == "system" else ""
    tools_embedded = "<tools>" in sys_content and "</tools>" in sys_content
    template_tools = None if (tools_embedded or not tools) else tools

    # Use enable_thinking=False for Friday Mode v4 records (zero reasoning leakage).
    is_friday_mode_v4 = bool(rec.get("mode") == "friday_mode" or str(rec.get("category") or "").startswith("friday_mode_v4"))
    if is_friday_mode_v4:
        for m in messages:
            if m.get("role") == "assistant" and str(m.get("thinking") or "").strip():
                raise ValueError("friday_mode_non_empty_thinking")
    template_kwargs: dict[str, Any] = {
        "tools": template_tools,
        "tokenize": False,
        "add_generation_prompt": False,
        "preserve_thinking": True,
    }
    if is_friday_mode_v4:
        template_kwargs["enable_thinking"] = False

    rendered = tokenizer.apply_chat_template(messages, **template_kwargs)
    if rec.get("category") == PLAN_CATEGORY:
        prefix = tokenizer.apply_chat_template(
            messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        if not rendered.startswith(prefix) or len(tokenizer.encode(rendered[len(prefix):], add_special_tokens=False)) > 96:
            raise ValueError("planner_budget_or_prefix_mismatch")
    token_ids = tokenizer.encode(rendered, add_special_tokens=False)
    token_count = len(token_ids)
    images = list(rec.get("images") or [])
    if images:
        # Preserve caller-supplied exact multimodal token_count (e.g. from LFM3
        # processor or re-wrapped processed_friday_v3 row) when >= text length;
        # otherwise add conservative vision-token allowance per image so shards
        # never silently under-bucket multimodal rows.
        provided_tc = rec.get("vision_token_count")
        if isinstance(provided_tc, int) and provided_tc > 0:
            token_count += provided_tc
        elif isinstance(rec.get("token_count"), int) and rec["token_count"] > token_count:
            token_count = int(rec["token_count"])
        else:
            token_count += 256 * len(images)
    if token_count > MAX_CONTEXT_TOKENS:
        raise ValueError("over_max_context_tokens")

    modality = str(rec.get("modality") or ("image_text" if images else "text"))

    row = {
        "id": str(rec.get("id") or hashlib.sha256(rendered.encode("utf-8")).hexdigest()[:16]),
        "source": str(rec.get("source") or "stage3_synthetic"),
        "category": str(rec.get("category") or "stage3"),
        "modality": modality,
        "length_bucket": assign_stage3_bucket(int(token_count)),
        "token_count": int(token_count),
        "num_images": int(len(images)),
        "images_json": json.dumps(images, ensure_ascii=False),
        "tools_json": json.dumps(tools, ensure_ascii=False),
        "messages_json": json.dumps(messages, ensure_ascii=False),
        "rendered_text": rendered,
    }
    # Validate LFM3 structural markers & schema alignment immediately
    check_row(row)
    return row


DEFAULT_EXCLUDED_SOURCES: tuple[str, ...] = ("friday_harness/tinsel_alpha",)


def build_stage3_shards(
    *,
    input_jsonls: list[Path],
    output_dir: Path,
    model_dir: Path = ROOT / "models" / "LFM3-Omni-2B",
    val_fraction: float = 0.15,
    minhash_threshold: float = 0.85,
    decontam_ngram: int = 12,
    exclude_sources: set[str] | None = None,
) -> dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    excluded = set(DEFAULT_EXCLUDED_SOURCES) if exclude_sources is None else {s.strip() for s in exclude_sources if s.strip()}

    raw_records: list[dict[str, Any]] = []
    excluded_source_count = 0
    for path in input_jsonls:
        if not path.is_file():
            raise FileNotFoundError(f"Stage-3 input JSONL not found: {path}")
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if str(rec.get("source") or "") in excluded:
                excluded_source_count += 1
                continue
            raw_records.append(rec)

    rendered_rows: list[dict[str, Any]] = []
    targets: dict[str, str] = {}
    dropped_over_budget_or_invalid = 0
    drop_reasons: Counter[str] = Counter()
    group_key_by_id: dict[str, str] = {}
    for rec in raw_records:
        try:
            row = _render_record(rec, tokenizer)
        except ValueError as exc:
            dropped_over_budget_or_invalid += 1
            drop_reasons[str(exc)] += 1
            continue
        if row["category"] == PLAN_CATEGORY:
            messages = json.loads(row["messages_json"])
            key = request_key(messages[1]["content"])
            target = messages[2]["content"]
            if targets.setdefault(key, target) != target:
                raise ValueError(f"Conflicting planner targets for record {row['id']}")
        gval = str(rec.get("group_id") or row["id"])
        if row["id"] in group_key_by_id and group_key_by_id[row["id"]] != gval:
            raise ValueError(f"Conflicting group_id for duplicate record id={row['id']}")
        group_key_by_id[row["id"]] = gval
        rendered_rows.append(row)

    # 1. Exact SHA-256 deduplication via rust_dataprep (system prompt excluded consistently)
    texts = [
        dedup_key_text(
            {
                "messages": json.loads(r["messages_json"]),
                "images": json.loads(r["images_json"]) if r["images_json"] else [],
            },
            include_system=False,
        )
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

    # Stratified deterministic train/val split grouped by (category, group_id)
    # so variant copies of the same scenario never leak across train and val.
    val_rows: list[dict[str, Any]] = []
    train_rows: list[dict[str, Any]] = []
    by_cat_group: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in clean_rows:
        gkey = group_key_by_id.get(row["id"], row["id"])
        by_cat_group[row["category"]][gkey].append(row)

    for _cat, groups in sorted(by_cat_group.items()):
        group_ids = sorted(groups.keys())
        cat_val_groups: set[str] = set()
        for gid in group_ids:
            h = int(hashlib.sha256(gid.encode("utf-8")).hexdigest()[:8], 16)
            if len(group_ids) >= 2 and (h % 100) < int(round(val_fraction * 100)):
                cat_val_groups.add(gid)
        if not cat_val_groups and len(group_ids) >= 2:
            # Ensure every category with >=2 distinct groups gets val coverage
            cat_val_groups.add(group_ids[-1])
        for gid in group_ids:
            target_list = val_rows if gid in cat_val_groups else train_rows
            target_list.extend(groups[gid])
    if not val_rows and len(train_rows) >= 2:
        val_rows.append(train_rows.pop())

    output_dir.mkdir(parents=True, exist_ok=True)
    sha_map: dict[str, str] = {}
    stage3_schema = pa.schema(
        [
            ("id", pa.string()),
            ("source", pa.string()),
            ("category", pa.string()),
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

    for split_name, split_rows in (("train", train_rows), ("val", val_rows)):
        split_dir = output_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        # Remove stale parquet shards from any prior run in this exact split_dir
        for old_pq in split_dir.glob("*.parquet"):
            old_pq.unlink()
        by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in split_rows:
            by_bucket[str(r["length_bucket"])].append(r)

        for bucket, b_rows in sorted(by_bucket.items()):
            shard_path = split_dir / f"bucket_{bucket}.parquet"
            table = pa.Table.from_pylist(b_rows, schema=stage3_schema)
            pq.write_table(table, str(shard_path))
            rel = str(shard_path.relative_to(output_dir))
            sha_map[rel] = hashlib.sha256(shard_path.read_bytes()).hexdigest()

    report = {
        "max_context_tokens": MAX_CONTEXT_TOKENS,
        "excluded_sources": sorted(excluded),
        "excluded_source_count": excluded_source_count,
        "raw_count": len(raw_records),
        "dropped_invalid_or_over_budget": dropped_over_budget_or_invalid,
        "drop_reasons": dict(drop_reasons),
        "after_exact_dedup": len(after_exact),
        "after_minhash_dedup": len(after_minhash),
        "eval_reference_texts": len(eval_texts),
        "contaminated_dropped": len(contaminated),
        "clean_total": len(clean_rows),
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "category_counts": dict(Counter(r["category"] for r in clean_rows)),
        "modality_counts": dict(Counter(r["modality"] for r in clean_rows)),
        "bucket_counts": dict(Counter(r["length_bucket"] for r in clean_rows)),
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
    parser.add_argument(
        "--exclude-sources",
        nargs="*",
        default=list(DEFAULT_EXCLUDED_SOURCES),
        help="Source names to exclude (defaults to legacy `friday_harness/tinsel_alpha`).",
    )
    args = parser.parse_args()

    report = build_stage3_shards(
        input_jsonls=[Path(p).expanduser().resolve() for p in args.inputs],
        output_dir=Path(args.out_dir).expanduser().resolve(),
        model_dir=Path(args.model_dir).expanduser().resolve(),
        exclude_sources=set(args.exclude_sources),
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

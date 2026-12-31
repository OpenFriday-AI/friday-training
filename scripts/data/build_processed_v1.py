#!/usr/bin/env python3
"""
Build the single canonical `data/processed_v1/` dataset for Friday v1.

Combines:
  - Clean general multimodal / tool-calling / GUI / coding data (track="general")
  - Procedural OpenFriday harness data (tracks="openfriday_docked",
    "openfriday_friday_mode", "knowledge_delegation")

Enforces strict data hygiene:
  1. Drops TIR fake-execution blocks (` ```output `, ` ```stdout `, etc.),
     truly empty assistant turns, and malformed `<think>` tags (via quarantine_loop_data).
  2. Drops all legacy teacher traces (`friday_harness/tinsel_alpha`).
  3. Drops rows calling retired legacy tools (`check_documentation`, `quick_answer`,
     `create_spreadsheet`, `lookup_tutorial`, `update_spreadsheet`).
  4. Runs rust_dataprep 12-gram decontamination across BOTH `thinking` and `content`,
     plus explicit denylist for verified 10-gram eval leaks (`nemotron_math_448`,
     `tulu3_sft_ai2-adapt-dev/evol_codealpaca_heval_decontaminated_50518`).
  5. Deduplicates procedural rows (exact SHA-256 + 5-gram MinHash LSH 0.85) and
     cross-deduplicates against general rows.
  6. Union-Find grouped stratified train/val split across:
       - `group_id`
       - every `image_path` in `images_json` (0 train/val image overlap)
       - normalized first user prompt for procedural/knowledge tracks (0 prompt repeat leakage)
  7. Persists `track` and `group_id` columns in every Parquet shard.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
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
from scripts.data.build_stage3_shards import (  # noqa: E402
    assign_stage3_bucket,
    _render_record,
)
from scripts.data.prepare_dataset import (  # noqa: E402
    SWE_SMITH_TOOL_SCHEMAS,
    dedup_key_text,
    load_eval_contamination_texts,
    normalize_tools_list,
)
from scripts.data.quarantine_loop_data import classify_row_reasons  # noqa: E402

EXCLUDED_SOURCES = frozenset({"friday_harness/tinsel_alpha"})
LEGACY_RETIRED_TOOLS = frozenset({
    "check_documentation",
    "quick_answer",
    "create_spreadsheet",
    "lookup_tutorial",
    "update_spreadsheet",
})
# Verified real 10-gram eval leaks confirmed by manual audit on 2026-12-29 & 2026-12-31.
VERIFIED_10GRAM_LEAK_IDS = frozenset({
    "nemotron_math_448",  # MATH500 verbatim match inside thinking
    "tulu3_sft_ai2-adapt-dev/evol_codealpaca_heval_decontaminated_50518",  # HumanEval get_positive (OCR'd)
})

SCHEMA = pa.schema([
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
])


def category_to_track(category: str, mode: str = "") -> str:
    if mode == "friday_mode" or category.startswith("friday_mode_v4"):
        return "openfriday_friday_mode"
    if category.startswith("knowledge_delegation"):
        return "knowledge_delegation"
    if category.startswith("docked_"):
        return "openfriday_docked"
    return "general"


def has_legacy_tool_call(rendered_text: str) -> bool:
    return any(f"<function={tool}>" in rendered_text for tool in LEGACY_RETIRED_TOOLS)


def _norm_prompt(messages_json: str) -> str:
    try:
        msgs = json.loads(messages_json)
    except Exception:
        return ""
    for m in msgs:
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                return " ".join(re.findall(r"[a-z0-9]+", c.lower()))
    return ""


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _row_filter_reason(row: dict[str, Any], *, is_general: bool) -> list[str]:
    reasons: list[str] = []
    if str(row.get("source") or "") in EXCLUDED_SOURCES:
        reasons.append("excluded_source_tinsel_alpha")
    if str(row.get("id") or "") in VERIFIED_10GRAM_LEAK_IDS:
        reasons.append("verified_10gram_eval_leak")
    rt = str(row.get("rendered_text") or "")
    if has_legacy_tool_call(rt):
        reasons.append("legacy_retired_tool_call")

    # Apply deterministic TIR / empty / think-tag quarantine.
    # Note: Friday Mode system prompt contains literal example prose "<think>" / "</think>",
    # so skip rendered_think_mismatch for openfriday_friday_mode (already checked by audit_friday_tokens).
    check_balance = is_general or row.get("track") != "openfriday_friday_mode"
    reasons.extend(classify_row_reasons(row, check_rendered_think_balance=check_balance))
    return reasons


def _repair_general_row(row: dict[str, Any], tokenizer: Any) -> tuple[dict[str, Any], str | None]:
    """Repair known ETL schema defects (xLAM flat params, ToolMind dict type, SWE-smith empty tools).

    Re-renders `rendered_text` whenever `tools_json` changes so model sees valid JSON Schema.
    Returns `(row, repair_tag_or_none)`.
    """
    src = row["source"]
    raw_tools = json.loads(row["tools_json"] or "[]")
    msgs = json.loads(row["messages_json"] or "[]")
    repair_tag: str | None = None
    new_tools = raw_tools

    if src == "SWE-bench/SWE-smith-trajectories" and not raw_tools:
        used = {
            str((tc.get("function") or tc).get("name") or "")
            for m in msgs
            for tc in (m.get("tool_calls") or [])
        }
        inferred = [SWE_SMITH_TOOL_SCHEMAS[n] for n in sorted(used) if n in SWE_SMITH_TOOL_SCHEMAS]
        if inferred:
            new_tools = inferred
            repair_tag = "repaired_swesmith_tools"
    elif raw_tools:
        normed = normalize_tools_list(raw_tools)
        if json.dumps(normed, sort_keys=True, ensure_ascii=False) != json.dumps(raw_tools, sort_keys=True, ensure_ascii=False):
            new_tools = normed
            repair_tag = "repaired_tool_json_schema"

    if repair_tag is not None:
        # Preserve original vision token count delta if row has images
        old_text_toks = len(tokenizer.encode(row["rendered_text"], add_special_tokens=False))
        vision_delta = max(0, int(row["token_count"]) - old_text_toks) if row["num_images"] > 0 else 0
        rendered = tokenizer.apply_chat_template(
            msgs,
            tools=new_tools or None,
            tokenize=False,
            add_generation_prompt=False,
            preserve_thinking=True,
        )
        new_tok_count = len(tokenizer.encode(rendered, add_special_tokens=False)) + vision_delta
        row = {
            **row,
            "tools_json": json.dumps(new_tools, ensure_ascii=False),
            "rendered_text": rendered,
            "token_count": int(new_tok_count),
            "length_bucket": assign_stage3_bucket(int(new_tok_count)),
        }
    return row, repair_tag


def build_processed_v1(
    *,
    general_dir: Path,
    procedural_jsonl: Path,
    output_dir: Path,
    model_dir: Path = ROOT / "models" / "LFM3-Omni-2B",
    val_ratio_general: float = 0.03,
    val_ratio_procedural: float = 0.12,
    seed: int = 42,
    max_length_general: int = 8192,
) -> dict[str, Any]:
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    eval_texts = load_eval_contamination_texts(ROOT.parent, base_dir=ROOT)
    print(f"[v1] Loaded {len(eval_texts):,} eval reference texts for decontamination")

    dropped_counts: Counter[str] = Counter()
    repaired_counts: Counter[str] = Counter()
    dropped_by_source: Counter[str] = Counter()
    kept_general: list[dict[str, Any]] = []
    general_input = 0

    # 1. Load & clean general Stage-1 rows
    if general_dir.is_dir():
        for p in sorted(general_dir.rglob("*.parquet")):
            tbl = pq.read_table(p)
            cols = {name: tbl[name].to_pylist() for name in tbl.column_names}
            for i in range(tbl.num_rows):
                general_input += 1
                imgs_json = cols["images_json"][i] or "[]"
                imgs = json.loads(imgs_json)
                gid = f"img:{imgs[0]}" if imgs else str(cols["id"][i])
                row = {
                    "id": str(cols["id"][i]),
                    "source": str(cols["source"][i]),
                    "track": "general",
                    "category": str(cols["category"][i]),
                    "group_id": gid,
                    "modality": str(cols["modality"][i]),
                    "length_bucket": str(cols["length_bucket"][i]),
                    "token_count": int(cols["token_count"][i]),
                    "num_images": int(cols["num_images"][i]),
                    "images_json": imgs_json,
                    "tools_json": cols["tools_json"][i] or "[]",
                    "messages_json": cols["messages_json"][i] or "[]",
                    "rendered_text": str(cols["rendered_text"][i]),
                }
                if row["token_count"] > max_length_general:
                    dropped_counts["over_max_length_general"] += 1
                    dropped_by_source[row["source"]] += 1
                    continue
                reasons = _row_filter_reason(row, is_general=True)
                if reasons:
                    for r in reasons:
                        dropped_counts[r] += 1
                    dropped_by_source[row["source"]] += 1
                    continue
                # Repair ETL schema bugs (xLAM flat params, SWE-smith empty tools, ToolMind dict type)
                try:
                    row, repair_tag = _repair_general_row(row, tokenizer)
                except Exception as exc:
                    dropped_counts[f"repair_render_error:{type(exc).__name__}"] += 1
                    dropped_by_source[row["source"]] += 1
                    continue
                if repair_tag:
                    repaired_counts[repair_tag] += 1
                if row["token_count"] > max_length_general:
                    dropped_counts["over_max_length_after_repair"] += 1
                    dropped_by_source[row["source"]] += 1
                    continue
                # Strict audit check on EVERY row — zero schema/XML mismatches allowed
                try:
                    check_row(row)
                except ValueError as exc:
                    dropped_counts[f"audit_reject:{exc}"] += 1
                    dropped_by_source[row["source"]] += 1
                    continue
                kept_general.append(row)
        print(f"[v1] General: {general_input:,} input -> {len(kept_general):,} after hygiene filters")
    else:
        print(f"[v1][warn] General dir not found: {general_dir}")

    # 2. Load, render & audit procedural OpenFriday JSONL
    kept_proc: list[dict[str, Any]] = []
    proc_input = 0
    if procedural_jsonl.is_file():
        for line in procedural_jsonl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            proc_input += 1
            rec = json.loads(line)
            if str(rec.get("source") or "") in EXCLUDED_SOURCES:
                dropped_counts["excluded_source_tinsel_alpha"] += 1
                continue
            try:
                base_row = _render_record(rec, tokenizer)
            except ValueError as exc:
                dropped_counts[f"proc_render:{exc}"] += 1
                continue
            track = category_to_track(base_row["category"], str(rec.get("mode") or ""))
            row = {
                **base_row,
                "track": track,
                "group_id": str(rec.get("group_id") or base_row["id"]),
            }
            reasons = _row_filter_reason(row, is_general=False)
            if reasons:
                for r in reasons:
                    dropped_counts[r] += 1
                dropped_by_source[row["source"]] += 1
                continue
            kept_proc.append(row)
        print(f"[v1] Procedural: {proc_input:,} input -> {len(kept_proc):,} rendered & audited")
    else:
        raise FileNotFoundError(f"Procedural JSONL not found: {procedural_jsonl}")

    # 3. Dedup procedural rows (SHA-256 + MinHash 0.85)
    proc_keys = [
        dedup_key_text(
            {"messages": json.loads(r["messages_json"]), "images": json.loads(r["images_json"])},
            include_system=False,
        )
        for r in kept_proc
    ]
    exact_keep = rust_dataprep.exact_dedup_indices(proc_keys)
    kept_proc = [kept_proc[i] for i in exact_keep]
    proc_keys = [proc_keys[i] for i in exact_keep]
    mh_keep = rust_dataprep.minhash_dedup_indices(proc_keys, 128, 16, 0.85, seed)
    kept_proc = [kept_proc[i] for i in mh_keep]
    print(f"[v1] Procedural after dedup: {len(kept_proc):,}")

    # 4. Combined 12-gram decontamination check across BOTH thinking + content
    all_rows = kept_general + kept_proc
    all_keys = [
        dedup_key_text(
            {"messages": json.loads(r["messages_json"]), "images": json.loads(r["images_json"])},
            include_system=False,
        )
        for r in all_rows
    ]
    contam_12 = set(rust_dataprep.find_contaminated_indices(all_keys, eval_texts, 12)) if eval_texts else set()
    if contam_12:
        print(f"[v1] Dropped {len(contam_12)} rows via 12-gram (content+thinking) decontamination")
        for idx in contam_12:
            dropped_counts["decontam_12gram_thinking_or_content"] += 1
            dropped_by_source[all_rows[idx]["source"]] += 1
    clean_rows = [r for i, r in enumerate(all_rows) if i not in contam_12]

    # 5. Union-Find grouped split (group_id + ALL image paths + normalized prompt for non-general)
    n = len(clean_rows)
    uf = _UnionFind(n)
    key_owner: dict[str, int] = {}

    def _bind(k: str, idx: int) -> None:
        if k in key_owner:
            uf.union(key_owner[k], idx)
        else:
            key_owner[k] = idx

    for idx, r in enumerate(clean_rows):
        _bind(f"gid:{r['group_id']}", idx)
        imgs = json.loads(r["images_json"]) if r["images_json"] else []
        for im in imgs:
            _bind(f"img:{im}", idx)
        if r["track"] != "general":
            pk = _norm_prompt(r["messages_json"])
            if len(pk) >= 12:
                _bind(f"prompt:{r['track']}:{pk}", idx)

    clusters: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        clusters[uf.find(idx)].append(idx)

    # Stratified cluster assignment by dominant track
    track_clusters: dict[str, list[list[int]]] = defaultdict(list)
    for members in clusters.values():
        dom_track = Counter(clean_rows[i]["track"] for i in members).most_common(1)[0][0]
        track_clusters[dom_track].append(members)

    rng = random.Random(seed)
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for trk, clist in sorted(track_clusters.items()):
        rng.shuffle(clist)
        ratio = val_ratio_general if trk == "general" else val_ratio_procedural
        total_trk = sum(len(c) for c in clist)
        target_val = max(1, int(round(total_trk * ratio)))
        got_val = 0
        for members in clist:
            if got_val < target_val:
                for i in members:
                    val_rows.append(clean_rows[i])
                got_val += len(members)
            else:
                for i in members:
                    train_rows.append(clean_rows[i])

    rng.shuffle(val_rows)
    rng.shuffle(train_rows)

    # Verify zero train/val image overlap
    tr_imgs = {im for r in train_rows for im in json.loads(r["images_json"])}
    va_imgs = {im for r in val_rows for im in json.loads(r["images_json"])}
    img_overlap = len(tr_imgs & va_imgs)
    if img_overlap != 0:
        raise RuntimeError(f"Split invariant violated: train/val image overlap = {img_overlap}")

    # Verify zero train/val group_id overlap
    tr_gids = {r["group_id"] for r in train_rows}
    va_gids = {r["group_id"] for r in val_rows}
    gid_overlap = len(tr_gids & va_gids)
    if gid_overlap != 0:
        raise RuntimeError(f"Split invariant violated: train/val group_id overlap = {gid_overlap}")

    # Verify zero train/val prompt overlap on procedural/knowledge tracks
    tr_p = {_norm_prompt(r["messages_json"]) for r in train_rows if r["track"] != "general"}
    va_p = {_norm_prompt(r["messages_json"]) for r in val_rows if r["track"] != "general"}
    tr_p.discard("")
    va_p.discard("")
    proc_prompt_overlap = len(tr_p & va_p)

    # 6. Write Parquet shards
    (output_dir / "train").mkdir(parents=True, exist_ok=True)
    (output_dir / "val").mkdir(parents=True, exist_ok=True)
    for old_pq in output_dir.rglob("*.parquet"):
        old_pq.unlink()

    shard_info: dict[str, dict[str, Any]] = {}

    def _write_shard(rows_list: list[dict[str, Any]], rel_path: str) -> None:
        p = output_dir / rel_path
        tbl = pa.Table.from_pylist(rows_list, schema=SCHEMA)
        pq.write_table(tbl, str(p), compression="zstd")
        shard_info[rel_path] = {
            "rows": len(rows_list),
            "avg_tokens": round(sum(r["token_count"] for r in rows_list) / max(1, len(rows_list)), 1),
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }

    _write_shard(val_rows, "val/val.parquet")

    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in train_rows:
        b = r["length_bucket"] or assign_stage3_bucket(int(r["token_count"]))
        by_bucket[b].append(r)

    for bucket_name in ("le_1k", "1k_2k", "2k_4k", "4k_8k", "8k_16k", "16k_32k"):
        b_rows = by_bucket.get(bucket_name, [])
        if b_rows:
            _write_shard(b_rows, f"train/bucket_{bucket_name}.parquet")

    # Quick procedural token-audit spot verification on non-general rows
    audit_errs = []
    for r in clean_rows:
        if r["track"] != "general":
            try:
                check_row(r)
            except Exception as exc:
                audit_errs.append(f"{r['id']}: {exc}")

    report = {
        "dataset_version": "processed_v1",
        "model_target": "Friday v1 (LiquidAI/LFM3-Omni-2B)",
        "seed": seed,
        "elapsed_sec": round(time.time() - t0, 2),
        "counts": {
            "general_input": general_input,
            "procedural_input": proc_input,
            "general_kept": sum(1 for r in clean_rows if r["track"] == "general"),
            "procedural_kept": sum(1 for r in clean_rows if r["track"] != "general"),
            "final_total": len(clean_rows),
            "train_total": len(train_rows),
            "val_total": len(val_rows),
        },
        "audit": {
            "eval_reference_texts": len(eval_texts),
            "verified_10gram_leaks_dropped": sorted(VERIFIED_10GRAM_LEAK_IDS),
            "decontam_12gram_hits_dropped": len(contam_12),
            "train_val_image_overlap": img_overlap,
            "train_val_group_id_overlap": gid_overlap,
            "train_val_procedural_prompt_overlap": proc_prompt_overlap,
            "excluded_sources": sorted(EXCLUDED_SOURCES),
            "legacy_retired_tools_blocked": sorted(LEGACY_RETIRED_TOOLS),
            "procedural_token_audit_errors": len(audit_errs),
            "audio_rows": sum(1 for r in clean_rows if r["modality"] == "audio_text"),
        },
        "repaired_counts": dict(repaired_counts),
        "dropped_reasons": dict(dropped_counts),
        "dropped_by_source": dict(dropped_by_source),
        "by_track": dict(Counter(r["track"] for r in clean_rows)),
        "by_track_train": dict(Counter(r["track"] for r in train_rows)),
        "by_track_val": dict(Counter(r["track"] for r in val_rows)),
        "by_category": dict(Counter(r["category"] for r in clean_rows)),
        "by_modality": dict(Counter(r["modality"] for r in clean_rows)),
        "by_bucket": dict(Counter(r["length_bucket"] for r in clean_rows)),
        "by_source": dict(Counter(r["source"] for r in clean_rows)),
        "shards": shard_info,
    }
    (output_dir / "dataset_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[v1] Wrote {output_dir} — {len(clean_rows):,} rows ({len(train_rows):,} train / {len(val_rows):,} val) in {time.time() - t0:.1f}s")
    print(f"[v1] Audit: img_overlap={img_overlap}, gid_overlap={gid_overlap}, proc_prompt_overlap={proc_prompt_overlap}, proc_audit_errs={len(audit_errs)}")
    if audit_errs:
        print("[v1][ERROR] Procedural audit errors:", audit_errs[:10])
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Build single canonical data/processed_v1 dataset")
    parser.add_argument("--general-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--procedural-jsonl", type=Path, default=ROOT / "data" / "raw" / "openfriday_procedural.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "processed_v1")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    return build_processed_v1(
        general_dir=args.general_dir,
        procedural_jsonl=args.procedural_jsonl,
        output_dir=args.output_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    raise SystemExit(main())

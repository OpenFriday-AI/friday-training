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
    estimate_lfm3_vision_tokens,
    load_eval_contamination_texts,
    normalize_tools_list,
)
from scripts.data.quarantine_loop_data import classify_row_reasons  # noqa: E402

EXCLUDED_SOURCES = frozenset({
    "friday_harness/tinsel_alpha",
    "yoonholee/terminalbench-trajectories",  # Corrupted: 0 tool defs/calls, 565/566 orphan tool turns, 529 dup IDs, $31 placeholders, null bytes
})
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


def has_legacy_tool_def(tools_json: str) -> bool:
    try:
        tools = json.loads(tools_json or "[]")
    except Exception:
        return False
    for t in tools:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        if str(fn.get("name") or "") in LEGACY_RETIRED_TOOLS:
            return True
    return False


def _norm_prompt(messages_json: str) -> str:
    try:
        msgs = json.loads(messages_json)
    except Exception:
        return ""
    for m in msgs:
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, list):
                c = " ".join(
                    str(x.get("text") or "")
                    for x in c
                    if isinstance(x, dict) and x.get("type") == "text"
                )
            if isinstance(c, str):
                # Unicode-aware normalization so CJK/Cyrillic/accented prompts are never stripped to ""
                return " ".join(re.findall(r"\w+", c.casefold()))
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
        reasons.append("excluded_source")
    if str(row.get("id") or "") in VERIFIED_10GRAM_LEAK_IDS:
        reasons.append("verified_10gram_eval_leak")
    rt = str(row.get("rendered_text") or "")
    if "\x00" in rt:
        reasons.append("null_byte")
    if has_legacy_tool_call(rt):
        reasons.append("legacy_retired_tool_call")
    if has_legacy_tool_def(str(row.get("tools_json") or "[]")):
        reasons.append("legacy_retired_tool_definition")

    # Apply deterministic TIR / empty / think-tag quarantine.
    # Note: Friday Mode system prompt contains literal example prose "<think>" / "</think>",
    # so skip rendered_think_mismatch for openfriday_friday_mode (already checked by audit_friday_tokens).
    check_balance = is_general or row.get("track") != "openfriday_friday_mode"
    reasons.extend(classify_row_reasons(row, check_rendered_think_balance=check_balance))
    return reasons


def _merge_aguvis_thought_action(msgs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
    """Merge aguvis consecutive `(assistant[thought], assistant[action])` into 1 canonical turn."""
    if (
        len(msgs) >= 2
        and msgs[-2].get("role") == "assistant"
        and msgs[-1].get("role") == "assistant"
        and not msgs[-2].get("tool_calls")
        and not msgs[-1].get("tool_calls")
    ):
        prev_m = msgs[-2]
        last_m = msgs[-1]
        thought_parts = [
            str(prev_m.get("thinking") or "").strip(),
            str(prev_m.get("content") or "").strip(),
            str(last_m.get("thinking") or "").strip(),
        ]
        merged_thinking = "\n".join(p for p in thought_parts if p)
        merged_last = {
            **last_m,
            "thinking": merged_thinking,
            "content": str(last_m.get("content") or ""),
        }
        return msgs[:-2] + [merged_last], True
    return msgs, False


_LEGACY_SWESMITH_FN_RE = re.compile(r"<function=([^>\n]+)>\s*([\s\S]*?)\s*</function>")
_LEGACY_SWESMITH_PARAM_RE = re.compile(r"<parameter=([^>\n]+)>\n?([\s\S]*?)\n?</parameter>")


def _convert_legacy_swesmith_row(
    msgs: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Convert OpenHands legacy BEGIN FUNCTION / bare `<function=...>` SWE-smith rows
    into canonical LFM3-Omni `<tools>` + `<tool_call>` + `role=tool` `<tool_response>`.
    Returns `(new_messages, new_tools)` or `None` if the row doesn't match cleanly.
    """
    if not msgs or msgs[0].get("role") != "system":
        return None
    sys_raw = str(msgs[0].get("content") or "")
    if "You have access to the following functions:" not in sys_raw:
        return None
    sys_clean = sys_raw.split("You have access to the following functions:", 1)[0].strip()
    if not sys_clean:
        sys_clean = "You are a helpful assistant that can interact with a computer to solve tasks."

    new_msgs: list[dict[str, Any]] = [{"role": "system", "content": sys_clean}]
    used_tools: set[str] = set()

    for idx, m in enumerate(msgs[1:], start=1):
        role = m.get("role")
        content = m.get("content")
        if not isinstance(content, str):
            return None
        if role == "user":
            if idx == 1:
                new_msgs.append(dict(m))
            else:
                if content.startswith("OBSERVATION:\n"):
                    obs = content[len("OBSERVATION:\n"):]
                elif content == "Your command ran successfully and did not produce any output.":
                    obs = content
                else:
                    return None
                new_msgs.append({"role": "tool", "content": obs})
        elif role == "assistant":
            if m.get("tool_calls"):
                return None
            matches = list(_LEGACY_SWESMITH_FN_RE.finditer(content))
            if len(matches) != 1:
                return None
            mt = matches[0]
            if content[mt.end():].strip():
                return None
            fname, fbody = mt.group(1), mt.group(2)
            if fname not in SWE_SMITH_TOOL_SCHEMAS:
                return None
            schema = SWE_SMITH_TOOL_SCHEMAS[fname]
            props = (schema.get("parameters") or {}).get("properties") or {}
            req = set((schema.get("parameters") or {}).get("required") or [])
            args: dict[str, Any] = {}
            for pm in _LEGACY_SWESMITH_PARAM_RE.finditer(fbody):
                pk, pv = pm.group(1), pm.group(2)
                if pk in args or pk not in props:
                    return None
                ptype = (props.get(pk) or {}).get("type")
                if ptype == "integer":
                    parsed = json.loads(pv)
                    if not (isinstance(parsed, int) and not isinstance(parsed, bool)):
                        return None
                    args[pk] = parsed
                elif ptype == "array":
                    parsed = json.loads(pv)
                    if not isinstance(parsed, list):
                        return None
                    args[pk] = parsed
                else:
                    args[pk] = pv
            if req - args.keys():
                return None
            # Reject any stray tags remaining in preamble prose
            preamble = content[:mt.start()].strip()
            for bad_tag in ("<function=", "</function>", "<parameter=", "</parameter>", "<tool_call>", "</tool_call>", "<tools>", "</tools>", "<tool_response>", "</tool_response>"):
                if bad_tag in preamble:
                    return None
            used_tools.add(fname)
            new_msgs.append({
                "role": "assistant",
                "thinking": str(m.get("thinking") or ""),
                "content": preamble,
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {"name": fname, "arguments": args},
                    }
                ],
            })
        else:
            return None

    if not used_tools:
        return None
    new_tools = [SWE_SMITH_TOOL_SCHEMAS[n] for n in sorted(used_tools)]
    return new_msgs, new_tools


def _repair_general_row(
    row: dict[str, Any],
    tokenizer: Any,
    vision_cache: dict[str, int] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Repair known ETL schema defects and sync exact LFM3 vision token counts.

    Repairs:
      - SWE-smith legacy OpenHands XML-in-prose -> canonical LFM3 `<tools>` + `<tool_call>` + `<tool_response>`
      - SWE-smith empty `tools` -> inject real `bash`, `str_replace_editor`, `submit` schemas
      - Recursive JSON Schema normalization (`int`/`float`/`dict`/`any`, bogus `enum: [None]`, dup tool names)
      - Aguvis consecutive `(assistant[thought], assistant[action])` -> 1 turn with `<think>`
      - Image rows -> exact `smart_resize` (factor=32) token_count & length_bucket
    """
    src = row["source"]
    raw_tools = json.loads(row["tools_json"] or "[]")
    msgs = json.loads(row["messages_json"] or "[]")
    tags: list[str] = []
    new_tools = raw_tools
    new_msgs = msgs
    need_rerender = False

    if src == "SWE-bench/SWE-smith-trajectories" and not raw_tools:
        converted = _convert_legacy_swesmith_row(msgs)
        if converted is not None:
            new_msgs, new_tools = converted
            tags.append("converted_legacy_swesmith_xml")
            need_rerender = True
        else:
            used = {
                str((tc.get("function") or tc).get("name") or "")
                for m in msgs
                for tc in (m.get("tool_calls") or [])
            }
            inferred = [SWE_SMITH_TOOL_SCHEMAS[n] for n in sorted(used) if n in SWE_SMITH_TOOL_SCHEMAS]
            if inferred:
                new_tools = inferred
                tags.append("repaired_swesmith_tools")
                need_rerender = True
    elif raw_tools:
        # Reject conflicting duplicate tool names (same name, different parameters schema)
        by_name: dict[str, str] = {}
        for t in raw_tools:
            fn = t.get("function", t) if isinstance(t, dict) else {}
            tname = str(fn.get("name") or "").strip()
            canon = json.dumps(fn, sort_keys=True, ensure_ascii=False)
            if tname in by_name and by_name[tname] != canon:
                raise ValueError(f"conflicting duplicate tool definition: {tname}")
            by_name[tname] = canon
        normed = normalize_tools_list(raw_tools)
        if json.dumps(normed, sort_keys=True, ensure_ascii=False) != json.dumps(raw_tools, sort_keys=True, ensure_ascii=False):
            new_tools = normed
            tags.append("repaired_tool_json_schema")
            need_rerender = True

    if src == "NousResearch/hermes-function-calling-v1" and new_msgs and new_msgs[0].get("role") == "system":
        sc = str(new_msgs[0].get("content") or "")
        if "return a json object with function name and arguments" in sc.lower() or "<tool_call>" in sc:
            clean_sys = (
                "You are a function calling AI model. You may call one or more of the provided "
                "functions to assist with the user query. Don't make assumptions about what values "
                "to plug into functions."
            )
            new_msgs = [{**new_msgs[0], "content": clean_sys}] + new_msgs[1:]
            tags.append("repaired_hermes_system_prompt")
            need_rerender = True

    if src.startswith("v4_rewrapped_highlight/"):
        fixed_hl = False
        fixed_msgs = list(new_msgs)
        for mi, m in enumerate(fixed_msgs):
            if m.get("role") == "user" and isinstance(m.get("content"), list):
                new_parts = []
                changed_u = False
                for part in m["content"]:
                    if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str) and re.search(r"\bon:\s+", part["text"]):
                        new_parts.append({**part, "text": re.sub(r"\bon:\s+", "", part["text"])})
                        changed_u = True
                    else:
                        new_parts.append(part)
                if changed_u:
                    fixed_msgs[mi] = {**m, "content": new_parts}
                    fixed_hl = True
            elif m.get("role") == "assistant" and m.get("tool_calls"):
                new_tcs = []
                changed_tc = False
                for tc in m["tool_calls"]:
                    fn = tc.get("function", tc)
                    args = fn.get("arguments") or {}
                    if fn.get("name") == "highlight" and isinstance(args.get("label"), str) and args["label"].startswith("on: "):
                        new_args = {**args, "label": args["label"][4:].strip()}
                        new_tcs.append({**tc, "function": {**fn, "arguments": new_args}} if "function" in tc else {**fn, "arguments": new_args})
                        changed_tc = True
                    else:
                        new_tcs.append(tc)
                if changed_tc:
                    fixed_msgs[mi] = {**m, "tool_calls": new_tcs}
                    fixed_hl = True
        if fixed_hl:
            new_msgs = fixed_msgs
            tags.append("repaired_highlight_on_colon")
            need_rerender = True

    if src.startswith("v4_rewrapped_microbatch/"):
        fixed_mb = False
        fixed_msgs = list(new_msgs)
        for mi, m in enumerate(fixed_msgs):
            if m.get("role") == "user" and isinstance(m.get("content"), list):
                new_parts = []
                changed_u = False
                for part in m["content"]:
                    if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                        txt = part["text"]
                        new_txt = re.sub(r"(\bUser:\s+)(Click|Tap|Press)\s+on:\s+", r"\1\2 on ", txt, flags=re.I)
                        new_txt = re.sub(r"([^\s.!?])\s+(Then type ')", r"\1. \2", new_txt)
                        if new_txt != txt:
                            new_parts.append({**part, "text": new_txt})
                            changed_u = True
                        else:
                            new_parts.append(part)
                    else:
                        new_parts.append(part)
                if changed_u:
                    fixed_msgs[mi] = {**m, "content": new_parts}
                    fixed_mb = True
        if fixed_mb:
            new_msgs = fixed_msgs
            tags.append("repaired_microbatch_punct")
            need_rerender = True

    if src == "SWE-bench/SWE-smith-trajectories":
        rid_str = str(row.get("id") or "")
        if "." in rid_str:
            pr_gid = "swesmith_pr:" + rid_str.rsplit(".", 1)[0]
            if row.get("group_id") != pr_gid:
                row = {**row, "group_id": pr_gid}
                tags.append("grouped_swesmith_by_pr")

    if src.startswith("xlangai/aguvis-stage2"):
        merged, did_merge = _merge_aguvis_thought_action(new_msgs)
        if did_merge:
            new_msgs = merged
            tags.append("merged_aguvis_thought_action")
            need_rerender = True

    if src == "SWE-bench/SWE-smith-trajectories":
        stripped_obs = 0
        normed_msgs = []
        for m in new_msgs:
            if m.get("role") == "tool" and isinstance(m.get("content"), str) and m["content"].startswith("OBSERVATION:\n"):
                normed_msgs.append({**m, "content": m["content"][len("OBSERVATION:\n"):]})
                stripped_obs += 1
            else:
                normed_msgs.append(m)
        if stripped_obs:
            new_msgs = normed_msgs
            tags.append("stripped_swesmith_obs_prefix")
            need_rerender = True

    rendered = row["rendered_text"]
    if need_rerender:
        sys_embeds_tools = (
            new_msgs
            and new_msgs[0].get("role") == "system"
            and isinstance(new_msgs[0].get("content"), str)
            and "<tools>\n" in new_msgs[0]["content"]
        )
        rendered = tokenizer.apply_chat_template(
            new_msgs,
            tools=None if sys_embeds_tools else (new_tools or None),
            tokenize=False,
            add_generation_prompt=False,
            preserve_thinking=True,
        )

    # Recompute exact token count (and sync length_bucket) whenever re-rendered OR image row
    new_tok_count = int(row["token_count"])
    if need_rerender or int(row["num_images"]) > 0:
        text_toks = len(tokenizer.encode(rendered, add_special_tokens=False))
        imgs = json.loads(row["images_json"] or "[]")
        if imgs and vision_cache is not None:
            vis_toks = sum(estimate_lfm3_vision_tokens(ROOT / im, vision_cache) for im in imgs)
            new_tok_count = text_toks - len(imgs) + vis_toks
            if new_tok_count != int(row["token_count"]) and not need_rerender:
                tags.append("resynced_image_token_count")
        else:
            new_tok_count = text_toks

    new_bucket = assign_stage3_bucket(int(new_tok_count))
    if need_rerender or new_tok_count != int(row["token_count"]) or new_bucket != row["length_bucket"]:
        row = {
            **row,
            "tools_json": json.dumps(new_tools, ensure_ascii=False),
            "messages_json": json.dumps(new_msgs, ensure_ascii=False),
            "rendered_text": rendered,
            "token_count": int(new_tok_count),
            "length_bucket": new_bucket,
        }
    return row, tags


def build_processed_v1(
    *,
    general_dir: Path,
    procedural_jsonl: Path,
    output_dir: Path,
    existing_v1_dir: Path | None = None,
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
    vision_cache: dict[str, int] = {}
    kept_general: list[dict[str, Any]] = []
    kept_proc: list[dict[str, Any]] = []
    general_input = 0
    proc_input = 0

    def _process_row(row: dict[str, Any], *, is_general: bool) -> dict[str, Any] | None:
        if is_general and row["token_count"] > max_length_general:
            dropped_counts["over_max_length_general"] += 1
            dropped_by_source[row["source"]] += 1
            return None
        reasons = _row_filter_reason(row, is_general=is_general)
        if reasons:
            for r in reasons:
                dropped_counts[r] += 1
            dropped_by_source[row["source"]] += 1
            return None
        try:
            row, rtags = _repair_general_row(row, tokenizer, vision_cache=vision_cache)
        except Exception as exc:
            dropped_counts[f"repair_render_error:{type(exc).__name__}"] += 1
            dropped_by_source[row["source"]] += 1
            return None
        for tag in rtags:
            repaired_counts[tag] += 1
        if is_general and row["token_count"] > max_length_general:
            dropped_counts["over_max_length_after_repair"] += 1
            dropped_by_source[row["source"]] += 1
            return None
        try:
            check_row(row)
        except ValueError as exc:
            dropped_counts[f"audit_reject:{exc}"] += 1
            dropped_by_source[row["source"]] += 1
            return None
        return row

    if existing_v1_dir is not None:
        print(f"[v1] Re-cleaning canonical dataset from {existing_v1_dir}")
        for p in sorted(existing_v1_dir.rglob("*.parquet")):
            tbl = pq.read_table(p)
            cols = {name: tbl[name].to_pylist() for name in tbl.column_names}
            for i in range(tbl.num_rows):
                track = str(cols["track"][i])
                is_gen = track == "general"
                if is_gen:
                    general_input += 1
                else:
                    proc_input += 1
                row = {name: cols[name][i] for name in tbl.column_names}
                row["token_count"] = int(row["token_count"])
                row["num_images"] = int(row["num_images"])
                cleaned = _process_row(row, is_general=is_gen)
                if cleaned is not None:
                    (kept_general if is_gen else kept_proc).append(cleaned)
        print(f"[v1] Existing v1: gen {general_input:,}->{len(kept_general):,}, proc {proc_input:,}->{len(kept_proc):,}")
    else:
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
                    cleaned = _process_row(row, is_general=True)
                    if cleaned is not None:
                        kept_general.append(cleaned)
            print(f"[v1] General: {general_input:,} input -> {len(kept_general):,} after hygiene filters")
        else:
            print(f"[v1][warn] General dir not found: {general_dir}")

        # 2. Load, render & audit procedural OpenFriday JSONL
        if procedural_jsonl.is_file():
            for line in procedural_jsonl.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                proc_input += 1
                rec = json.loads(line)
                if str(rec.get("source") or "") in EXCLUDED_SOURCES:
                    dropped_counts["excluded_source"] += 1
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
                cleaned = _process_row(row, is_general=False)
                if cleaned is not None:
                    kept_proc.append(cleaned)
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

    # 3b. Exact dedup across ALL rows by (dedup_key_text + tools_json)
    #     Preserves contrastive (same prompt, no tools) vs (same prompt, distractor tools) pairs
    #     while removing true redundant exact duplicates inside ToolMind / tulu3 / tool_abstention.
    combined_pre = kept_general + kept_proc
    full_dedup_keys = [
        dedup_key_text(
            {"messages": json.loads(r["messages_json"]), "images": json.loads(r["images_json"])},
            include_system=False,
        )
        + "\n__tools__:"
        + json.dumps(json.loads(r["tools_json"] or "[]"), sort_keys=True, ensure_ascii=False)
        for r in combined_pre
    ]
    all_exact_keep = set(rust_dataprep.exact_dedup_indices(full_dedup_keys))
    if len(all_exact_keep) < len(combined_pre):
        dropped_dup = len(combined_pre) - len(all_exact_keep)
        print(f"[v1] Dropped {dropped_dup} exact duplicate rows (messages+images+tools)")
        for idx in range(len(combined_pre)):
            if idx not in all_exact_keep:
                dropped_counts["exact_duplicate_row"] += 1
                dropped_by_source[combined_pre[idx]["source"]] += 1
    all_rows = [r for i, r in enumerate(combined_pre) if i in all_exact_keep]

    # 4. Combined 12-gram decontamination check across BOTH thinking + content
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
    clean_keys = [k for i, k in enumerate(all_keys) if i not in contam_12]

    # Verify unique IDs
    seen_ids: set[str] = set()
    dup_id_count = 0
    for r in clean_rows:
        if r["id"] in seen_ids:
            dup_id_count += 1
        seen_ids.add(r["id"])
    if dup_id_count:
        raise RuntimeError(f"Duplicate row IDs detected: {dup_id_count}")

    # 5. Union-Find grouped split (group_id + ALL image paths + image SHA-256 + normalized first user prompt)
    img_sha_cache: dict[str, str] = {}
    for r in clean_rows:
        if r["images_json"]:
            for im in json.loads(r["images_json"]):
                if im not in img_sha_cache:
                    fp = ROOT / im
                    img_sha_cache[im] = hashlib.sha256(fp.read_bytes()).hexdigest() if fp.is_file() else im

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
        dk_hash = hashlib.sha256(" ".join(clean_keys[idx].casefold().split()).encode("utf-8")).hexdigest()
        _bind(f"dk:{dk_hash}", idx)
        imgs = json.loads(r["images_json"]) if r["images_json"] else []
        for im in imgs:
            _bind(f"img:{im}", idx)
            _bind(f"img_sha:{img_sha_cache[im]}", idx)
        pk = _norm_prompt(r["messages_json"])
        # Only bind prompts on text-only rows: image rows are already grouped by
        # `gid`, `img`, and `img_sha`, and binding short generic GUI instructions
        # ("click on settings") percolates unrelated screenshots into a 3,500-row blob.
        if not imgs:
            if r["track"] != "general" and len(pk) >= 12:
                _bind(f"prompt:{r['track']}:{pk}", idx)
            if len(pk) >= 12:
                _bind(f"prompt_all:{pk}", idx)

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

    # Verify zero train/val image path AND SHA-256 overlap
    tr_imgs = {im for r in train_rows for im in json.loads(r["images_json"])}
    va_imgs = {im for r in val_rows for im in json.loads(r["images_json"])}
    img_overlap = len(tr_imgs & va_imgs)
    if img_overlap != 0:
        raise RuntimeError(f"Split invariant violated: train/val image overlap = {img_overlap}")

    tr_img_shas = {img_sha_cache[im] for im in tr_imgs}
    va_img_shas = {img_sha_cache[im] for im in va_imgs}
    img_sha_overlap = len(tr_img_shas & va_img_shas)
    if img_sha_overlap != 0:
        raise RuntimeError(f"Split invariant violated: train/val image SHA-256 overlap = {img_sha_overlap}")

    # Verify zero train/val group_id overlap
    tr_gids = {r["group_id"] for r in train_rows}
    va_gids = {r["group_id"] for r in val_rows}
    gid_overlap = len(tr_gids & va_gids)
    if gid_overlap != 0:
        raise RuntimeError(f"Split invariant violated: train/val group_id overlap = {gid_overlap}")

    # Verify zero train/val prompt overlap on text-only procedural/knowledge AND all text-only rows (>=12 chars)
    tr_p = {_norm_prompt(r["messages_json"]) for r in train_rows if r["track"] != "general" and not json.loads(r["images_json"])}
    va_p = {_norm_prompt(r["messages_json"]) for r in val_rows if r["track"] != "general" and not json.loads(r["images_json"])}
    tr_p.discard("")
    va_p.discard("")
    proc_prompt_overlap = len(tr_p & va_p)

    tr_p_all = {_norm_prompt(r["messages_json"]) for r in train_rows if not json.loads(r["images_json"])}
    va_p_all = {_norm_prompt(r["messages_json"]) for r in val_rows if not json.loads(r["images_json"])}
    all_prompt_overlap = len({p for p in (tr_p_all & va_p_all) if len(p) >= 12})
    if all_prompt_overlap != 0:
        raise RuntimeError(f"Split invariant violated: train/val text-only user prompt overlap = {all_prompt_overlap}")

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
            "train_val_image_sha256_overlap": img_sha_overlap,
            "train_val_group_id_overlap": gid_overlap,
            "train_val_procedural_prompt_overlap": proc_prompt_overlap,
            "train_val_all_prompt_overlap": all_prompt_overlap,
            "duplicate_ids": dup_id_count,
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
    parser.add_argument("--existing-v1-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    return build_processed_v1(
        general_dir=args.general_dir,
        procedural_jsonl=args.procedural_jsonl,
        output_dir=args.output_dir,
        existing_v1_dir=args.existing_v1_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    raise SystemExit(main())

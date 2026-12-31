#!/usr/bin/env python3
"""
Milestone 1 Data Preparation Pipeline for LFM3-Omni-2B Recurrent-Depth SFT.

Pipeline stages:
  1. Normalize all 15 raw sources into canonical LFM3-Omni-2B records (docs/lfm3_schema.md).
  2. Strict schema validation in Rust (rust_dataprep.validate_lfm3_batch).
  3. Zero-contamination filtering in Rust against OpenFriday eval benchmarks.
  4. Deterministic SHA-256 exact dedup + MinHash LSH near-duplicate removal in Rust.
  5. Exact LFM3-Omni-2B chat-template rendering + text & vision token counting.
  6. Safe prefix trimming (ending on assistant turn) for >8192-token multi-turn trajectories.
  7. Stratified train/val split + length-bucketed Parquet shard export:
       data/processed/train/bucket_le_1k.parquet
       data/processed/train/bucket_1k_2k.parquet
       data/processed/train/bucket_2k_4k.parquet
       data/processed/train/bucket_4k_8k.parquet
       data/processed/val/val.parquet
       data/processed/dataset_report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import rust_dataprep
from PIL import Image
from transformers import AutoTokenizer


SEED = 42
MAX_TOKENS = 8192
VAL_RATIO = 0.03

GUI_CLICK_TOOL = [
    {
        "name": "click",
        "description": "Click on a UI element at normalized (x, y) coordinates in [0, 1000].",
        "parameters": {
            "type": "object",
            "properties": {
                "x": {"type": "integer", "description": "Horizontal coordinate in [0, 1000]"},
                "y": {"type": "integer", "description": "Vertical coordinate in [0, 1000]"},
            },
            "required": ["x", "y"],
        },
    }
]

THINK_RE = re.compile(r"^\s*<think>(.*?)</think>\s*", re.DOTALL)
HERMES_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
HERMES_TOOLS_RE = re.compile(r"<tools>\s*(.*?)\s*</tools>", re.DOTALL)
TOOL_RESP_RE = re.compile(r"^\s*<tool_response>\s*(.*?)\s*</tool_response>\s*$", re.DOTALL)


def split_think(text: str) -> tuple[str, str]:
    """Extract leading <think>...</think> block if present."""
    if not text:
        return "", ""
    m = THINK_RE.match(text)
    if m:
        return m.group(1).strip(), text[m.end() :].strip()
    return "", text.strip()


def ensure_dict_args(raw_args: Any) -> dict[str, Any] | None:
    """Coerce tool call arguments to a Python dict (required by LFM3 chat_template.jinja)."""
    if raw_args is None or raw_args == "":
        return {}
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        s = raw_args.strip()
        if not s or s == "null":
            return {}
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return None
    return None


def _map_json_schema_type(raw_type: str) -> str:
    t = raw_type.strip().lower()
    if any(k in t for k in ("int", "integer")):
        return "integer"
    if any(k in t for k in ("float", "double", "number")):
        return "number"
    if "bool" in t:
        return "boolean"
    if any(k in t for k in ("list", "array", "tuple", "set")):
        return "array"
    if any(k in t for k in ("dict", "object", "map")):
        return "object"
    return "string"


def _normalize_schema_node(node: Any) -> Any:
    """Recursively normalize JSON Schema node types (`int`->`integer`, `float`->`number`, `dict`->`object`, drop `any`)."""
    if not isinstance(node, dict):
        return node
    out = dict(node)
    if "enum" in out:
        ev = out["enum"]
        if ev is None or ev == [] or ev == [None]:
            out.pop("enum", None)
    if "type" in out:
        raw_t = out["type"]
        if isinstance(raw_t, str):
            tl = raw_t.strip().lower()
            if tl in ("any", ""):
                out.pop("type", None)
            elif tl not in ("string", "integer", "number", "boolean", "array", "object", "null"):
                out["type"] = _map_json_schema_type(tl)
        elif isinstance(raw_t, list):
            norm_list: list[str] = []
            for item in raw_t:
                if not isinstance(item, str):
                    continue
                il = item.strip().lower()
                if il in ("any", ""):
                    norm_list = []
                    break
                mapped = il if il in ("string", "integer", "number", "boolean", "array", "object", "null") else _map_json_schema_type(il)
                if mapped not in norm_list:
                    norm_list.append(mapped)
            if norm_list:
                out["type"] = norm_list[0] if len(norm_list) == 1 else norm_list
            else:
                out.pop("type", None)
    if isinstance(out.get("properties"), dict):
        out["properties"] = {
            k: _normalize_schema_node(v) for k, v in out["properties"].items()
        }
    if isinstance(out.get("items"), dict):
        out["items"] = _normalize_schema_node(out["items"])
    for comb in ("anyOf", "oneOf", "allOf"):
        if isinstance(out.get(comb), list):
            out[comb] = [_normalize_schema_node(sub) for sub in out[comb]]
    return out


def normalize_parameters_schema(params: Any) -> dict[str, Any]:
    """Normalize tool `parameters` to standard JSON Schema `{type: 'object', properties, required}`."""
    if not isinstance(params, dict):
        return {"type": "object", "properties": {}}
    # Already JSON-Schema shaped (has a dict `properties` field)
    if isinstance(params.get("properties"), dict):
        out = _normalize_schema_node(params)
        raw_t = str(out.get("type") or "object").strip().lower()
        out["type"] = "object" if raw_t in ("dict", "object", "") else _map_json_schema_type(raw_t)
        return out
    if not params:
        return {"type": "object", "properties": {}}
    # Flat RapidAPI-style dict (e.g. xLAM: {"arg": {"type": "int, optional", "description": ..., "default": ...}})
    if all(isinstance(v, dict) for v in params.values()):
        props: dict[str, Any] = {}
        required: list[str] = []
        for pname, spec in params.items():
            raw_t = str(spec.get("type") or "string")
            prop: dict[str, Any] = {"type": _map_json_schema_type(raw_t)}
            if spec.get("description"):
                prop["description"] = str(spec["description"])
            if "default" in spec and spec["default"] != "":
                prop["default"] = spec["default"]
            props[pname] = prop
            if "optional" not in raw_t.lower() and "default" not in spec:
                required.append(pname)
        out = {"type": "object", "properties": props}
        if required:
            out["required"] = required
        return out
    return {"type": "object", "properties": {}}


def normalize_tool_def(tool: Any) -> dict[str, Any] | None:
    if isinstance(tool, str):
        try:
            tool = json.loads(tool)
        except Exception:
            return None
    if not isinstance(tool, dict):
        return None
    fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
    name = fn.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    out: dict[str, Any] = {"name": name.strip()}
    if fn.get("description"):
        out["description"] = str(fn["description"])
    if fn.get("parameters") is not None:
        out["parameters"] = normalize_parameters_schema(fn["parameters"])
    else:
        out["parameters"] = {"type": "object", "properties": {}}
    return out


def normalize_tools_list(raw_tools: Any) -> list[dict[str, Any]]:
    if raw_tools is None:
        return []
    if isinstance(raw_tools, str):
        s = raw_tools.strip()
        if not s:
            return []
        try:
            raw_tools = json.loads(s)
        except Exception:
            # Try line-delimited JSON objects
            out = []
            for line in s.splitlines():
                line = line.strip()
                if line:
                    t = normalize_tool_def(line)
                    if t:
                        out.append(t)
            return out
    if isinstance(raw_tools, dict):
        t = normalize_tool_def(raw_tools)
        return [t] if t else []
    if isinstance(raw_tools, list):
        out = []
        seen_names: set[str] = set()
        for item in raw_tools:
            t = normalize_tool_def(item)
            if t and t["name"] not in seen_names:
                seen_names.add(t["name"])
                out.append(t)
        return out
    return []


def normalize_tool_calls(raw_tcs: Any) -> list[dict[str, Any]] | None:
    if not raw_tcs:
        return []
    if isinstance(raw_tcs, str):
        try:
            raw_tcs = json.loads(raw_tcs)
        except Exception:
            return None
    if isinstance(raw_tcs, dict):
        raw_tcs = [raw_tcs]
    if not isinstance(raw_tcs, list):
        return None
    cleaned = []
    for tc in raw_tcs:
        if not isinstance(tc, dict):
            return None
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            return None
        args = ensure_dict_args(fn.get("arguments"))
        if args is None:
            return None
        cleaned.append({"function": {"name": name.strip(), "arguments": args}})
    return cleaned


def strip_tool_response_tags(text: str) -> str:
    m = TOOL_RESP_RE.match(text or "")
    return m.group(1) if m else (text or "")


def trim_to_last_assistant(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    while messages and messages[-1]["role"] != "assistant":
        messages.pop()
    return messages


def make_record(
    rec_id: str,
    source: str,
    category: str,
    modality: str,
    tools: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    images: list[str] | None = None,
) -> dict[str, Any] | None:
    messages = trim_to_last_assistant(list(messages))
    if not messages:
        return None
    return {
        "id": rec_id,
        "source": source,
        "category": category,
        "modality": modality,
        "tools": tools,
        "messages": messages,
        "images": images or [],
    }


# =========================================================================
# Per-dataset normalizers
# =========================================================================

def normalize_openai_messages(raw_msgs: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    msgs: list[dict[str, Any]] = []
    for m in raw_msgs:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role in ("human", "user"):
            role = "user"
        elif role in ("gpt", "assistant", "model"):
            role = "assistant"
        elif role in ("tool", "function", "observation"):
            role = "tool"
        elif role == "system":
            role = "system"
        else:
            continue

        raw_content = m.get("content")
        if isinstance(raw_content, list):
            # Flatten text-only content blocks (Anthropic/OpenAI style)
            text_parts = []
            for part in raw_content:
                if isinstance(part, str):
                    text_parts.append(part)
                elif isinstance(part, dict) and part.get("type") == "text":
                    text_parts.append(str(part.get("text") or ""))
            content = "\n".join(p for p in text_parts if p)
        elif raw_content is None:
            content = ""
        else:
            content = str(raw_content)

        if role == "assistant":
            thinking = str(
                m.get("thinking")
                or m.get("reasoning")
                or m.get("reasoning_content")
                or ""
            ).strip()
            t_extracted, content = split_think(content)
            if t_extracted and not thinking:
                thinking = t_extracted
            tcs = normalize_tool_calls(m.get("tool_calls"))
            if tcs is None:
                return None
            # Also check if Hermes JSON <tool_call> tags are inside content
            if not tcs and "<tool_call>" in content:
                parsed_tcs = []
                for match in HERMES_TOOL_CALL_RE.findall(content):
                    tc_list = normalize_tool_calls(match)
                    if not tc_list:
                        return None
                    parsed_tcs.extend(tc_list)
                tcs = parsed_tcs
                content = HERMES_TOOL_CALL_RE.sub("", content).strip()

            msg_out: dict[str, Any] = {"role": "assistant", "thinking": thinking, "content": content}
            if tcs:
                msg_out["tool_calls"] = tcs
            msgs.append(msg_out)
        elif role == "tool":
            msgs.append({"role": "tool", "content": strip_tool_response_tags(content)})
        else:
            msgs.append({"role": role, "content": content})
    return msgs


def normalize_sharegpt_tool_convs(
    raw_convs: list[dict[str, Any]],
    explicit_tools: Any = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    tools = normalize_tools_list(explicit_tools)
    msgs: list[dict[str, Any]] = []
    for turn in raw_convs:
        if not isinstance(turn, dict):
            continue
        frm = turn.get("from", turn.get("role", ""))
        val = str(turn.get("value", turn.get("content", "")) or "")
        if frm == "system":
            m = HERMES_TOOLS_RE.search(val)
            if m:
                if not tools:
                    tools = normalize_tools_list(m.group(1))
                val = HERMES_TOOLS_RE.sub("", val).strip()
            if val:
                msgs.append({"role": "system", "content": val})
        elif frm in ("human", "user"):
            msgs.append({"role": "user", "content": val})
        elif frm in ("tool", "function", "observation"):
            msgs.append({"role": "tool", "content": strip_tool_response_tags(val)})
        elif frm in ("gpt", "assistant"):
            thinking, content = split_think(val)
            tcs = []
            if "<tool_call>" in content:
                for match in HERMES_TOOL_CALL_RE.findall(content):
                    parsed = normalize_tool_calls(match)
                    if not parsed:
                        return None
                    tcs.extend(parsed)
                content = HERMES_TOOL_CALL_RE.sub("", content).strip()
            msg_out: dict[str, Any] = {"role": "assistant", "thinking": thinking, "content": content}
            if tcs:
                msg_out["tool_calls"] = tcs
            msgs.append(msg_out)
    return tools, msgs


def load_tool_calling_sources(raw_root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    # 1. ToolMind
    p = raw_root / "tool_calling/toolmind/samples.jsonl"
    if p.exists():
        for idx, line in enumerate(p.open(encoding="utf-8")):
            row = json.loads(line)
            tools = normalize_tools_list(row.get("tools"))
            msgs = normalize_openai_messages(row.get("conversations") or [])
            if msgs:
                rec = make_record(f"toolmind_{idx}", "Nanbeige/ToolMind", "tool_calling", "text", tools, msgs)
                if rec:
                    records.append(rec)

    # 2. AgentForge Multi-turn (error recovery)
    p = raw_root / "tool_calling/agentforge_multiturn/samples.jsonl"
    if p.exists():
        for idx, line in enumerate(p.open(encoding="utf-8")):
            row = json.loads(line)
            tools = normalize_tools_list(row.get("tools"))
            convs = row.get("conversations")
            if isinstance(convs, str):
                try:
                    convs = json.loads(convs)
                except Exception:
                    continue
            msgs = normalize_openai_messages(convs or [])
            if msgs:
                rec = make_record(
                    f"agentforge_{row.get('id', idx)}",
                    "voxozi/agentforge-multiturn-toolcall",
                    "tool_calling",
                    "text",
                    tools,
                    msgs,
                )
                if rec:
                    records.append(rec)

    # 3. tool-calls-multiturn
    p = raw_root / "tool_calling/tool_calls_multiturn/samples.jsonl"
    if p.exists():
        for idx, line in enumerate(p.open(encoding="utf-8")):
            row = json.loads(line)
            res = normalize_sharegpt_tool_convs(row.get("conversations") or [])
            if res:
                tools, msgs = res
                rec = make_record(
                    f"tcm_{row.get('id', idx)}",
                    "interstellarninja/tool-calls-multiturn",
                    "tool_calling",
                    "text",
                    tools,
                    msgs,
                )
                if rec:
                    records.append(rec)

    # 4. Salesforce xLAM 60k
    p = raw_root / "tool_calling/xlam_60k/samples.jsonl"
    if p.exists():
        for idx, line in enumerate(p.open(encoding="utf-8")):
            row = json.loads(line)
            tools = normalize_tools_list(row.get("tools"))
            tcs = normalize_tool_calls(row.get("answers"))
            query = str(row.get("query") or "").strip()
            if tools and tcs and query:
                msgs = [
                    {"role": "user", "content": query},
                    {"role": "assistant", "thinking": "", "content": "", "tool_calls": tcs},
                ]
                rec = make_record(
                    f"xlam_{row.get('id', idx)}",
                    "Salesforce/xlam-function-calling-60k",
                    "tool_calling",
                    "text",
                    tools,
                    msgs,
                )
                if rec:
                    records.append(rec)

    # 5. Hermes Function Calling v1
    p = raw_root / "tool_calling/hermes_fc_v1/samples.jsonl"
    if p.exists():
        for idx, line in enumerate(p.open(encoding="utf-8")):
            row = json.loads(line)
            res = normalize_sharegpt_tool_convs(row.get("conversations") or [], row.get("tools"))
            if res:
                tools, msgs = res
                rec = make_record(
                    f"hermes_{row.get('id', idx)}",
                    "NousResearch/hermes-function-calling-v1",
                    "tool_calling",
                    "text",
                    tools,
                    msgs,
                )
                if rec:
                    records.append(rec)

    return records


SWE_SMITH_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "bash": {
        "name": "bash",
        "description": "Execute a bash command inside the repository workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to run."},
            },
            "required": ["command"],
        },
    },
    "str_replace_editor": {
        "name": "str_replace_editor",
        "description": "View, create, or edit files using string replacement or insertion.",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "One of view, create, str_replace, insert, undo_edit."},
                "path": {"type": "string", "description": "Absolute path to file or directory."},
                "file_text": {"type": "string", "description": "File content for create."},
                "old_str": {"type": "string", "description": "Exact text to replace."},
                "new_str": {"type": "string", "description": "Replacement text."},
                "insert_line": {"type": "integer", "description": "Line number for insert."},
                "view_range": {"type": "array", "description": "Optional [start, end] line range for view."},
            },
            "required": ["command", "path"],
        },
    },
    "submit": {
        "name": "submit",
        "description": "Submit the current repository patch when the task is complete.",
        "parameters": {"type": "object", "properties": {}},
    },
}


def load_terminal_coding_sources(raw_root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    # 1. SWE-smith trajectories (resolved == True only!)
    p = raw_root / "terminal_coding/swe_smith_trajectories/samples.jsonl"
    if p.exists():
        for idx, line in enumerate(p.open(encoding="utf-8")):
            row = json.loads(line)
            if not row.get("resolved"):
                continue
            raw_msgs = row.get("messages")
            if isinstance(raw_msgs, str):
                try:
                    raw_msgs = json.loads(raw_msgs)
                except Exception:
                    continue
            msgs = normalize_openai_messages(raw_msgs or [])
            if msgs:
                used = {
                    str((tc.get("function") or tc).get("name") or "")
                    for m in msgs
                    for tc in (m.get("tool_calls") or [])
                }
                swe_tools = [SWE_SMITH_TOOL_SCHEMAS[n] for n in sorted(used) if n in SWE_SMITH_TOOL_SCHEMAS]
                rec = make_record(
                    f"swesmith_{row.get('traj_id', idx)}",
                    "SWE-bench/SWE-smith-trajectories",
                    "terminal_coding",
                    "text",
                    swe_tools,
                    msgs,
                )
                if rec:
                    records.append(rec)

    # 2. Terminal-Bench trajectories (reward > 0 and valid steps)
    p = raw_root / "terminal_coding/terminalbench_trajectories/samples.jsonl"
    if p.exists():
        for idx, line in enumerate(p.open(encoding="utf-8")):
            row = json.loads(line)
            if (row.get("reward") or 0) <= 0:
                continue
            raw_steps = row.get("steps")
            if not raw_steps or raw_steps == "null":
                continue
            if isinstance(raw_steps, str):
                try:
                    raw_steps = json.loads(raw_steps)
                except Exception:
                    continue
            if not isinstance(raw_steps, list):
                continue
            msgs: list[dict[str, Any]] = []
            for st in raw_steps:
                if not isinstance(st, dict):
                    continue
                src = str(st.get("src") or "").lower()
                text = str(st.get("msg") or "").strip()
                if src == "system" and text and len(text) > 10:
                    msgs.append({"role": "system", "content": text})
                elif src in ("user", "human") and text:
                    msgs.append({"role": "user", "content": text})
                elif src in ("agent", "assistant"):
                    thinking, content = split_think(text)
                    tcs = normalize_tool_calls(st.get("tools")) or []
                    if content or thinking or tcs:
                        m_out: dict[str, Any] = {"role": "assistant", "thinking": thinking, "content": content}
                        if tcs:
                            m_out["tool_calls"] = tcs
                        msgs.append(m_out)
                    obs = st.get("obs")
                    if obs:
                        obs_str = json.dumps(obs, ensure_ascii=False) if not isinstance(obs, str) else obs
                        msgs.append({"role": "tool", "content": obs_str})
            if msgs:
                trial_id = str(row.get("trial_id") or "").strip() or str(idx)
                rec = make_record(
                    f"tbench_{trial_id}",
                    "yoonholee/terminalbench-trajectories",
                    "terminal_coding",
                    "text",
                    [],
                    msgs,
                )
                if rec:
                    records.append(rec)

    # 3. LiteCoder Terminal
    p = raw_root / "terminal_coding/litecoder_terminal/samples.jsonl"
    if p.exists():
        for idx, line in enumerate(p.open(encoding="utf-8")):
            row = json.loads(line)
            res = normalize_sharegpt_tool_convs(row.get("conversations") or [])
            if res:
                tools, msgs = res
                rec = make_record(
                    f"litecoder_{row.get('id', idx)}",
                    "Lite-Coder/LiteCoder-SFT-Terminal-preview",
                    "terminal_coding",
                    "text",
                    tools,
                    msgs,
                )
                if rec:
                    records.append(rec)

    return records


def load_assistant_replay_sources(raw_root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []

    for ds_name, repo_label in [
        ("smoltalk2_think", "HuggingFaceTB/smoltalk2#think"),
        ("smoltalk2_fast", "HuggingFaceTB/smoltalk2#fast"),
        ("tulu3_sft", "allenai/tulu-3-sft-mixture"),
    ]:
        p = raw_root / f"assistant_replay/{ds_name}/samples.jsonl"
        if not p.exists():
            continue
        for idx, line in enumerate(p.open(encoding="utf-8")):
            row = json.loads(line)
            msgs = normalize_openai_messages(row.get("messages") or [])
            if msgs:
                rec = make_record(
                    f"{ds_name}_{row.get('id', idx)}",
                    repo_label,
                    "assistant_replay",
                    "text",
                    [],
                    msgs,
                )
                if rec:
                    records.append(rec)

    # Nemotron Math Think
    p = raw_root / "assistant_replay/nemotron_math_think/samples.jsonl"
    if p.exists():
        for idx, line in enumerate(p.open(encoding="utf-8")):
            row = json.loads(line)
            inp = row.get("input") or []
            out = str(row.get("output") or "")
            msgs = normalize_openai_messages(inp) or []
            thinking, content = split_think(out)
            if msgs and (content or thinking):
                msgs.append({"role": "assistant", "thinking": thinking, "content": content})
                rec = make_record(
                    f"nemotron_math_{idx}",
                    "nvidia/Llama-Nemotron-Post-Training-Dataset#math",
                    "assistant_replay",
                    "text",
                    [],
                    msgs,
                )
                if rec:
                    records.append(rec)

    return records


def extract_zip_subset(zip_path: Path, needed_names: set[str], dest_dir: Path) -> dict[str, Path]:
    """Extract only the requested filenames from a zip archive (matched by basename or full member path)."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    resolved: dict[str, Path] = {}
    # Check already extracted first
    remaining = set()
    for name in needed_names:
        out = dest_dir / Path(name).name
        if out.exists() and out.stat().st_size > 0:
            resolved[name] = out
        else:
            remaining.add(name)

    if not remaining:
        return resolved

    by_basename = {Path(n).name: n for n in remaining}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            bname = Path(info.filename).name
            orig_key = None
            if info.filename in remaining:
                orig_key = info.filename
            elif bname in by_basename:
                orig_key = by_basename[bname]
            if orig_key is not None:
                out_path = dest_dir / bname
                with zf.open(info, "r") as src, out_path.open("wb") as dst:
                    dst.write(src.read())
                resolved[orig_key] = out_path
                remaining.discard(orig_key)
                if not remaining:
                    break
    return resolved


def load_gui_sources(raw_root: Path, base_dir: Path, seed: int) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    rng = random.Random(seed)
    img_size_cache: dict[str, tuple[int, int]] = {}

    def get_img_size(path: Path) -> tuple[int, int] | None:
        key = str(path)
        if key in img_size_cache:
            return img_size_cache[key]
        try:
            with Image.open(path) as im:
                sz = im.size  # (W, H)
            img_size_cache[key] = sz
            return sz
        except Exception:
            return None

    # 1. GroundCUA (4,000 desktop grounding records + 1,012 local PNGs)
    p = raw_root / "computer_use_gui/groundcua/samples.jsonl"
    if p.exists():
        for idx, line in enumerate(p.open(encoding="utf-8")):
            row = json.loads(line)
            rel_img = row.get("local_image_path")
            if not rel_img:
                continue
            abs_img = base_dir / rel_img
            sz = get_img_size(abs_img)
            bbox = row.get("bbox")
            if not sz or not isinstance(bbox, list) or len(bbox) != 4:
                continue
            w, h = sz
            if w <= 0 or h <= 0:
                continue
            cx = int(round(((bbox[0] + bbox[2]) / 2.0) / w * 1000.0))
            cy = int(round(((bbox[1] + bbox[3]) / 2.0) / h * 1000.0))
            cx = max(0, min(1000, cx))
            cy = max(0, min(1000, cy))

            all_instr = row.get("all_instructions") or {}
            instr = (
                all_instr.get("general_instruction")
                or all_instr.get("functional_instruction")
                or row.get("instruction")
                or all_instr.get("simple_instruction")
                or f"Click on {row.get('text', 'the target element')}."
            )
            desc = str(all_instr.get("description") or "").strip()
            thinking = desc if desc else f"The target element is located at ({cx}, {cy})."

            msgs = [
                {
                    "role": "system",
                    "content": "You are a desktop computer-use agent. Use the click tool with normalized coordinates in [0, 1000].",
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": str(instr).strip()},
                    ],
                },
                {
                    "role": "assistant",
                    "thinking": thinking,
                    "content": "",
                    "tool_calls": [{"function": {"name": "click", "arguments": {"x": cx, "y": cy}}}],
                },
            ]
            rec = make_record(
                f"groundcua_{idx}",
                "ServiceNow/GroundCUA",
                "computer_use_gui",
                "image_text",
                GUI_CLICK_TOOL,
                msgs,
                images=[rel_img],
            )
            if rec:
                records.append(rec)

    # 2. OS-Atlas Linux desktop (sample 2,400 from linux_splited.json + linux_images.zip)
    oa_dir = raw_root / "computer_use_gui/os_atlas_linux/files/desktop_domain"
    oa_json = oa_dir / "linux_splited.json"
    oa_zip = oa_dir / "linux_images.zip"
    if oa_json.exists() and oa_zip.exists():
        oa_data = json.loads(oa_json.read_text(encoding="utf-8"))
        rng.shuffle(oa_data)
        # Take up to 2,400 element grounding examples across ~800 unique Linux screenshots
        oa_candidates: list[tuple[str, dict[str, Any]]] = []
        needed_oa_imgs: set[str] = set()
        for item in oa_data:
            if len(oa_candidates) >= 2400:
                break
            fname = item.get("img_filename")
            elems = item.get("elements") or []
            if not fname or not elems:
                continue
            rng.shuffle(elems)
            for el in elems[:3]:
                if len(oa_candidates) >= 2400:
                    break
                if el.get("instruction") and isinstance(el.get("bbox"), list) and len(el["bbox"]) == 4:
                    oa_candidates.append((fname, el))
                    needed_oa_imgs.add(fname)

        print(f"    -> extracting {len(needed_oa_imgs)} Linux screenshots from OS-Atlas zip ...")
        extracted = extract_zip_subset(oa_zip, needed_oa_imgs, oa_dir.parent / "extracted_images")
        for idx, (fname, el) in enumerate(oa_candidates):
            img_path = extracted.get(fname)
            if not img_path or not get_img_size(img_path):
                continue
            bbox = el["bbox"]
            cx = int(round(((bbox[0] + bbox[2]) / 2.0) * 1000.0))
            cy = int(round(((bbox[1] + bbox[3]) / 2.0) * 1000.0))
            cx = max(0, min(1000, cx))
            cy = max(0, min(1000, cy))
            instr = f"Click on: {str(el['instruction']).strip()}"
            rel_img = str(img_path.relative_to(base_dir))
            msgs = [
                {
                    "role": "system",
                    "content": "You are a Linux desktop computer-use agent. Use the click tool with normalized coordinates in [0, 1000].",
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": instr},
                    ],
                },
                {
                    "role": "assistant",
                    "thinking": f"Located '{el['instruction']}' ({el.get('data_type', 'element')}) at ({cx}, {cy}).",
                    "content": "",
                    "tool_calls": [{"function": {"name": "click", "arguments": {"x": cx, "y": cy}}}],
                },
            ]
            rec = make_record(
                f"osatlas_linux_{idx}",
                "OS-Copilot/OS-Atlas-data#linux",
                "computer_use_gui",
                "image_text",
                GUI_CLICK_TOOL,
                msgs,
                images=[rel_img],
            )
            if rec:
                records.append(rec)

    # 3. Aguvis Stage 2 Web (mind2web-l3 + miniwob-l3 -> 3,200 samples)
    ag_dir = raw_root / "computer_use_gui/aguvis_stage2_web/files"
    for split_name, json_name, zip_name, target_n in [
        ("mind2web", "mind2web-l3.json", "mind2web.zip", 2200),
        ("miniwob", "miniwob-l3.json", "miniwob.zip", 1000),
    ]:
        jpath = ag_dir / json_name
        zpath = ag_dir / zip_name
        if not (jpath.exists() and zpath.exists()):
            continue
        data = json.loads(jpath.read_text(encoding="utf-8"))
        rng.shuffle(data)
        chosen = data[:target_n]
        needed_imgs = {str(r["image"]) for r in chosen if r.get("image")}
        print(f"    -> extracting {len(needed_imgs)} screenshots from Aguvis {zip_name} ...")
        extracted = extract_zip_subset(zpath, needed_imgs, ag_dir / f"extracted_{split_name}")

        for idx, row in enumerate(chosen):
            img_name = str(row.get("image") or "")
            img_path = extracted.get(img_name)
            if not img_path or not get_img_size(img_path):
                continue
            rel_img = str(img_path.relative_to(base_dir))
            convs = row.get("conversations") or []
            msgs: list[dict[str, Any]] = []
            img_attached = False
            for turn in convs:
                frm = turn.get("from", "")
                val = str(turn.get("value", "") or "").strip()
                if frm == "system":
                    msgs.append({"role": "system", "content": val})
                elif frm == "human":
                    clean_text = val.replace("<image>", "").strip()
                    if not img_attached:
                        msgs.append(
                            {
                                "role": "user",
                                "content": [
                                    {"type": "image"},
                                    {"type": "text", "text": clean_text},
                                ],
                            }
                        )
                        img_attached = True
                    else:
                        msgs.append({"role": "user", "content": clean_text})
                elif frm == "gpt":
                    # Aguvis L3 format has "Thought: ...\nAction: ..."
                    thinking = ""
                    content = val
                    if "Thought:" in val and "Action:" in val:
                        parts = val.split("Action:", 1)
                        thinking = parts[0].replace("Thought:", "").strip()
                        content = parts[1].strip()
                    msgs.append({"role": "assistant", "thinking": thinking, "content": content})
            if img_attached and msgs:
                rec = make_record(
                    f"aguvis_{split_name}_{idx}",
                    f"xlangai/aguvis-stage2#{split_name}",
                    "computer_use_gui",
                    "image_text",
                    [],
                    msgs,
                    images=[rel_img],
                )
                if rec:
                    records.append(rec)

    return records


# =========================================================================
# Token counting (text + LFM3-Omni-2B vision token geometry)
# =========================================================================

def estimate_lfm3_vision_tokens(img_path: Path, size_cache: dict[str, int]) -> int:
    """Exact Lfm3VlImageProcessor vision token count using smart_resize (factor=32)."""
    key = str(img_path)
    if key in size_cache:
        return size_cache[key]
    try:
        with Image.open(img_path) as im:
            w, h = im.size
    except Exception:
        return 0
    if w <= 0 or h <= 0:
        return 0
    factor = 32  # patch_size=16 * merge_size=2
    min_pixels = 65536
    max_pixels = 2097152
    h_bar = max(factor, round(h / factor) * factor)
    w_bar = max(factor, round(w / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((h * w) / max_pixels)
        h_bar = max(factor, math.floor(h / beta / factor) * factor)
        w_bar = max(factor, math.floor(w / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        h_bar = math.ceil(h * beta / factor) * factor
        w_bar = math.ceil(w * beta / factor) * factor
    tokens = (h_bar // factor) * (w_bar // factor)
    size_cache[key] = tokens
    return tokens


def render_and_count(
    rec: dict[str, Any],
    tokenizer: Any,
    base_dir: Path,
    vision_cache: dict[str, int],
) -> tuple[str, int] | None:
    """Render via LFM3 chat_template.jinja and return (rendered_text, total_tokens)."""
    try:
        rendered = tokenizer.apply_chat_template(
            rec["messages"],
            tools=rec["tools"] or None,
            tokenize=False,
            add_generation_prompt=False,
            preserve_thinking=True,
        )
    except Exception:
        return None
    text_tokens = len(tokenizer.encode(rendered, add_special_tokens=False))
    vis_tokens = sum(
        estimate_lfm3_vision_tokens(base_dir / img_rel, vision_cache)
        for img_rel in rec["images"]
    )
    # Each <|image|> placeholder token is replaced in-place by its merged vision tokens
    return rendered, text_tokens - len(rec["images"]) + vis_tokens


def fit_within_max_tokens(
    rec: dict[str, Any],
    tokenizer: Any,
    base_dir: Path,
    vision_cache: dict[str, int],
    max_tokens: int,
) -> tuple[dict[str, Any], str, int] | None:
    """Keep full conversation if <= max_tokens; otherwise safely trim multi-turn prefix ending on assistant."""
    res = render_and_count(rec, tokenizer, base_dir, vision_cache)
    if res is None:
        return None
    rendered, tok_count = res
    if tok_count <= max_tokens:
        return rec, rendered, tok_count

    # For text-only multi-turn trajectories, binary-search the longest valid prefix ending on assistant
    if rec["images"] or len(rec["messages"]) <= 3:
        return None

    msgs = rec["messages"]
    # Candidate cut lengths (exclusive end index) where msgs[cut-1]["role"] == "assistant"
    # and at least one "user" turn exists in msgs[:cut]
    cuts: list[int] = []
    seen_user = False
    for idx, m in enumerate(msgs):
        if m["role"] == "user":
            seen_user = True
        elif m["role"] == "assistant" and seen_user and idx + 1 < len(msgs):
            cuts.append(idx + 1)

    if not cuts:
        return None

    lo, hi = 0, len(cuts) - 1
    best: tuple[dict[str, Any], str, int] | None = None
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = dict(rec, messages=list(msgs[: cuts[mid]]))
        res = render_and_count(candidate, tokenizer, base_dir, vision_cache)
        if res is not None and res[1] <= max_tokens:
            best = (candidate, res[0], res[1])
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def load_option_b_sources(raw_root: Path, base_dir: Path) -> list[dict[str, Any]]:
    """Load Option B targeted augmentation datasets (tool abstention, science CoT, dense desktop GUI)."""
    opt_b_dir = raw_root / "option_b"
    if not opt_b_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []

    for fname in (
        "tool_abstention_hardneg.jsonl",
        "nemotron_science_think.jsonl",
        "desktop_gui_dense_extra.jsonl",
    ):
        p = opt_b_dir / fname
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                src = str(row.get("source") or f"option_b/{fname}")
                cat = str(row.get("category") or "assistant_replay")
                mod = str(row.get("modality") or "text")
                tools = normalize_tools_list(row.get("tools") or [])
                raw_imgs = row.get("images") or []
                rel_imgs: list[str] = []
                for im in raw_imgs:
                    imp = Path(str(im))
                    if not imp.is_absolute():
                        imp = base_dir / imp
                    if imp.is_file():
                        try:
                            rel_imgs.append(str(imp.relative_to(base_dir)))
                        except ValueError:
                            rel_imgs.append(str(imp))
                if mod == "image_text" and not rel_imgs:
                    continue

                norm_msgs: list[dict[str, Any]] = []
                for m in row.get("messages") or []:
                    role = m.get("role")
                    if role not in ("system", "user", "assistant", "tool"):
                        continue
                    c = m.get("content", "")
                    if mod == "image_text" and role == "user" and isinstance(c, str):
                        clean_txt = c.replace("<|vision_start|><|image|><|vision_end|>", "").strip()
                        norm_msgs.append({
                            "role": "user",
                            "content": [{"type": "image"}, {"type": "text", "text": clean_txt}],
                        })
                    elif role == "assistant" and isinstance(c, str):
                        thinking, body = split_think(c)
                        msg_d: dict[str, Any] = {"role": "assistant", "content": body}
                        if thinking:
                            msg_d["thinking"] = thinking
                        norm_msgs.append(msg_d)
                    else:
                        norm_msgs.append({"role": role, "content": str(c)})

                rec = make_record(
                    f"optb_{fname.split('.')[0]}_{idx}",
                    src,
                    cat,
                    mod,
                    tools,
                    norm_msgs,
                    images=rel_imgs,
                )
                if rec is not None:
                    out.append(rec)
    return out


def load_friday_distill_sources(base_dir: Path) -> list[dict[str, Any]]:
    """Load verified Friday Harness distillation trajectories (`data/distill/runs/*/ledgers/*/trajectory.jsonl`)."""
    distill_root = base_dir / "data" / "distill" / "runs"
    if not distill_root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    tc_re = re.compile(r"<tool_call>\s*(\{[\s\S]*?\})\s*</tool_call>", re.IGNORECASE)

    for traj_path in sorted(distill_root.glob("*/ledgers/*/trajectory.jsonl")):
        # Skip smoke test runs
        if "smoke" in traj_path.parts:
            continue
        for line_idx, line in enumerate(traj_path.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            meta = row.get("metadata") or {}
            if not meta.get("verified_pass"):
                continue
            raw_msgs = row.get("messages") or []
            if len(raw_msgs) < 2:
                continue

            # Clean syntax-nudge retries & normalize <tool_call> JSON into canonical tool_calls
            cleaned: list[dict[str, Any]] = []
            i = 0
            while i < len(raw_msgs):
                m = raw_msgs[i]
                role = m.get("role")
                content = str(m.get("content") or "").strip()
                # Drop failed-format assistant turn + subsequent "No tool call detected" nudge
                if (
                    role == "assistant"
                    and i + 1 < len(raw_msgs)
                    and raw_msgs[i + 1].get("role") == "user"
                    and "No tool call detected. You must emit ONE <tool_call>" in str(raw_msgs[i + 1].get("content") or "")
                ):
                    i += 2
                    continue

                if role == "assistant":
                    thinking, body = split_think(content)
                    tcs = []
                    for match in tc_re.finditer(body):
                        try:
                            obj = json.loads(match.group(1))
                            name = obj.get("name")
                            args = ensure_dict_args(obj.get("arguments") or {})
                            if name and args is not None:
                                tcs.append({"function": {"name": str(name), "arguments": args}})
                        except Exception:
                            pass
                    body_clean = tc_re.sub("", body).strip()
                    msg_d: dict[str, Any] = {"role": "assistant", "content": body_clean}
                    if thinking:
                        msg_d["thinking"] = thinking
                    if tcs:
                        msg_d["tool_calls"] = tcs
                    # Merge consecutive assistant messages if no tool_calls
                    if cleaned and cleaned[-1]["role"] == "assistant" and not cleaned[-1].get("tool_calls") and not tcs:
                        cleaned[-1]["content"] = (cleaned[-1]["content"] + "\n" + body_clean).strip()
                    else:
                        cleaned.append(msg_d)
                elif role == "tool":
                    cleaned.append({"role": "tool", "content": strip_tool_response_tags(content)})
                elif role in ("system", "user"):
                    # Merge consecutive user messages cleanly
                    if cleaned and cleaned[-1]["role"] == "user" and role == "user":
                        if content not in cleaned[-1]["content"]:
                            cleaned[-1]["content"] = (cleaned[-1]["content"] + "\n" + content).strip()
                    else:
                        cleaned.append({"role": role, "content": content})
                i += 1

            task_name = traj_path.parent.name
            cat = "computer_use_gui" if meta.get("category") == "computer_use" else "tool_calling"
            rec = make_record(
                f"friday_distill_{task_name}_{line_idx}",
                "friday_harness/tinsel_alpha",
                cat,
                "text",
                [],
                cleaned,
            )
            if rec is not None:
                out.append(rec)
    return out


def _read_dotenv_var(repo_root: Path, key: str) -> str | None:
    """Read a single key from repo_root/.env without external dependencies."""
    env_path = repo_root / ".env"
    if not env_path.is_file():
        return None
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == key:
            val = v.strip().strip('"').strip("'")
            return val or None
    return None


def resolve_openfriday_dir(repo_root: Path | None = None) -> Path | None:
    """Locate the OpenFriday checkout via OPENFRIDAY_DIR (.env/env), sibling dirs, or ~/OpenFriday."""
    root = (repo_root or Path(__file__).resolve().parents[2]).resolve()
    env_val = os.environ.get("OPENFRIDAY_DIR") or _read_dotenv_var(root, "OPENFRIDAY_DIR")
    candidates: list[Path] = []
    if env_val:
        candidates.append(Path(env_val).expanduser())
    candidates.extend([
        root.parent / "OpenFriday",
        Path.home() / "OpenFriday",
        root.parent / "Jarvis",
    ])
    for cand in candidates:
        if cand.is_dir():
            return cand.resolve()
    return None


def _extract_prompt_strings(obj: Any, out: list[str], *, min_len: int = 8) -> None:
    """Recursively collect user/prompt/instruction strings from benchmark JSON records."""
    if isinstance(obj, str):
        s = obj.strip()
        if len(s) >= min_len:
            out.append(s)
        return
    if isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict) and item.get("role") in ("user", "human"):
                _extract_prompt_strings(item.get("content"), out, min_len=min_len)
            elif isinstance(item, list):
                _extract_prompt_strings(item, out, min_len=min_len)
            elif isinstance(item, str):
                _extract_prompt_strings(item, out, min_len=min_len)
        return
    if isinstance(obj, dict):
        for k in ("prompt", "question", "problem", "instruction", "input", "query", "text", "goal", "description", "task"):
            val = obj.get(k)
            if val is not None:
                _extract_prompt_strings(val, out, min_len=min_len)


def _parse_json_or_jsonl(fp: Path) -> list[Any]:
    """Parse standard JSON or JSONL (including `.json` files stored as JSONL like BFCL v3)."""
    text = fp.read_text(encoding="utf-8")
    if not text.strip():
        return []
    if fp.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    try:
        raw = json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        for key in ("data", "examples", "items", "tasks"):
            if isinstance(raw.get(key), list):
                return raw[key]
        return [raw]
    return []


def load_eval_contamination_texts(workspace_root: Path, base_dir: Path | None = None) -> list[str]:
    eval_texts: list[str] = []
    # 1. OpenFriday held-out benchmarks (if present alongside data/benchmarks/)
    openfriday_dir = resolve_openfriday_dir(base_dir)
    search_roots: list[Path] = []
    if openfriday_dir is not None:
        search_roots.append(openfriday_dir)
    for fallback in (workspace_root / "OpenFriday",):
        if fallback.is_dir() and fallback.resolve() not in [r.resolve() for r in search_roots]:
            search_roots.append(fallback)

    seen_files: set[Path] = set()
    for of_root in search_roots:
        for rel in (
            "scripts/daily_tasks_20.json",
            "scripts/daily_tasks_generalization.json",
            "scripts/daily_tasks_v2.json",
        ):
            p = (of_root / rel).resolve()
            if p in seen_files or not p.exists():
                continue
            seen_files.add(p)
            for it in _parse_json_or_jsonl(p):
                _extract_prompt_strings(it, eval_texts, min_len=8)

    # 2. All 15 public benchmarks + openfriday + sealed eval suites in data/benchmarks/
    bench_root = (base_dir or Path.cwd()) / "data" / "benchmarks"
    if bench_root.is_dir():
        for tier in ("tier1", "tier2", "openfriday", "sealed"):
            tdir = bench_root / tier
            if not tdir.is_dir():
                continue
            for fp in sorted(tdir.rglob("*")):
                if not fp.is_file():
                    continue
                if fp.suffix not in (".json", ".jsonl"):
                    continue
                if fp.name == "metadata.json" or ".cache" in fp.parts or "possible_answer" in fp.parts:
                    continue
                try:
                    rows = _parse_json_or_jsonl(fp)
                    for it in rows:
                        if not isinstance(it, dict):
                            continue
                        # Unwrap nested BBH-style `{"canary": ..., "examples": [...]}` records
                        if isinstance(it.get("examples"), list):
                            for ex in it["examples"]:
                                _extract_prompt_strings(ex, eval_texts, min_len=8)
                            continue
                        _extract_prompt_strings(it, eval_texts, min_len=8)
                except Exception as exc:
                    print(f"[decontam][warn] Failed to parse {fp}: {exc}", flush=True)
                    continue
    # Deduplicate while preserving deterministic order
    return list(dict.fromkeys(eval_texts))


def dedup_key_text(rec: dict[str, Any], *, include_system: bool = False) -> str:
    """Build canonical text string for exact/MinHash dedup & contamination checks.

    Drops boilerplate `system` messages by default so shared harness prompts do not
    inflate MinHash Jaccard similarity on short trajectories.
    """
    parts = []
    for m in rec["messages"]:
        if not include_system and m.get("role") == "system":
            continue
        c = m.get("content")
        if isinstance(c, list):
            c_str = " ".join(
                str(x.get("text") or "") for x in c if isinstance(x, dict) and x.get("type") == "text"
            )
        else:
            c_str = str(c or "")
        thinking = str(m.get("thinking") or "").strip()
        if thinking:
            c_str = f"{thinking} {c_str}".strip()
        if m.get("tool_calls"):
            c_str += " " + json.dumps(m["tool_calls"], sort_keys=True, ensure_ascii=False)
        parts.append(f"{m['role']}:{c_str}")
    if rec.get("images"):
        parts.append("imgs:" + ",".join(rec["images"]))
    return "\n".join(parts)


def write_parquet(rows: list[dict[str, Any]], out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema(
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
    table = pa.table(
        {
            "id": [r["id"] for r in rows],
            "source": [r["source"] for r in rows],
            "category": [r["category"] for r in rows],
            "modality": [r["modality"] for r in rows],
            "length_bucket": [r["length_bucket"] for r in rows],
            "token_count": [r["token_count"] for r in rows],
            "num_images": [len(r["images"]) for r in rows],
            "images_json": [json.dumps(r["images"], ensure_ascii=False) for r in rows],
            "tools_json": [json.dumps(r["tools"], ensure_ascii=False) for r in rows],
            "messages_json": [json.dumps(r["messages"], ensure_ascii=False) for r in rows],
            "rendered_text": [r["rendered_text"] for r in rows],
        },
        schema=schema,
    )
    pq.write_table(table, out_path, compression="zstd")
    h = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return h


def main() -> int:
    parser = argparse.ArgumentParser(description="Build length-bucketed LFM3-Omni-2B Parquet shards")
    parser.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    t0 = time.time()
    base_dir = Path.cwd()
    workspace_root = base_dir.parent
    raw_root = base_dir / "data/raw"
    out_root = base_dir / "data/processed"

    print("1. Loading & normalizing open raw sources (Stage 1 + Option B; teacher distill excluded) ...")
    records: list[dict[str, Any]] = []
    records.extend(load_tool_calling_sources(raw_root))
    records.extend(load_terminal_coding_sources(raw_root))
    records.extend(load_assistant_replay_sources(raw_root))
    records.extend(load_gui_sources(raw_root, base_dir, seed=args.seed))
    records.extend(load_option_b_sources(raw_root, base_dir))
    raw_count = len(records)
    print(f"   -> Normalized {raw_count} candidate records ({time.time() - t0:.1f}s)")

    print("2. Running Rust strict LFM3 schema validation (rust_dataprep.validate_lfm3_batch) ...")
    jsons = [json.dumps(r, ensure_ascii=False) for r in records]
    errs = rust_dataprep.validate_lfm3_batch(jsons)
    valid_records = []
    invalid_reasons = Counter()
    for r, err in zip(records, errs):
        if err is None:
            valid_records.append(r)
        else:
            invalid_reasons[err.split(":")[0]] += 1
    print(f"   -> Valid: {len(valid_records)} / {raw_count} (dropped {raw_count - len(valid_records)})")

    print("3. Running Rust benchmark contamination filter against all 17 eval benchmarks ...")
    eval_texts = load_eval_contamination_texts(workspace_root, base_dir)
    key_texts = [dedup_key_text(r) for r in valid_records]
    contam_idx = set(rust_dataprep.find_contaminated_indices(key_texts, eval_texts, 12))
    clean_records = [r for i, r in enumerate(valid_records) if i not in contam_idx]
    print(f"   -> Eval prompts loaded: {len(eval_texts)} | Contaminated dropped: {len(contam_idx)}")

    print("4. Running Rust deterministic SHA-256 exact dedup + MinHash LSH near-dedup ...")
    key_texts = [dedup_key_text(r) for r in clean_records]
    exact_keep = rust_dataprep.exact_dedup_indices(key_texts)
    after_exact = [clean_records[i] for i in exact_keep]
    print(f"   -> After exact SHA-256 dedup: {len(after_exact)} (dropped {len(clean_records) - len(after_exact)})")

    key_texts_2 = [dedup_key_text(r) for r in after_exact]
    mh_keep = rust_dataprep.minhash_dedup_indices(key_texts_2, 128, 16, 0.85, args.seed)
    deduped = [after_exact[i] for i in mh_keep]
    print(f"   -> After MinHash LSH dedup (0.85): {len(deduped)} (dropped {len(after_exact) - len(deduped)})")

    print("5. Rendering via LFM3-Omni-2B chat_template.jinja & computing exact text+vision token lengths ...")
    tokenizer = AutoTokenizer.from_pretrained(str(base_dir / "models/LFM3-Omni-2B"), trust_remote_code=True)
    vision_cache: dict[str, int] = {}
    final_rows: list[dict[str, Any]] = []
    dropped_length = 0
    for idx, rec in enumerate(deduped, 1):
        fitted = fit_within_max_tokens(rec, tokenizer, base_dir, vision_cache, args.max_tokens)
        if fitted is None:
            dropped_length += 1
            continue
        rec_fit, rendered, tok_count = fitted
        bucket = rust_dataprep.assign_length_bucket(tok_count, args.max_tokens)
        if bucket is None:
            dropped_length += 1
            continue
        rec_fit["rendered_text"] = rendered
        rec_fit["token_count"] = tok_count
        rec_fit["length_bucket"] = bucket
        final_rows.append(rec_fit)
        if idx % 5000 == 0:
            print(f"      ... tokenized {idx}/{len(deduped)} ({time.time() - t0:.1f}s)")
    print(f"   -> Tokenized & bucketed: {len(final_rows)} (dropped >{args.max_tokens} or render err: {dropped_length})")

    print("6. Stratified train/val split (97% / 3%) & writing length-bucketed Parquet shards ...")
    rng = random.Random(args.seed)
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in final_rows:
        by_cat.setdefault(r["category"], []).append(r)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for cat, cat_rows in sorted(by_cat.items()):
        rng.shuffle(cat_rows)
        n_val = max(1, int(round(len(cat_rows) * VAL_RATIO)))
        val_rows.extend(cat_rows[:n_val])
        train_rows.extend(cat_rows[n_val:])

    rng.shuffle(val_rows)
    shard_hashes: dict[str, dict[str, Any]] = {}

    val_path = out_root / "val/val.parquet"
    shard_hashes["val/val.parquet"] = {
        "rows": len(val_rows),
        "sha256": write_parquet(val_rows, val_path),
    }

    for bucket_name in ("le_1k", "1k_2k", "2k_4k", "4k_8k"):
        b_rows = [r for r in train_rows if r["length_bucket"] == bucket_name]
        rng.shuffle(b_rows)
        b_path = out_root / f"train/bucket_{bucket_name}.parquet"
        shard_hashes[f"train/bucket_{bucket_name}.parquet"] = {
            "rows": len(b_rows),
            "sha256": write_parquet(b_rows, b_path),
            "avg_tokens": round(sum(r["token_count"] for r in b_rows) / max(1, len(b_rows)), 1),
        }

    report = {
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "elapsed_sec": round(time.time() - t0, 2),
        "counts": {
            "raw_normalized": raw_count,
            "schema_valid": len(valid_records),
            "contaminated_dropped": len(contam_idx),
            "after_exact_dedup": len(after_exact),
            "after_minhash_dedup": len(deduped),
            "dropped_length_or_render": dropped_length,
            "final_total": len(final_rows),
            "train_total": len(train_rows),
            "val_total": len(val_rows),
        },
        "invalid_reasons": dict(invalid_reasons),
        "by_category": dict(Counter(r["category"] for r in final_rows)),
        "by_modality": dict(Counter(r["modality"] for r in final_rows)),
        "by_bucket": dict(Counter(r["length_bucket"] for r in final_rows)),
        "by_source": dict(Counter(r["source"] for r in final_rows)),
        "shards": shard_hashes,
    }
    report_path = out_root / "dataset_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== DONE! Dataset Report ===")
    print(json.dumps(report["counts"], indent=2))
    print("By category:", report["by_category"])
    print("By modality:", report["by_modality"])
    print("By bucket:  ", report["by_bucket"])
    print(f"Full report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

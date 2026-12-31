"""Offline structural audit of the assistant shards. Does not run inference."""
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.data.planner_records import validate_planner_row  # noqa: E402

PAIRS = [("<think>", "</think>"), ("<tools>", "</tools>"),
         ("<tool_call>", "</tool_call>"), ("<function=", "</function>"),
         ("<parameter=", "</parameter>"), ("<tool_response>", "</tool_response>")]
TOKEN_IDS = {"<|startoftext|>":124894, "<|im_start|>":124899, "<|im_end|>":124900,
             "<think>":124901, "</think>":124902}
TOKEN_IDS.update({tag:125017+i for i,tag in enumerate(t for pair in PAIRS[1:] for t in pair)})
SPECIAL = frozenset(TOKEN_IDS.values())
MARKERS = re.compile("|".join(map(re.escape,TOKEN_IDS)))
LEGACY_THOUGHT = re.compile(r"</?thought>", re.IGNORECASE)
VARIANT_TOOL_TAG_RE = re.compile(
    r"</?(?:function[-_]call|tool[-_]calls?|invoke|tool[-_]use|tool[-_]result|function_calls|function_response|tool_code|arg_key|arg_value|tool_declaration)(?:[\s>])|<\|python_tag\|>|<antml:",
    re.IGNORECASE,
)
HERMES_JSON_CALL_RE = re.compile(r'\{\s*"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:\s*\{')
HERMES_SYS_CONTRADICTION_RE = re.compile(
    r'return a json object with function name and arguments|"name"\s*:\s*<function-name>',
    re.IGNORECASE,
)
FOREIGN_SPECIAL_TOKEN_RE = re.compile(r"<｜[^｜]+｜>|<\|end_of_sentence\|>|<\|begin_of_sentence\|>")
DEGENERATE_CHAR_RUN_RE = re.compile(r"([^-\s=*_#~`|+.])\1{199,}")
DEVELOPER_IDENTITY_LEAK_RE = re.compile(
    r"\b(?:As an AI|I am|I'm)\s+(?:developed|created|trained|built|made)\s+by\s+(?:OpenAI|Anthropic|Google|Meta|DeepSeek|Alibaba|Mistral|xAI)\b",
    re.IGNORECASE,
)
ASSISTANT = "<|im_start|>assistant\n"
VALID_JSON_SCHEMA_TYPES = frozenset({"string", "integer", "number", "boolean", "array", "object", "null"})
LEGACY_RETIRED_TOOLS = frozenset({
    "check_documentation",
    "quick_answer",
    "create_spreadsheet",
    "lookup_tutorial",
    "update_spreadsheet",
})


def _js_type_ok(val, expected):
    if expected is None:
        return True
    if isinstance(expected, list):
        return any(_js_type_ok(val, t) for t in expected)
    if not isinstance(expected, str):
        return True
    t = expected.lower()
    if t == "null":
        return val is None
    if t == "boolean":
        return isinstance(val, bool)
    if t == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if t == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if t == "string":
        return isinstance(val, str)
    if t == "array":
        return isinstance(val, list)
    if t == "object":
        return isinstance(val, dict)
    return True


def _validate_arg_schema(val, schema):
    if not isinstance(schema, dict):
        return
    if "type" in schema and not _js_type_ok(val, schema["type"]):
        raise ValueError("argument type mismatch")
    if isinstance(schema.get("enum"), list) and val not in schema["enum"]:
        raise ValueError("argument enum mismatch")
    if isinstance(val, dict):
        props = schema.get("properties")
        if isinstance(props, dict):
            req = schema.get("required") or []
            if set(req) - val.keys():
                raise ValueError("nested missing required argument")
            for k, v in val.items():
                if k in props:
                    _validate_arg_schema(v, props[k])
    elif isinstance(val, list) and isinstance(schema.get("items"), dict):
        for elem in val:
            _validate_arg_schema(elem, schema["items"])


def _validate_json_schema(schema):
    if not isinstance(schema, dict):
        raise ValueError("invalid JSON schema")
    if "enum" in schema:
        ev = schema["enum"]
        if not isinstance(ev, list) or not ev or ev == [None]:
            raise ValueError("invalid enum schema")
    t = schema.get("type")
    if t is not None:
        if isinstance(t, str):
            if t not in VALID_JSON_SCHEMA_TYPES:
                raise ValueError(f"invalid schema type: {t}")
        elif isinstance(t, list):
            if not all(isinstance(x, str) and x in VALID_JSON_SCHEMA_TYPES for x in t):
                raise ValueError(f"invalid schema type union: {t}")
        else:
            raise ValueError("invalid schema type")
    props = schema.get("properties")
    if props is not None:
        if not isinstance(props, dict):
            raise ValueError("invalid schema properties")
        for spec in props.values():
            _validate_json_schema(spec)
    req = schema.get("required")
    if req is not None:
        if not isinstance(req, list) or not all(isinstance(r, str) for r in req):
            raise ValueError("invalid schema required")
        if isinstance(props, dict):
            missing = set(req) - props.keys()
            if missing:
                raise ValueError("required not in properties")
    if isinstance(schema.get("items"), dict):
        _validate_json_schema(schema["items"])


def check_tokenizer(tokenizer):
    for tag, expected in TOKEN_IDS.items():
        if tokenizer.encode(tag, add_special_tokens=False).ids != [expected]:
            raise ValueError(f"Unexpected LFM3 token for {tag}")
    if tokenizer.encode(ASSISTANT, add_special_tokens=False).ids != [124899,63514,207]:
        raise ValueError("Unexpected assistant label boundary")


def check_row(row):
    """Check structural delimiters and supervised actions against the supplied schema."""
    text = row["rendered_text"]
    if "\x00" in text:
        raise ValueError("null byte")
    if not text.startswith("<|startoftext|><|im_start|>") or not text.rstrip().endswith("<|im_end|>"):
        raise ValueError("ChatML boundaries")
    if LEGACY_THOUGHT.search(text):
        raise ValueError("legacy tag")
    if FOREIGN_SPECIAL_TOKEN_RE.search(text):
        raise ValueError("foreign special token")
    if text.count("<|im_start|>") != text.count("<|im_end|>"):
        raise ValueError("ChatML turn count")
    has_system = text.startswith("<|startoftext|><|im_start|>system\n")
    sys_text = text.partition("<|im_end|>")[0] if has_system else ""
    if sys_text and HERMES_SYS_CONTRADICTION_RE.search(sys_text):
        raise ValueError("contradictory Hermes JSON tool_call system prompt")
    non_system_text = text.partition("<|im_end|>")[2] if has_system else text
    for start, end in PAIRS:
        # System prompts (e.g. Friday Mode v4) may mention `<think>` or `<tool_call>`
        # literally in prose rules. Keep `<tools>`, `<tool_response>`, `<function=`,
        # and `<parameter=` checked across the ENTIRE text so corrupt/injected system
        # prompts can never smuggle unbalanced structural delimiters past the audit.
        target_text = non_system_text if start in ("<think>", "<tool_call>") else text
        if target_text.count(start) != target_text.count(end):
            raise ValueError("unbalanced "+start)
    for part in text.split("<|im_start|>tool\n")[1:]:
        observation = part.partition("<|im_end|>")[0]
        if not observation.startswith("<tool_response>") or not observation.endswith("</tool_response>"):
            raise ValueError("tool observation boundary")
    turns = text.split(ASSISTANT)[1:]
    messages = json.loads(row["messages_json"])
    validate_planner_row(row, messages)
    targets = [m for m in messages if m["role"] == "assistant"]
    if not turns or len(turns) != len(targets):
        raise ValueError("assistant count")
    # Strict turn-order invariants for full message records (minimal synthetic
    # unit-test fixtures omit "content"; `audit()` requires it on every shard row).
    if messages and all("content" in m for m in messages):
        roles = [m.get("role") for m in messages]
        for mi, role in enumerate(roles):
            if role == "system" and mi != 0:
                raise ValueError("system turn not first")
            if mi > 0 and role in ("user", "assistant") and roles[mi - 1] == role:
                raise ValueError(f"consecutive {role} turns")
            if role == "tool":
                j = mi - 1
                while j >= 0 and roles[j] == "tool":
                    j -= 1
                if j < 0 or roles[j] != "assistant" or not messages[j].get("tool_calls"):
                    raise ValueError("tool turn without preceding tool_call")
    tools = [s.get("function",s) for s in json.loads(row["tools_json"])]
    seen_tools = set()
    for s in tools:
        tname = s["name"]
        if tname in seen_tools:
            raise ValueError("duplicate tool name")
        seen_tools.add(tname)
        if tname in LEGACY_RETIRED_TOOLS:
            raise ValueError("retired legacy tool definition")
        _validate_json_schema(s.get("parameters") or {})
    schemas = {s["name"]:s.get("parameters") or {} for s in tools}
    if not tools and (
        "<tool_call>" in text.partition(ASSISTANT)[0]
        or "<function=" in text.partition(ASSISTANT)[0]
        or "BEGIN FUNCTION #" in text.partition(ASSISTANT)[0]
    ):
        raise ValueError("tool instructions without schemas")
    if tools:
        block = text.partition("<tools>\n")[2].partition("\n</tools>")[0]
        if not block or [json.loads(line) for line in block.splitlines()] != tools:
            raise ValueError("tool block mismatch")
    forbidden_content_tags = (
        "<tools>", "</tools>", "<tool_call>", "</tool_call>",
        "<function=", "</function>", "<parameter=", "</parameter>",
        "<tool_response>", "</tool_response>",
    )
    n_calls = 0
    for turn, target in zip(turns, targets):
        body = turn.partition("<|im_end|>")[0]
        if not body.startswith("<think>") or body.count("<think>") != 1 or body.count("</think>") != 1:
            raise ValueError("assistant reasoning boundary")
        t_content = target.get("content")
        t_thinking = target.get("thinking")
        if isinstance(t_content, str):
            for tag in forbidden_content_tags:
                if tag in t_content:
                    raise ValueError(f"leaked structural tag in assistant content: {tag}")
            if VARIANT_TOOL_TAG_RE.search(t_content):
                raise ValueError("variant tool-call tag in assistant content")
            if DEGENERATE_CHAR_RUN_RE.search(t_content):
                raise ValueError("degenerate character repetition in assistant content")
            if DEVELOPER_IDENTITY_LEAK_RE.search(t_content):
                raise ValueError("developer identity leak in assistant content")
            if schemas:
                for hm in HERMES_JSON_CALL_RE.finditer(t_content):
                    if hm.group(1) in schemas:
                        raise ValueError("hermes JSON tool call leaked in assistant content")
        u_empty_target = any(
            m.get("role") == "user"
            and (
                (isinstance(m.get("content"), str) and "Show me where is without clicking it." in m["content"])
                or (
                    isinstance(m.get("content"), list)
                    and any(
                        isinstance(p, dict)
                        and p.get("type") == "text"
                        and ("Show me where is without clicking it." in (p.get("text") or "") or "where on:?" in (p.get("text") or "") or "está on:?" in (p.get("text") or ""))
                        for p in m["content"]
                    )
                )
            )
            for m in messages
        )
        if u_empty_target:
            raise ValueError("degenerate highlight user prompt")
        if isinstance(t_thinking, str):
            if VARIANT_TOOL_TAG_RE.search(t_thinking):
                raise ValueError("variant tool-call tag in assistant thinking")
            if DEGENERATE_CHAR_RUN_RE.search(t_thinking):
                raise ValueError("degenerate character repetition in assistant thinking")
            if DEVELOPER_IDENTITY_LEAK_RE.search(t_thinking):
                raise ValueError("developer identity leak in assistant thinking")
            if schemas:
                for hm in HERMES_JSON_CALL_RE.finditer(t_thinking):
                    if hm.group(1) in schemas:
                        raise ValueError("hermes JSON tool call leaked in assistant thinking")
        calls = target.get("tool_calls") or []
        if body.count("<tool_call>") != len(calls) or body.count("</tool_call>") != len(calls):
            raise ValueError("unstructured action")
        outside_calls = re.sub(r"<tool_call>[\s\S]*?</tool_call>", "", body)
        for tag in ("<function=", "</function>", "<parameter=", "</parameter>", "<tools>", "</tools>", "<tool_response>", "</tool_response>"):
            if tag in outside_calls:
                raise ValueError(f"structural tag outside <tool_call>: {tag}")
        for chunk, call in zip(body.split("<tool_call>")[1:], calls):
            fn = call.get("function",call)
            name, args = fn["name"], fn["arguments"]
            action = chunk.partition("</tool_call>")[0]
            if not action.startswith("\n<function="+name+">\n") or not action.endswith("</function>\n"):
                raise ValueError("function mismatch")
            params_found = re.findall(r"<parameter=([^>]+)>[\s\S]*?</parameter>", action)
            if (params_found != list(args)
                    or action.count("<parameter=") != len(args)
                    or action.count("</parameter>") != len(args)):
                raise ValueError("parameter mismatch")
            if name not in schemas:
                raise ValueError("undeclared function")
            schema = schemas[name]
            if set(schema.get("required") or []) - args.keys():
                raise ValueError("missing required argument")
            props = schema.get("properties") or {}
            if args.keys() - props.keys():
                raise ValueError("undeclared argument")
            for ak, av in args.items():
                ps = props.get(ak)
                if isinstance(ps, dict):
                    _validate_arg_schema(av, ps)
            if name == "highlight" and isinstance(args.get("label"), str):
                if args["label"].strip().lower() in ("", "on", "on:"):
                    raise ValueError("empty or degenerate highlight label")
            n_calls += 1
    return len(turns), n_calls


def audit(folder):
    tokenizer = Tokenizer.from_file(str(ROOT/"models/LFM3-Omni-2B/tokenizer.json"))
    check_tokenizer(tokenizer)
    manifest = json.loads((folder/"dataset_report.json").read_text())
    if "sha256" in manifest:
        expected_hashes = manifest["sha256"]
    elif "shards" in manifest:
        expected_hashes = {rel: meta["sha256"] for rel, meta in manifest["shards"].items()}
    else:
        raise ValueError("Manifest missing sha256 or shards inventory")
    counts, errors = collections.Counter(), collections.Counter()
    seen_ids = set()
    files = sorted(folder.glob("*/*.parquet"))
    if not files or {str(p.relative_to(folder)) for p in files} != set(expected_hashes):
        raise ValueError("Shard inventory mismatch")
    for path in files:
        print("Checking", path.relative_to(folder), flush=True)
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_hashes[str(path.relative_to(folder))]:
            raise ValueError("Shard hash mismatch: "+path.name)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
            rows = batch.to_pylist()
            encodings = tokenizer.encode_batch_fast([r["rendered_text"] for r in rows], add_special_tokens=False)
            for row, encoded in zip(rows, encodings, strict=True):
                counts["rows"] += 1
                rid = row.get("id")
                if rid in seen_ids:
                    errors[row["source"], "duplicate id"] += 1
                seen_ids.add(rid)
                try:
                    msgs_check = json.loads(row["messages_json"])
                    if not msgs_check or not all(isinstance(m, dict) and "content" in m for m in msgs_check):
                        raise ValueError("missing content key in message")
                    turns, calls = check_row(row)
                    ids = encoded.ids
                    if not row["num_images"] and len(ids) != row["token_count"]:
                        raise ValueError("text length mismatch")
                    if [i for i in ids if i in SPECIAL] != [TOKEN_IDS[m[0]] for m in MARKERS.finditer(row["rendered_text"])]:
                        raise ValueError("structural token sequence")
                    if sum(ids[i:i+4] == [124899,63514,207,124901] for i, value in enumerate(ids) if value==124899) != turns:
                        raise ValueError("assistant token prefix")
                except ValueError as exc:
                    errors[row["source"],str(exc)] += 1
                else:
                    counts.update(assistant_turns=turns, calls=calls)
    print(dict(counts), errors.most_common(20))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"data/processed_v1")

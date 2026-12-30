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
ASSISTANT = "<|im_start|>assistant\n"


def check_tokenizer(tokenizer):
    for tag, expected in TOKEN_IDS.items():
        if tokenizer.encode(tag, add_special_tokens=False).ids != [expected]:
            raise ValueError(f"Unexpected LFM3 token for {tag}")
    if tokenizer.encode(ASSISTANT, add_special_tokens=False).ids != [124899,63514,207]:
        raise ValueError("Unexpected assistant label boundary")


def check_row(row):
    """Check structural delimiters and supervised actions against the supplied schema."""
    text = row["rendered_text"]
    if not text.startswith("<|startoftext|><|im_start|>") or not text.rstrip().endswith("<|im_end|>"):
        raise ValueError("ChatML boundaries")
    if LEGACY_THOUGHT.search(text):
        raise ValueError("legacy tag")
    if text.count("<|im_start|>") != text.count("<|im_end|>"):
        raise ValueError("ChatML turn count")
    has_system = text.startswith("<|startoftext|><|im_start|>system\n")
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
    tools = [s.get("function",s) for s in json.loads(row["tools_json"])]
    schemas = {s["name"]:s.get("parameters") or {} for s in tools}
    if not tools and "<tool_call>" in text.partition(ASSISTANT)[0]:
        raise ValueError("tool instructions without schemas")
    if tools:
        block = text.partition("<tools>\n")[2].partition("\n</tools>")[0]
        if not block or [json.loads(line) for line in block.splitlines()] != tools:
            raise ValueError("tool block mismatch")
    n_calls = 0
    for turn, target in zip(turns, targets):
        body = turn.partition("<|im_end|>")[0]
        if not body.startswith("<think>") or body.count("<think>") != 1 or body.count("</think>") != 1:
            raise ValueError("assistant reasoning boundary")
        calls = target.get("tool_calls") or []
        if body.count("<tool_call>") != len(calls) or body.count("</tool_call>") != len(calls):
            raise ValueError("unstructured action")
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
            if args.keys() - (schema.get("properties") or {}).keys():
                raise ValueError("undeclared argument")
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
                try:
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
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"data/processed_friday_v3")

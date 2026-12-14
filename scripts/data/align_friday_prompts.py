"""Build a separate assistant dataset from the frozen study's processed splits."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import rust_dataprep
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.data.audit_friday_tokens import check_row, check_tokenizer
from scripts.data.prepare_dataset import (
    MAX_TOKENS,
    dedup_key_text,
    fit_within_max_tokens,
    load_eval_contamination_texts,
    resolve_openfriday_dir,
)

OPENFRIDAY_DIR = resolve_openfriday_dir(ROOT)
if OPENFRIDAY_DIR is None:
    raise RuntimeError(
        "Could not locate the OpenFriday repository. "
        "Set OPENFRIDAY_DIR in your environment or .env (see .env.example), "
        "or clone OpenFriday alongside friday-loop-train or in ~/OpenFriday."
    )
sys.path.insert(0, str(OPENFRIDAY_DIR))
from friday_harness.prompt import FRIDAY_CORE, get_action_schema
from friday_harness.role_prompts import load_role_prompt
from friday_harness.subagents import SubAgentRegistry, SubAgentRunner, specialist_system

SOURCE = "friday_harness/tinsel_alpha"
REGISTRY = SubAgentRegistry()
SCHEMAS = {s["name"]: s["parameters"] for s in get_action_schema()}
LEADING = re.compile(r"^\s*<(think|thought)>(.*?)</\1>\s*", re.S | re.I)


def normalize_turn(turn, has_observation):
    """Only interpret leading reasoning and complete action payloads, never tool results."""
    body = turn.get("content") or ""
    thoughts = [turn.get("thinking", "")]
    while match := LEADING.match(body):
        thoughts.append(match[2].strip())
        body = body[match.end():]
    if any(thoughts):
        turn["thinking"] = "\n".join(filter(None, thoughts))
    turn["content"] = body
    calls = turn.get("tool_calls", [])
    if "```python" in body:
        # Some recorded GUI turns have a spoken preamble. Keep only the single action.
        if "agent.done()" in body:
            body = re.sub(r"(agent\.done\(\)\s*```)[^`]*$", r"\1", body)
        action = re.fullmatch(r"[^`]*?(```python\s*agent\.\w+\([^\n]*\)\s*```)\s*", body)
        if not action or calls:
            raise ValueError("ambiguous GUI action")
        turn["content"] = action[1]
        return
    if not has_observation and '{"name":' in body:
        raise ValueError("unpaired JSON action")
    if has_observation and not calls:
        # Early ledgers put a JSON action on its own line following a status message.
        if body.count('{"name":') != 1:
            raise ValueError("ambiguous action")
        payload = json.loads(body.strip().split("\n")[-1])
        if not isinstance(payload, dict) or "name" not in payload:
            raise ValueError("ambiguous action")
        name = payload.pop("name")
        args = payload.get("args", payload.get("arguments", payload))
        if ("args" in payload or "arguments" in payload) and len(payload) != 1:
            raise ValueError("ambiguous arguments")
        calls = [{"function": {"name": name, "arguments": args}}]
        turn.update(content="", tool_calls=calls)
    if len(calls) > 1 or (calls and not has_observation):
        raise ValueError("unpaired action")
    if calls:
        turn["content"] = ""
        fn = calls[0]["function"]
        name, args = fn["name"], fn["arguments"]
        params = SCHEMAS.get(name)
        if not params or not isinstance(args, dict):
            raise ValueError("unknown action")
        if set(params.get("required", [])) - args.keys() or args.keys() - params["properties"].keys():
            raise ValueError("argument mismatch")
        return name


def remove_retried_actions(messages):
    """Discard an unexecuted legacy turn only when the same step is explicitly retried."""
    result = []
    for i, msg in enumerate(messages):
        if msg["role"] == "assistant" and "<tool_call>" in msg.get("content", ""):
            follow = messages[i+1:i+3]
            previous = result[-1] if result else {}
            prior = re.search(r"Step (step_\d+) \((\w+)\):", previous.get("content", ""))
            if (previous.get("role") != "user" or not prior or len(follow) != 2
                    or follow[0]["role"] != "user"
                    or not follow[0]["content"].startswith(f"Step {prior[1]}_r1 ({prior[2]}):")
                    or follow[1]["role"] != "assistant" or msg.get("tool_calls")
                    or not (follow[1].get("tool_calls") or '{"name":' in follow[1].get("content",""))):
                raise ValueError("unpaired legacy action")
            # Retain the original goal but replace the failed instruction with its retry.
            previous["content"] = previous["content"][:prior.start()].rstrip()
            if not previous["content"]:
                result.pop()
            continue
        if result and result[-1]["role"] == msg["role"] == "user":
            result[-1]["content"] += "\n" + msg["content"]
        else:
            result.append(msg)
    return result


def align(row, tokenizer):
    messages = remove_retried_actions(json.loads(row["messages_json"]))
    if messages[0]["role"] != "user" or row["num_images"] or json.loads(row["tools_json"]):
        raise ValueError("unexpected source format")
    names, roles = set(), set()
    for i, turn in enumerate(messages):
        if turn["role"] == "user":
            roles.update(re.findall(r"Step [^ ]+ \((\w+)\):", turn["content"]))
        if turn["role"] == "assistant":
            name = normalize_turn(turn, i+1 < len(messages) and messages[i+1]["role"] == "tool")
            if name:
                names.add(name)
    tools = []
    if names:
        # Include alternatives from the assigned roles, never a gold-only action list.
        specs = [REGISTRY.get(role) for role in sorted(roles)]
        candidates = set().union(*(s.allowed_tools for s in specs)) & SCHEMAS.keys()
        if len(specs) == 1 and names <= candidates:
            system = specialist_system(specs[0])
        else:
            system = FRIDAY_CORE + "\nUse one allowed tool per turn. Wait for its result. Draft emails only."
        if not names <= candidates:
            candidates = set(SCHEMAS)
        alternatives = sorted(candidates - names, key=lambda n: hashlib.sha256((row["id"]+n).encode()).digest())
        selected = names.union(alternatives[:max(2, 6-len(names))])
        block = SubAgentRunner._build_native_tools_block(selected)
        tools = [json.loads(line) for line in block.splitlines()[1:-1]]
    elif any("```python" in t.get("content","") for t in messages if t["role"] == "assistant"):
        system = load_role_prompt("ComputerAgent") + "\nUse one fenced Python agent action per turn with visible element labels."
    else:
        raise ValueError("missing action")
    messages.insert(0, {"role":"system", "content":system})
    record = {k:row[k] for k in ("source","category","modality","id")}
    record.update(messages=messages, tools=tools, images=[])
    if rust_dataprep.validate_lfm3_batch([json.dumps(record)])[0]:
        raise ValueError("schema validation")
    text = tokenizer.apply_chat_template(messages, tools=tools or None, tokenize=False,
                                         add_generation_prompt=False, preserve_thinking=True)
    if re.search(r"</?thought>", text, re.I) or (tools and block not in text):
        raise ValueError("render mismatch")
    count = len(tokenizer.encode(text, add_special_tokens=False))
    bucket = rust_dataprep.assign_length_bucket(count, MAX_TOKENS)
    if not bucket:
        raise ValueError("over length")
    row.update(messages_json=json.dumps(messages, ensure_ascii=False),
               tools_json=json.dumps(tools, ensure_ascii=False), rendered_text=text,
               token_count=count, length_bucket=bucket)
    check_row(row)
    return dedup_key_text(record)


# Fixed corpus-wide signatures reconstructed from SWE-smith's recorded API.
# Never infer tool availability from a single target completion.
SWE_TOOLS = [
    {"name": "bash", "parameters": {"type": "object", "properties": {
        "command": {"type": "string"}}, "required": ["command"]}},
    {"name": "str_replace_editor", "parameters": {"type": "object", "properties": {
        "command": {"type": "string", "enum": ["view", "create", "str_replace"]},
        "path": {"type": "string"}, "view_range": {"type": "array", "items": {"type": "integer"}},
        "file_text": {"type": "string"}, "old_str": {"type": "string"}, "new_str": {"type": "string"}},
        "required": ["command", "path"]}},
    {"name": "submit", "parameters": {"type": "object", "properties": {}}},
]


def repair_external(row, tokenizer):
    """Repair known formats in the original split and fit whole turns to the token budget."""
    tools = json.loads(row["tools_json"])
    if row["source"] == "SWE-bench/SWE-smith-trajectories" and not tools:
        tools = SWE_TOOLS
    elif row["source"] == "Salesforce/xlam-function-calling-60k":
        for tool in tools:
            params = tool.get("parameters") or {}
            if params and "properties" not in params and all(isinstance(value, dict) for value in params.values()):
                for field in params.values():
                    kind = field.get("type")
                    if kind in ("str", "int", "float", "bool"):
                        field["type"] = {"str":"string", "int":"integer", "float":"number", "bool":"boolean"}[kind]
                tool["parameters"] = {"type":"object", "properties":params}
    if tools != json.loads(row["tools_json"]):
        if row["num_images"]:
            raise ValueError("unexpected multimodal repair")
        record = {"tools":tools, "messages":json.loads(row["messages_json"]), "images":[]}
        fit = fit_within_max_tokens(record, tokenizer, ROOT, {}, MAX_TOKENS)
        if not fit:
            raise ValueError("over length after schema repair")
        fitted, text, count = fit
        if len(fitted["messages"]) < len(record["messages"]):
            row["messages_json"] = json.dumps(fitted["messages"], ensure_ascii=False)
        bucket = rust_dataprep.assign_length_bucket(count, MAX_TOKENS)
        row.update(rendered_text=text, tools_json=json.dumps(tools, ensure_ascii=False),
                   length_bucket=bucket, token_count=count)
    check_row(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"data/processed_friday_v3")
    output = parser.parse_args().output
    if output.exists():
        parser.error("Choose a new output directory to preserve existing shards")
    tokenizer = AutoTokenizer.from_pretrained(ROOT/"models/LFM3-Omni-2B", local_files_only=True,
                                              trust_remote_code=False)
    check_tokenizer(tokenizer.backend_tokenizer)
    source = ROOT/"data/processed"
    report = {"skipped":{}, "splits":{}, "sha256":{}}
    evals = load_eval_contamination_texts(ROOT.parent, ROOT)
    report["eval_prompts"] = len(evals)
    seen = set()
    for split in ("train", "val"):
        files = sorted((source/split).glob("*.parquet"))
        aligned = []
        for path in files:
            for row in pq.read_table(path, filters=[("source","=",SOURCE)]).to_pylist():
                try:
                    key = align(row, tokenizer)
                except ValueError as error:
                    report["skipped"][row["id"]] = str(error)
                    continue
                aligned.append((row, key))
        if not aligned:
            raise RuntimeError(f"No aligned rows in {split}")
        hits = set(rust_dataprep.find_contaminated_indices([k for _,k in aligned], evals, 12))
        additions = defaultdict(list)
        for i, (row, _) in enumerate(aligned):
            if i in hits:
                report["skipped"][row["id"]] = "12-gram overlap"
                continue
            digest = hashlib.sha256((row["rendered_text"] + row["images_json"]).encode()).digest()
            if digest in seen:
                report["skipped"][row["id"]] = "duplicate rendered example"
                continue
            seen.add(digest)
            name = "val.parquet" if split == "val" else f"bucket_{row['length_bucket']}.parquet"
            additions[name].append(row)
        counts = Counter()
        for path in files:
            ordinal = 0
            for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
                for row in batch.to_pylist():
                    ordinal += 1
                    if row["source"] == SOURCE:
                        continue
                    before = row["tools_json"]
                    prior_messages = row["messages_json"]
                    try:
                        repair_external(row, tokenizer)
                        digest = hashlib.sha256((row["rendered_text"] + row["images_json"]).encode()).digest()
                        if digest in seen:
                            raise ValueError("duplicate rendered example")
                        seen.add(digest)
                    except ValueError as exc:
                        report["skipped"][f"{split}/{path.stem}/{ordinal}/{row['source']}/{row['id']}"] = str(exc)
                        counts["excluded_external"] += 1
                        continue
                    counts["shortened_at_turn_boundary"] += int(prior_messages != row["messages_json"])
                    counts["repaired_external"] += int(before != row["tools_json"])
                    name = "val.parquet" if split == "val" else f"bucket_{row['length_bucket']}.parquet"
                    additions[name].append(row)
        for path in files:
            new = additions.pop(path.name, [])
            table = pa.Table.from_pylist(new, schema=pq.read_schema(path))
            dest = output/split/path.name
            dest.parent.mkdir(exist_ok=True, parents=True)
            pq.write_table(table, dest, compression="zstd")
            friday = [row for row in new if row["source"] == SOURCE]
            counts.update(total=len(table), friday=len(friday),
                          with_schemas=sum(r["tools_json"]!="[]" for r in friday))
            report["sha256"][str(dest.relative_to(output))] = hashlib.sha256(dest.read_bytes()).hexdigest()
        if additions:
            raise RuntimeError("Missing destination bucket")
        report["splits"][split] = counts
    (output/"dataset_report.json").write_text(json.dumps(report, indent=2)+"\n")
    print(report["splits"], Counter(report["skipped"].values()))


if __name__ == "__main__":
    main()

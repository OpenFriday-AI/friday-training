import json
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from scripts.data.audit_friday_tokens import check_row, check_tokenizer
from src.lfm3_loop.dataset import build_assistant_only_labels

ROOT = Path(__file__).resolve().parents[1]


def test_real_token_loss_mask_and_rendered_call_integrity():
    path = ROOT / "models/LFM3-Omni-2B"
    if not path.exists():
        pytest.skip("local LFM3 tokenizer unavailable")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    check_tokenizer(tok.backend_tokenizer)
    assert tok.encode("<think></think>", add_special_tokens=False) == [124901, 124902]

    tools = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        }
    ]
    messages = [
        {"role": "system", "content": "You are Friday."},
        {"role": "user", "content": "Read notes.txt."},
        {
            "role": "assistant",
            "thinking": "",
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": "read_file", "arguments": {"path": "notes.txt"}},
                }
            ],
        },
        {"role": "tool", "content": "Hello from notes."},
        {"role": "assistant", "thinking": "", "content": "The file says: Hello from notes."},
    ]
    rendered = tok.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=False,
    )
    row = {
        "id": "mask",
        "source": "test",
        "category": "tool_calling",
        "modality": "text",
        "num_images": 0,
        "tools_json": json.dumps(tools),
        "messages_json": json.dumps(messages),
        "rendered_text": rendered,
    }
    assert check_row(row) == (2, 1)

    ids = tok.encode(row["rendered_text"], add_special_tokens=False)
    with pytest.raises(ValueError):
        build_assistant_only_labels(ids, [], 124900)
    labels = build_assistant_only_labels(ids, [124899, 63514, 207], 124900)
    for marker in (125017, 125018, 125025, 125026, 124899):
        assert labels[ids.index(marker)] == -100
    for marker in (124901, 124902, 125019, 125020, 125021, 125022, 125023, 125024):
        assert labels[ids.index(marker)] == marker
    assert labels.count(124900) == 2

    row["rendered_text"] = row["rendered_text"].replace("<function=read_file>", "<function=write_file>")
    with pytest.raises(ValueError, match="function mismatch"):
        check_row(row)


def test_reject_raw_tool_observation_and_repeated_thinking():
    row = {
        "messages_json": json.dumps([{"role": "tool"}, {"role": "assistant"}]),
        "tools_json": "[]",
        "rendered_text": (
            "<|startoftext|><|im_start|>tool\nraw result<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>Done.<|im_end|>\n"
        ),
    }
    with pytest.raises(ValueError, match="observation boundary"):
        check_row(row)
    row["rendered_text"] = row["rendered_text"].replace("raw result", "<tool_response>ok</tool_response>")
    assert check_row(row) == (1, 0)
    row["rendered_text"] = row["rendered_text"].replace("Done.", "<think></think>Done.")
    with pytest.raises(ValueError, match="reasoning boundary"):
        check_row(row)


def test_reject_uppercase_legacy_thought():
    row = {
        "messages_json": json.dumps([{"role": "assistant"}]),
        "tools_json": "[]",
        "rendered_text": (
            "<|startoftext|><|im_start|>assistant\n<think></think><THOUGHT>hi</THOUGHT>ok<|im_end|>\n"
        ),
    }
    with pytest.raises(ValueError, match="legacy tag"):
        check_row(row)

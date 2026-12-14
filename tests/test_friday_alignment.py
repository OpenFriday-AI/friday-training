import json

import pytest
from transformers import AutoTokenizer

from scripts.data.align_friday_prompts import ROOT, align, normalize_turn


@pytest.mark.parametrize("args", ['"args":{"folder":"Inbox"}', '"folder":"Inbox"', '"arguments":{"folder":"Inbox"}'])
def test_convert_ledger_action(args):
    turn = {"content": 'Checking.\n{"name":"check_email",'+args+'}'}
    assert normalize_turn(turn, True) == "check_email"
    assert turn["tool_calls"][0]["function"]["arguments"] == {"folder":"Inbox"}
    assert turn["content"] == ""


def test_malformed_actions_are_not_imitation_targets():
    for body in ('{"name":"read_file","args":{}}', '{"name":"not_a_tool","args":{}}',
                 '```python\nagent.done()\n```\n```python\nagent.click("Play")\n```'):
        with pytest.raises(ValueError):
            normalize_turn({"content":body}, True)


def test_leading_legacy_tags_to_native_field():
    turn = {"content":"<think></think><thought>x</thought>\n```python\nagent.done()\n```\nDone."}
    normalize_turn(turn, False)
    assert turn == {"thinking":"x", "content":"```python\nagent.done()\n```"}


def test_local_lfm3_template_and_runtime_schema_agree():
    path = ROOT/"models/LFM3-Omni-2B"
    if not path.exists():
        pytest.skip("local LFM3 tokenizer unavailable")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    assert tokenizer.encode("<think></think>", add_special_tokens=False) == [124901,124902]
    messages = [
        {"role":"user","content":"Step 1 (email): Check my inbox."},
        {"role":"assistant","content":'{"name":"check_email","args":{"folder":"Inbox"}}'},
        {"role":"tool","content":"No unread mail."},
        {"role":"assistant","content":"No unread mail."},
    ]
    row = dict(id="sample", source="test", category="tool_calling", modality="text",
               num_images=0, tools_json="[]", messages_json=json.dumps(messages))
    align(row, tokenizer)
    text = row["rendered_text"]
    assert "Friday" in text and text.count("<tools>") == 1
    assert "<think></think><tool_call>" in text
    assert "<function=check_email>" in text
    assert len(json.loads(row["tools_json"])) > 1


def test_legacy_action_must_have_matching_retry():
    from scripts.data.align_friday_prompts import remove_retried_actions
    messages = [
        {"role":"user", "content":"Goal\nStep step_1 (email): Read the inbox"},
        {"role":"assistant", "content":"<tool_call>check_email()</tool_call>"},
        {"role":"user", "content":"Step step_1_r1 (email): Read inbox"},
        {"role":"assistant", "content":"", "tool_calls":[{"function":{"name":"check_email","arguments":{}}}]},
    ]
    with pytest.raises(ValueError):
        remove_retried_actions(messages[:2])
    fixed = remove_retried_actions(messages)
    assert len(fixed) == 2
    assert fixed[0]["content"] == "Goal\nStep step_1_r1 (email): Read inbox"


def test_real_token_loss_mask_and_rendered_call_integrity():
    from scripts.data.audit_friday_tokens import check_row, check_tokenizer
    from src.lfm3_loop.dataset import build_assistant_only_labels

    path = ROOT/"models/LFM3-Omni-2B"
    if not path.exists():
        pytest.skip("local LFM3 tokenizer unavailable")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    check_tokenizer(tok.backend_tokenizer)
    messages = [
        {"role":"user","content":"Step 1 (email): Check inbox."},
        {"role":"assistant","content":'{"name":"check_email","args":{"folder":"Inbox"}}'},
        {"role":"tool","content":"No unread messages."},
        {"role":"assistant","content":"Your inbox has no unread messages."},
    ]
    row = dict(id="mask",source="test",category="tool_calling",modality="text",
               num_images=0,tools_json="[]",messages_json=json.dumps(messages))
    align(row, tok)
    assert check_row(row) == (2,1)
    ids = tok.encode(row["rendered_text"], add_special_tokens=False)
    with pytest.raises(ValueError):
        build_assistant_only_labels(ids, [], 124900)
    labels = build_assistant_only_labels(ids, [124899,63514,207], 124900)
    for marker in (125017,125018,125025,125026,124899):
        assert labels[ids.index(marker)] == -100
    for marker in (124901,124902,125019,125020,125021,125022,125023,125024):
        assert labels[ids.index(marker)] == marker
    assert labels.count(124900) == 2
    row["rendered_text"] = row["rendered_text"].replace("<function=check_email>", "<function=read_file>")
    with pytest.raises(ValueError, match="function mismatch"):
        check_row(row)


def test_swe_schemas_and_flat_parameter_normalization():
    from scripts.data.align_friday_prompts import repair_external
    from scripts.data.audit_friday_tokens import check_row
    path = ROOT/"models/LFM3-Omni-2B"
    if not path.exists():
        pytest.skip("local LFM3 tokenizer unavailable")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    for source, schemas in [
        ("SWE-bench/SWE-smith-trajectories", []),
        ("Salesforce/xlam-function-calling-60k", [{"name":"bash","parameters":{"command":{"type":"str"}}}]),
    ]:
        messages = [{"role":"user","content":"Show the current directory."},
                    {"role":"assistant","content":"","tool_calls":[
                        {"function":{"name":"bash","arguments":{"command":"pwd"}}}]}]
        row = dict(source=source,tools_json=json.dumps(schemas),num_images=0,messages_json=json.dumps(messages))
        repair_external(row, tok)
        assert check_row(row) == (1,1)
        schema = json.loads(row["tools_json"])[0]["parameters"]
        assert schema["properties"]["command"]["type"] == "string"


def test_reject_raw_tool_observation_and_repeated_thinking():
    from scripts.data.audit_friday_tokens import check_row
    row = dict(messages_json=json.dumps([{"role":"tool"},{"role":"assistant"}]),tools_json="[]")
    row["rendered_text"] = ("<|startoftext|><|im_start|>tool\nraw result<|im_end|>\n"
                            "<|im_start|>assistant\n<think></think>Done.<|im_end|>\n")
    with pytest.raises(ValueError, match="observation boundary"):
        check_row(row)
    row["rendered_text"] = row["rendered_text"].replace("raw result","<tool_response>ok</tool_response>")
    assert check_row(row) == (1,0)
    row["rendered_text"] = row["rendered_text"].replace("Done.", "<think></think>Done.")
    with pytest.raises(ValueError, match="reasoning boundary"):
        check_row(row)


def test_reject_uppercase_legacy_thought_and_preserve_object_properties():
    from scripts.data.audit_friday_tokens import check_row

    row = dict(messages_json=json.dumps([{"role": "assistant"}]), tools_json="[]")
    row["rendered_text"] = (
        "<|startoftext|><|im_start|>assistant\n<think></think><THOUGHT>hi</THOUGHT>ok<|im_end|>\n"
    )
    with pytest.raises(ValueError, match="legacy tag"):
        check_row(row)

    turn = {"content": "<THOUGHT>upper</THOUGHT>\n```python\nagent.done()\n```"}
    normalize_turn(turn, False)
    assert turn == {"thinking": "upper", "content": "```python\nagent.done()\n```"}

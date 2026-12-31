"""Cross-repo byte-for-byte parity tests for the frozen v4 Dual-Mode contract."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data.audit_friday_tokens import check_row, check_tokenizer  # noqa: E402
from scripts.data.docked_plan import (  # noqa: E402
    PLAN_GRAMMAR as TRAIN_PLAN_GRAMMAR,
    PLAN_PROMPT as TRAIN_PLAN_PROMPT,
)
from scripts.data.v4_friday_mode_contract import (  # noqa: E402
    CONTRACT_VERSION,
    DELTA_CURR_FRAME_LABEL,
    DELTA_PREV_FRAME_LABEL,
    build_v4_friday_mode_messages,
    get_v4_contract_fingerprint,
    load_openfriday_symbols,
    load_v4_docked_mode_system_prompt,
    load_v4_friday_mode_grammar,
    load_v4_friday_mode_system_prompt,
    load_v4_friday_mode_tool_schemas,
    render_v4_friday_mode_text,
    validate_friday_mode_tool_calls,
    verify_v4_contract_alignment,
)


def test_v4_contract_alignment_and_fingerprint_stability() -> None:
    info = verify_v4_contract_alignment()
    assert info["contract_version"] == CONTRACT_VERSION
    assert info["friday_mode_tool_count"] == 11
    assert info["docked_core_count"] == 24
    assert info["docked_total_with_knowledge"] >= 28
    assert info["max_actions_per_tick"] == 3
    assert info["fingerprint"] == get_v4_contract_fingerprint()
    assert len(info["fingerprint"]) == 64


def test_v4_docked_plan_matches_openfriday_verbatim() -> None:
    sym = load_openfriday_symbols()
    assert TRAIN_PLAN_PROMPT == sym["PLAN_PROMPT"]
    assert TRAIN_PLAN_GRAMMAR == sym["PLAN_GRAMMAR"]


def test_v4_friday_mode_byte_for_byte_runtime_parity() -> None:
    sym = load_openfriday_symbols()
    builder = sym["LiveMotorContextBuilder"]()

    kwargs = dict(
        text="Open Network settings",
        frame={
            "app_name": "Firefox",
            "window_title": "Settings",
            "frame_id": "frm-abc123",
            "dimensions": (1920, 1080),
        },
        recent_actions=["click(x=320, y=240) -> ok"],
        session_turns=[("Look for cats on the screen", "I do not see any cats on this screen.")],
        memory_refs=[
            SimpleNamespace(
                id="m-1",
                content="FridayMode: Open Network settings | Actions: click | Outcome: Opened Network settings",
            )
        ],
        user_speaking=False,
        interrupted=True,
        user_updates=["Actually open Display instead"],
        ui_changed=True,
        delta_summary="dhash_diff=18",
        accessibility_hint="button: Save",
    )

    live_inputs = builder.build(**kwargs)
    built = build_v4_friday_mode_messages(
        **kwargs,
        assistant_tool_calls=[
            {"name": "click", "arguments": {"x": 410, "y": 520}},
            {"name": "type_text", "arguments": {"text": "Display"}},
            {"name": "press_key", "arguments": {"key": "enter"}},
        ],
        has_image=True,
        has_prev_image=True,
    )

    # Exact byte-for-byte parity with OpenFriday LiveMotorContextBuilder
    assert built["system_prompt"] == live_inputs.system_prompt
    assert built["messages"][0]["content"] == live_inputs.system_prompt
    assert built["user_text"] == live_inputs.text
    assert built["grammar"] == live_inputs.grammar
    assert "root ::= (tool-batch | plain-text)" in built["grammar"]
    assert "tool-batch ::= tool-call (ws tool-call (ws tool-call)?)?" in built["grammar"]

    # Static system prefix stays identical across different frames/ticks
    other = build_v4_friday_mode_messages(
        text="Scroll down",
        frame={"app_name": "VSCode", "frame_id": "frm-999", "dimensions": (2560, 1440)},
        assistant_tool_calls=[{"name": "scroll", "arguments": {"clicks": -3}}],
        has_image=True,
        has_prev_image=False,
    )
    assert other["system_prompt"] == live_inputs.system_prompt
    assert "Live desktop state:" not in built["system_prompt"]
    assert "frm-abc123" not in built["system_prompt"]

    # Delta-frame part order matches OpenFriday `inference_connector.py`
    parts = built["messages"][1]["content"]
    assert [p["type"] for p in parts] == ["text", "image", "text", "image", "text"]
    assert parts[0]["text"] == DELTA_PREV_FRAME_LABEL
    assert parts[2]["text"] == DELTA_CURR_FRAME_LABEL
    assert parts[4]["text"] == live_inputs.text


def test_v4_friday_mode_validation_blocks_unsafe_batches_and_leakage() -> None:
    # Reject >3 actions per tick
    with pytest.raises(ValueError, match="at most 3"):
        validate_friday_mode_tool_calls(
            [{"name": "wait", "arguments": {"seconds": 1}} for _ in range(4)]
        )

    # Reject two blind clicks in one micro-batch
    with pytest.raises(ValueError, match="blind coordinate"):
        validate_friday_mode_tool_calls(
            [
                {"name": "click", "arguments": {"x": 100, "y": 200}},
                {"name": "click", "arguments": {"x": 300, "y": 400}},
            ]
        )

    # Reject out-of-range coordinates
    with pytest.raises(ValueError, match="outside \\[0, 1000\\]"):
        validate_friday_mode_tool_calls(
            [{"name": "click", "arguments": {"x": 1200, "y": 200}}]
        )

    # Reject non-friday-mode tool
    with pytest.raises(ValueError, match="not in Friday Mode v4"):
        validate_friday_mode_tool_calls([{"name": "bash", "arguments": {"command": "ls"}}])

    # Reject narration preamble alongside tool call
    with pytest.raises(ValueError, match="without narration preamble"):
        build_v4_friday_mode_messages(
            text="Click Save",
            assistant_content="Sure, clicking Save now.",
            assistant_tool_calls=[{"name": "click", "arguments": {"x": 500, "y": 500}}],
        )

    # Reject <think> tags in plain-text reply
    with pytest.raises(ValueError, match="<think>"):
        build_v4_friday_mode_messages(
            text="Do you see cats?",
            assistant_content="<think>looking</think>No cats visible.",
        )


def test_v4_friday_mode_renders_through_real_lfm3_template_and_passes_audit() -> None:
    model_path = ROOT / "models/LFM3-Omni-2B"
    if not model_path.exists():
        pytest.skip("local LFM3 tokenizer unavailable")
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=False)
    check_tokenizer(tok.backend_tokenizer)

    built = build_v4_friday_mode_messages(
        text="Search for Display settings",
        frame={"app_name": "Settings", "frame_id": "f1", "dimensions": (1920, 1080)},
        assistant_tool_calls=[
            {"name": "click", "arguments": {"x": 200, "y": 150}},
            {"name": "type_text", "arguments": {"text": "Display"}},
            {"name": "press_key", "arguments": {"key": "enter"}},
        ],
        has_image=True,
        has_prev_image=True,
    )
    rendered = render_v4_friday_mode_text(built["messages"], tok)

    # Must contain <tools> EXACTLY once (never duplicated)
    assert rendered.count("<tools>") == 1
    assert rendered.count("</tools>") == 1
    # Must contain 2 vision spans (prev + current frame)
    assert rendered.count("<|vision_start|><|image|><|vision_end|>") == 2
    # Empty <think></think> pair only (zero non-empty reasoning leakage)
    assert "<think></think><tool_call>" in rendered
    assistant_part = rendered.split("<|im_start|>assistant\n", 1)[1]
    assert assistant_part.count("<tool_call>") == 3

    row = {
        "id": "v4_parity_sample",
        "source": "v4_parity_test",
        "category": "friday_mode_v4",
        "num_images": 2,
        "tools_json": json.dumps(built["tools"]),
        "messages_json": json.dumps(built["messages"]),
        "rendered_text": rendered,
    }
    assert check_row(row) == (1, 3)

    # Docked prompt sanity check
    docked_sys = load_v4_docked_mode_system_prompt(include_knowledge=True, include_gui=True)
    assert docked_sys.count("<tools>") == 1
    assert "DOCKED" not in docked_sys or "Docked Mode" in docked_sys
    assert len(load_v4_friday_mode_tool_schemas()) == 11
    assert load_v4_friday_mode_system_prompt() == built["system_prompt"]
    assert "tool-batch" in load_v4_friday_mode_grammar()

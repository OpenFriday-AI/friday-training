"""Cross-repo parity tests for the frozen v5 Unified Skydive Contract."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data.v5_contract import (  # noqa: E402
    CONTRACT_VERSION,
    EXPECTED_FRIDAY_MODE_V5_TOOLS,
    build_v5_friday_mode_messages,
    get_v5_contract_fingerprint,
    load_openfriday_v5_symbols,
    load_v5_friday_mode_grammar,
    verify_v5_contract_alignment,
)


def test_v5_contract_alignment_and_fingerprint() -> None:
    report = verify_v5_contract_alignment()
    assert report["contract_version"] == CONTRACT_VERSION
    assert report["friday_mode_tool_count"] == 11
    assert tuple(report["friday_mode_tools"]) == EXPECTED_FRIDAY_MODE_V5_TOOLS
    assert report["docked_core_count"] == 24
    assert report["docked_total_with_knowledge"] >= 28
    assert len(get_v5_contract_fingerprint()) == 64


def test_v5_message_builder_matches_openfriday_runtime_byte_for_byte() -> None:
    sym = load_openfriday_v5_symbols()
    builder = sym["LiveMotorContextBuilder"]()
    frame = {
        "frame_id": "frm-99",
        "app_name": "GarageBand",
        "window_title": "Track 1",
        "dimensions": (1920, 1080),
    }
    ti = builder.build(
        text="Slice region at bar 4",
        frame=frame,
        ts_ms=123456,
        dt_ms=180,
        motor_profile="ultrafast",
        ui_changed=True,
        delta_summary="dhash_diff=14",
        inspect_crop_bounds=(400, 300, 600, 500),
    )
    msgs = build_v5_friday_mode_messages(
        user_text="Slice region at bar 4",
        frame=frame,
        ts_ms=123456,
        dt_ms=180,
        motor_profile="ultrafast",
        ui_changed=True,
        delta_summary="dhash_diff=14",
        inspect_crop_bounds=(400, 300, 600, 500),
        assistant_tool_calls=[
            {"name": "drag", "arguments": {"from_x": 420, "from_y": 350, "to_x": 580, "to_y": 350}}
        ],
    )
    assert msgs[0]["content"] == ti.system_prompt
    assert msgs[1]["content"] == ti.text
    assert msgs[2]["thinking"] == ""
    assert "ts_ms=123456" in msgs[1]["content"]
    assert "dt_ms=180" in msgs[1]["content"]
    assert "motor=ultrafast" in msgs[1]["content"]


def test_v5_grammar_allows_all_11_tools_and_forbids_think() -> None:
    grammar = load_v5_friday_mode_grammar()
    assert "thought-prefix" not in grammar
    for tool in EXPECTED_FRIDAY_MODE_V5_TOOLS:
        assert f'"{tool}"' in grammar

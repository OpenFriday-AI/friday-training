"""Frozen OpenFriday v5 Unified Skydive Contract (single source of truth for friday-loop-train)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data.prepare_dataset import resolve_openfriday_dir  # noqa: E402

CONTRACT_VERSION = "v5.0.0"

EXPECTED_FRIDAY_MODE_V5_TOOLS: tuple[str, ...] = (
    "click",
    "delegate_docked",
    "drag",
    "draw_overlay",
    "inspect_region",
    "key_hold",
    "move_mouse",
    "press_key",
    "scroll",
    "type_text",
    "wait",
)

COORD_PARAM_KEYS: tuple[str, ...] = ("x", "y", "from_x", "from_y", "to_x", "to_y")
BLIND_COORD_TOOLS: frozenset[str] = frozenset({"click", "drag", "move_mouse"})
DELTA_PREV_FRAME_LABEL = "Previous frame (before last action):"
DELTA_CURR_FRAME_LABEL = "Current frame:"
INSPECT_CROP_LABEL = "High-resolution inspect crop:"

SAMPLE_SPECIALIST_MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "mcp__github__list_issues",
        "description": "List open or closed issues in a GitHub repository via MCP.",
        "parameters": {
            "type": "object",
            "properties": {
                "repo": {"type": "string", "description": "Repository in owner/name format"},
                "state": {"type": "string", "enum": ["open", "closed", "all"]},
                "limit": {"type": "integer"},
            },
            "required": ["repo"],
        },
    },
    {
        "name": "mcp__media_gen__render_video",
        "description": "Drive an external specialist generative model via MCP to render a synced media artifact.",
        "parameters": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "audio_path": {"type": "string"},
                "reference_image_path": {"type": "string"},
                "output_path": {"type": "string"},
            },
            "required": ["prompt", "output_path"],
        },
    },
]


def _ensure_openfriday_on_path() -> Path:
    of_dir = resolve_openfriday_dir(ROOT)
    if of_dir is None:
        raise RuntimeError("Could not locate sibling OpenFriday repository.")
    of_str = str(of_dir)
    if of_str not in sys.path:
        sys.path.insert(0, of_str)
    return of_dir


def load_openfriday_v5_symbols() -> dict[str, Any]:
    """Import live v5 contract symbols directly from OpenFriday."""
    _ensure_openfriday_on_path()
    from friday_harness.grammars import build_xml_tool_grammar
    from friday_harness.knowledge_tools import register_knowledge_tools
    from friday_harness.runtime.context import (
        DOCKED_MODE_SYSTEM_PROMPT,
        FRIDAY_MODE_SYSTEM_PROMPT,
        ContextBuilder,
        LiveMotorContextBuilder,
    )
    from friday_harness.runtime.memory import MemoryCore
    from friday_harness.runtime.policy import scale_coordinate_args
    from friday_harness.tool_registry import CORE_TOOL_NAMES, FRIDAY_MODE_TOOL_NAMES, ToolRegistry

    return {
        "FRIDAY_MODE_SYSTEM_PROMPT": FRIDAY_MODE_SYSTEM_PROMPT,
        "DOCKED_MODE_SYSTEM_PROMPT": DOCKED_MODE_SYSTEM_PROMPT,
        "ContextBuilder": ContextBuilder,
        "LiveMotorContextBuilder": LiveMotorContextBuilder,
        "FRIDAY_MODE_TOOL_NAMES": tuple(FRIDAY_MODE_TOOL_NAMES),
        "CORE_TOOL_NAMES": tuple(CORE_TOOL_NAMES),
        "ToolRegistry": ToolRegistry,
        "build_xml_tool_grammar": build_xml_tool_grammar,
        "register_knowledge_tools": register_knowledge_tools,
        "MemoryCore": MemoryCore,
        "scale_coordinate_args": scale_coordinate_args,
    }


def load_v5_friday_mode_tool_schemas() -> list[dict[str, Any]]:
    sym = load_openfriday_v5_symbols()
    reg = sym["ToolRegistry"](profile="friday_mode")
    return reg.get_schemas(sym["FRIDAY_MODE_TOOL_NAMES"])


def load_v5_friday_mode_system_prompt() -> str:
    sym = load_openfriday_v5_symbols()
    builder = sym["LiveMotorContextBuilder"]()
    return builder.build(text="ping").system_prompt


def load_v5_friday_mode_grammar(
    *,
    max_actions_per_tick: int | None = None,
    require_tool: bool = False,
) -> str:
    sym = load_openfriday_v5_symbols()
    limit = (
        sym["LiveMotorContextBuilder"].DEFAULT_MAX_ACTIONS_PER_TICK
        if max_actions_per_tick is None
        else int(max_actions_per_tick)
    )
    return sym["build_xml_tool_grammar"](
        sym["FRIDAY_MODE_TOOL_NAMES"],
        allow_thinking=False,
        require_tool=require_tool,
        max_tool_calls=limit,
    )


def load_v5_docked_tool_schemas(
    *,
    include_knowledge: bool = True,
    include_gui: bool = True,
    include_specialist_mcp: bool = False,
) -> list[dict[str, Any]]:
    sym = load_openfriday_v5_symbols()
    reg = sym["ToolRegistry"](profile="core")
    if include_knowledge:
        mem = sym["MemoryCore"](db_path=Path(":memory:"))
        try:
            sym["register_knowledge_tools"](reg, memory_core=mem)
        finally:
            mem.close()
    schemas = reg.get_schemas(reg.list_names(include_gui=include_gui))
    if include_specialist_mcp:
        seen = {s["name"] for s in schemas}
        for spec in SAMPLE_SPECIALIST_MCP_TOOLS:
            if spec["name"] not in seen:
                schemas.append(spec)
    return sorted(schemas, key=lambda s: s["name"])


def build_v5_friday_mode_messages(
    *,
    user_text: str = "",
    frame: Mapping[str, Any] | None = None,
    recent_actions: Sequence[str] = (),
    session_turns: Sequence[Sequence[str]] = (),
    user_updates: Sequence[str] = (),
    interrupted: bool = False,
    ui_changed: bool | None = None,
    delta_summary: str = "",
    ts_ms: int | None = None,
    dt_ms: int | None = None,
    motor_profile: str = "standard",
    image_path: str | None = None,
    prev_image_path: str | None = None,
    inspect_crop_path: str | None = None,
    inspect_crop_bounds: tuple[int, int, int, int] | None = None,
    assistant_content: str = "",
    assistant_tool_calls: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build a canonical v5 Friday Mode training message list matching OpenFriday byte-for-byte."""
    sym = load_openfriday_v5_symbols()
    builder = sym["LiveMotorContextBuilder"]()
    ti = builder.build(
        text=user_text,
        frame=frame,
        recent_actions=recent_actions,
        session_turns=session_turns,
        user_updates=user_updates,
        interrupted=interrupted,
        ui_changed=ui_changed,
        delta_summary=delta_summary,
        ts_ms=ts_ms,
        dt_ms=dt_ms,
        motor_profile=motor_profile,
        inspect_crop_bounds=inspect_crop_bounds,
    )
    user_content: Any
    if image_path or prev_image_path or inspect_crop_path:
        parts: list[dict[str, Any]] = []
        if prev_image_path:
            parts.append({"type": "text", "text": DELTA_PREV_FRAME_LABEL})
            parts.append({"type": "image", "path": prev_image_path})
        if image_path:
            if prev_image_path:
                parts.append({"type": "text", "text": DELTA_CURR_FRAME_LABEL})
            parts.append({"type": "image", "path": image_path})
        if inspect_crop_path:
            parts.append({"type": "text", "text": INSPECT_CROP_LABEL})
            parts.append({"type": "image", "path": inspect_crop_path})
        parts.append({"type": "text", "text": ti.text})
        user_content = parts
    else:
        user_content = ti.text

    assistant_msg: dict[str, Any] = {
        "role": "assistant",
        "thinking": "",
        "content": assistant_content,
    }
    if assistant_tool_calls:
        assistant_msg["tool_calls"] = [dict(tc) for tc in assistant_tool_calls]

    return [
        {"role": "system", "content": ti.system_prompt},
        {"role": "user", "content": user_content},
        assistant_msg,
    ]


def get_v5_contract_fingerprint() -> str:
    sym = load_openfriday_v5_symbols()
    payload = {
        "contract_version": CONTRACT_VERSION,
        "friday_mode_system_prompt": sym["FRIDAY_MODE_SYSTEM_PROMPT"],
        "friday_mode_tools": load_v5_friday_mode_tool_schemas(),
        "friday_mode_grammar": load_v5_friday_mode_grammar(),
        "docked_mode_system_prompt": sym["DOCKED_MODE_SYSTEM_PROMPT"],
        "delta_prev_label": DELTA_PREV_FRAME_LABEL,
        "delta_curr_label": DELTA_CURR_FRAME_LABEL,
        "inspect_crop_label": INSPECT_CROP_LABEL,
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def verify_v5_contract_alignment() -> dict[str, Any]:
    """Assert strict byte-for-byte v5 contract alignment between OpenFriday and friday-loop-train."""
    sym = load_openfriday_v5_symbols()
    fm_tools = load_v5_friday_mode_tool_schemas()
    fm_names = tuple(t["name"] for t in fm_tools)
    fm_sys = load_v5_friday_mode_system_prompt()
    fm_grammar = load_v5_friday_mode_grammar()
    core_tools = load_v5_docked_tool_schemas(include_knowledge=False, include_gui=True)
    docked_tools = load_v5_docked_tool_schemas(include_knowledge=True, include_gui=True)

    assert fm_names == EXPECTED_FRIDAY_MODE_V5_TOOLS, f"Expected {EXPECTED_FRIDAY_MODE_V5_TOOLS}, got {fm_names}"
    assert "root ::= (tool-batch | plain-text)" in fm_grammar
    assert "thought-prefix" not in fm_grammar
    assert "Live desktop state:" not in fm_sys
    assert "frame=" not in fm_sys
    assert "output_mode" not in fm_sys
    assert len(core_tools) == 24

    by_name = {t["name"]: t for t in fm_tools}
    assert set(by_name["drag"]["parameters"]["required"]) == {"from_x", "from_y", "to_x", "to_y"}
    assert "modifier" in by_name["click"]["parameters"]["properties"]
    assert "action" in by_name["click"]["parameters"]["properties"]
    assert {"x", "y", "dx", "dy", "axis"}.issubset(by_name["scroll"]["parameters"]["properties"])
    assert "until" in by_name["wait"]["parameters"]["properties"]
    assert {"primitives", "frames", "fps", "ttl_ms", "clear"}.issubset(by_name["draw_overlay"]["parameters"]["properties"])
    assert {"x", "y", "radius"}.issubset(by_name["inspect_region"]["parameters"]["properties"])
    assert {"goal", "wait"}.issubset(by_name["delegate_docked"]["parameters"]["properties"])

    return {
        "contract_version": CONTRACT_VERSION,
        "fingerprint": get_v5_contract_fingerprint(),
        "friday_mode_tool_count": len(fm_tools),
        "friday_mode_tools": list(fm_names),
        "docked_core_count": len(core_tools),
        "docked_total_with_knowledge": len(docked_tools),
        "system_prompt_chars": len(fm_sys),
    }


if __name__ == "__main__":
    print(json.dumps(verify_v5_contract_alignment(), indent=2))

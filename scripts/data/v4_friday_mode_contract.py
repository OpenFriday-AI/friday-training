"""
Frozen OpenFriday v4 Dual-Mode Harness Contract for `friday-loop-train`.

Unlike legacy `v3_harness_contract.py` (kept frozen for paper ablations), this
module imports prompts, tool schemas, grammar builders, and context rendering
directly from the sibling `OpenFriday` repository so SFT data matches the live
runtime byte-for-byte with zero prompt drift.

Key invariants (Friday Mode `friday_mode`):
  1. Static system prefix: `FRIDAY_MODE_SYSTEM_PROMPT` + sorted `<tools>...</tools>`
     block for the 7 pure desktop tools (`click`, `drag`, `highlight`, `press_key`,
     `scroll`, `type_text`, `wait`). NEVER contains `Live desktop state:`,
     `frame_id`, or `output_mode` hints so KV / `ShortConv` prefix caching hits.
  2. Dynamic user turn: rendered directly via `LiveMotorContextBuilder.build()`.
     When a delta frame is supplied (`prev_image_path` / `prev_image_base64`), the
     user message uses `inference_connector.py`'s exact part ordering:
       - "Previous frame (before last action):" + prev image
       - "Current frame:" + current image
       - formatted text block
  3. Micro-batching: 1..3 safe sequential `<tool_call>` blocks (`tool-batch` in
     GBNF); never two blind coordinate actions (`click`/`drag`) in one turn.
  4. Zero reasoning leakage: `thinking` must be empty in `friday_mode` (LFM3's
     native `chat_template.jinja` renders the empty `<think></think>` pair).
"""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data.prepare_dataset import resolve_openfriday_dir  # noqa: E402

CONTRACT_VERSION = "v4.0.0"

DELTA_PREV_FRAME_LABEL = "Previous frame (before last action):"
DELTA_CURR_FRAME_LABEL = "Current frame:"
DEFAULT_OBSERVE_TEXT = "Continue observing or acting on the current screen."

# Coordinate-dependent actions that must re-observe before repeating blindly.
BLIND_COORD_TOOLS: frozenset[str] = frozenset({"click", "drag"})
COORD_PARAM_KEYS: tuple[str, ...] = ("x", "y", "to_x", "to_y")
ALLOWED_MODES: tuple[str, ...] = ("friday_mode", "docked")

SAMPLE_MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "mcp__github__list_issues",
        "description": "List open or closed issues in a GitHub repository via MCP.",
        "parameters": {
            "type": "object",
            "properties": {
                "repo": {"type": "string", "description": "Repository in owner/name format"},
                "state": {"type": "string", "description": "open | closed | all"},
                "limit": {"type": "integer", "description": "Maximum issues to return"},
            },
            "required": ["repo"],
        },
    },
    {
        "name": "mcp__calendar__create_event",
        "description": "Create a calendar event via MCP (requires user confirmation for external invites).",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Event title"},
                "start_iso": {"type": "string", "description": "ISO-8601 start timestamp"},
                "duration_min": {"type": "integer", "description": "Duration in minutes"},
            },
            "required": ["title", "start_iso"],
        },
    },
    {
        "name": "mcp__slack__post_message",
        "description": "Post a message to a Slack channel via MCP (external side effect; requires approval).",
        "parameters": {
            "type": "object",
            "properties": {
                "channel": {"type": "string", "description": "Channel name or ID"},
                "text": {"type": "string", "description": "Message text"},
            },
            "required": ["channel", "text"],
        },
    },
]


def _ensure_openfriday_on_path() -> Path:
    of_dir = resolve_openfriday_dir(ROOT)
    if of_dir is None:
        raise RuntimeError(
            "Could not locate OpenFriday repository. "
            "Set OPENFRIDAY_DIR or place OpenFriday alongside friday-loop-train."
        )
    of_str = str(of_dir)
    if of_str not in sys.path:
        sys.path.insert(0, of_str)
    return of_dir


def load_openfriday_symbols() -> dict[str, Any]:
    """Import live OpenFriday Dual-Mode contract symbols directly (single source of truth)."""
    _ensure_openfriday_on_path()
    from friday_harness.grammars import build_xml_tool_grammar
    from friday_harness.knowledge_tools import register_knowledge_tools
    from friday_harness.runtime.context import (
        DOCKED_MODE_SYSTEM_PROMPT,
        FRIDAY_MODE_SYSTEM_PROMPT,
        ContextBuilder,
        LiveMotorContextBuilder,
    )
    from friday_harness.runtime.docked_plan import (
        PLAN_CATEGORY,
        PLAN_GRAMMAR,
        PLAN_PROMPT,
    )
    from friday_harness.runtime.memory import MemoryCore
    from friday_harness.tool_registry import FRIDAY_MODE_TOOL_NAMES, ToolRegistry

    return {
        "FRIDAY_MODE_SYSTEM_PROMPT": FRIDAY_MODE_SYSTEM_PROMPT,
        "DOCKED_MODE_SYSTEM_PROMPT": DOCKED_MODE_SYSTEM_PROMPT,
        "ContextBuilder": ContextBuilder,
        "LiveMotorContextBuilder": LiveMotorContextBuilder,
        "FRIDAY_MODE_TOOL_NAMES": tuple(FRIDAY_MODE_TOOL_NAMES),
        "ToolRegistry": ToolRegistry,
        "build_xml_tool_grammar": build_xml_tool_grammar,
        "register_knowledge_tools": register_knowledge_tools,
        "MemoryCore": MemoryCore,
        "PLAN_CATEGORY": PLAN_CATEGORY,
        "PLAN_GRAMMAR": PLAN_GRAMMAR,
        "PLAN_PROMPT": PLAN_PROMPT,
    }


def load_v4_friday_mode_tool_schemas() -> list[dict[str, Any]]:
    """Return the exact sorted 7-tool schemas used by `ToolRegistry.to_native_tools_block()`."""
    sym = load_openfriday_symbols()
    reg = sym["ToolRegistry"](profile="friday_mode")
    return reg.get_schemas(sym["FRIDAY_MODE_TOOL_NAMES"])


def load_v4_friday_mode_system_prompt() -> str:
    """Return the exact static system prefix emitted by `LiveMotorContextBuilder`."""
    sym = load_openfriday_symbols()
    builder = sym["LiveMotorContextBuilder"]()
    ti = builder.build(text="ping")
    return ti.system_prompt


def load_v4_friday_mode_grammar(
    *,
    max_actions_per_tick: int | None = None,
    require_tool: bool = False,
) -> str:
    """Return the exact GBNF grammar emitted by `LiveMotorContextBuilder`."""
    sym = load_openfriday_symbols()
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


def load_v4_docked_mode_tool_schemas(
    *,
    include_knowledge: bool = True,
    include_gui: bool = True,
    include_mcp_samples: bool = False,
    subset: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Return sorted Docked Mode Core-24 (+ Knowledge Delegation / sample MCP) schemas."""
    sym = load_openfriday_symbols()
    reg = sym["ToolRegistry"](profile="core")
    if include_knowledge:
        mem = sym["MemoryCore"](db_path=Path(":memory:"))
        try:
            sym["register_knowledge_tools"](reg, memory_core=mem)
        finally:
            mem.close()
    names = reg.list_names(include_gui=include_gui)
    schemas = reg.get_schemas(names)
    if include_mcp_samples:
        seen = {s["name"] for s in schemas}
        for mcp_tool in SAMPLE_MCP_TOOLS:
            if mcp_tool["name"] not in seen:
                schemas.append(mcp_tool)
                seen.add(mcp_tool["name"])
    if subset is not None:
        schemas = [s for s in schemas if s["name"] in subset]
    return sorted(schemas, key=lambda s: s["name"])


def load_v4_docked_mode_system_prompt(
    *,
    include_knowledge: bool = True,
    include_gui: bool = True,
) -> str:
    """Return the Docked Mode system message (`DOCKED_MODE_SYSTEM_PROMPT` + sorted `<tools>`)."""
    sym = load_openfriday_symbols()
    reg = sym["ToolRegistry"](profile="core")
    if include_knowledge:
        mem = sym["MemoryCore"](db_path=Path(":memory:"))
        try:
            sym["register_knowledge_tools"](reg, memory_core=mem)
        finally:
            mem.close()
    names = reg.list_names(include_gui=include_gui)
    tool_block = reg.to_native_tools_block(names)
    return "\n\n".join(p for p in (sym["DOCKED_MODE_SYSTEM_PROMPT"], tool_block) if p)


def validate_friday_mode_tool_calls(
    tool_calls: Sequence[Mapping[str, Any]],
    *,
    schemas_by_name: Mapping[str, Mapping[str, Any]] | None = None,
    max_actions_per_tick: int = 3,
) -> None:
    """Validate Friday Mode assistant tool calls against v4 safety & schema rules."""
    if len(tool_calls) > max_actions_per_tick:
        raise ValueError(
            f"Friday Mode allows at most {max_actions_per_tick} tool calls per tick, got {len(tool_calls)}"
        )

    if schemas_by_name is None:
        schemas_by_name = {s["name"]: s for s in load_v4_friday_mode_tool_schemas()}

    coord_calls_seen = 0
    for idx, call in enumerate(tool_calls):
        fn = call.get("function", call)
        name = str(fn.get("name") or "")
        args = fn.get("arguments")
        if name not in schemas_by_name:
            raise ValueError(f"Tool '{name}' is not in Friday Mode v4 profile")
        if not isinstance(args, Mapping):
            raise ValueError(f"Tool '{name}' arguments must be a mapping, got {type(args).__name__}")

        params = schemas_by_name[name].get("parameters") or {}
        required = set(params.get("required") or [])
        props = params.get("properties") or {}
        missing = required - set(args.keys())
        if missing:
            raise ValueError(f"Tool '{name}' missing required args: {sorted(missing)}")
        extra = set(args.keys()) - set(props.keys())
        if extra:
            raise ValueError(f"Tool '{name}' has undeclared args: {sorted(extra)}")

        for key in COORD_PARAM_KEYS:
            if key in args:
                val = args[key]
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ValueError(f"Tool '{name}' coordinate '{key}' must be numeric, got {val!r}")
                if not (0 <= val <= 1000):
                    raise ValueError(f"Tool '{name}' coordinate '{key}'={val} outside [0, 1000]")

        if name in BLIND_COORD_TOOLS:
            coord_calls_seen += 1
            if coord_calls_seen >= 2:
                raise ValueError(
                    f"Micro-batch cannot chain >=2 blind coordinate actions (hit '{name}' at index {idx}); "
                    "runtime splits to re-observe after a coordinate action."
                )


def build_v4_friday_mode_messages(
    *,
    text: str = "",
    assistant_content: str = "",
    assistant_tool_calls: Sequence[Mapping[str, Any]] = (),
    frame: Mapping[str, Any] | None = None,
    recent_actions: Sequence[str] = (),
    session_turns: Sequence[Sequence[str]] = (),
    memory_refs: Sequence[Any] = (),
    user_speaking: bool = False,
    interrupted: bool = False,
    user_updates: Sequence[str] = (),
    ui_changed: bool | None = None,
    delta_summary: str = "",
    accessibility_hint: str = "",
    has_image: bool = True,
    has_prev_image: bool = False,
    max_actions_per_tick: int | None = None,
) -> dict[str, Any]:
    """
    Build a v4 Friday Mode SFT record whose `system` and `user` text are generated
    by `OpenFriday`'s live `LiveMotorContextBuilder` verbatim.

    Returns `{messages, tools, grammar, system_prompt, user_text}`.
    NOTE: `<tools>...</tools>` is already embedded inside `messages[0]["content"]`
    (matching `llama-server` / `inference_connector.py` prefix caching). When calling
    `tokenizer.apply_chat_template(messages, ...)`, pass `tools=None` so `<tools>`
    is not emitted twice.
    """
    sym = load_openfriday_symbols()
    limit = (
        sym["LiveMotorContextBuilder"].DEFAULT_MAX_ACTIONS_PER_TICK
        if max_actions_per_tick is None
        else max(1, min(5, int(max_actions_per_tick)))
    )
    builder = sym["LiveMotorContextBuilder"](max_actions_per_tick=limit)
    build_kwargs = dict(
        text=text,
        recent_actions=recent_actions,
        session_turns=session_turns,
        memory_refs=memory_refs,
        frame=frame,
        user_speaking=user_speaking,
        interrupted=interrupted,
        user_updates=user_updates,
        ui_changed=ui_changed,
        delta_summary=delta_summary,
        accessibility_hint=accessibility_hint,
    )
    if "max_actions_per_tick" in inspect.signature(builder.build).parameters:
        build_kwargs["max_actions_per_tick"] = limit
    ti = builder.build(**build_kwargs)

    if has_prev_image and not has_image:
        raise ValueError("has_prev_image=True requires has_image=True")

    tools = load_v4_friday_mode_tool_schemas()
    schemas_by_name = {t["name"]: t for t in tools}

    # Verify static prefix never leaks per-tick state or output_mode hints
    for forbidden in ("Live desktop state:", "frame=", "output_mode", "output=voice", "output=text"):
        if forbidden in ti.system_prompt:
            raise ValueError(f"Static prefix leak detected in Friday Mode system_prompt: {forbidden!r}")

    if assistant_tool_calls:
        validate_friday_mode_tool_calls(
            assistant_tool_calls,
            schemas_by_name=schemas_by_name,
            max_actions_per_tick=limit,
        )
        if assistant_content.strip():
            raise ValueError("Friday Mode action turns must emit tool calls without narration preamble")
    elif not assistant_content.strip():
        raise ValueError("Friday Mode assistant turn must have either tool_calls or plain-text reply")
    elif "<think>" in assistant_content or "</think>" in assistant_content:
        raise ValueError("Friday Mode plain-text reply must not contain <think> tags")

    # Build user content matching `OpenFriday/friday_bridge/inference_connector.py`
    effective_user_text = ti.text or DEFAULT_OBSERVE_TEXT
    if has_image:
        user_content: str | list[dict[str, str]] = []
        if has_prev_image:
            user_content.append({"type": "text", "text": DELTA_PREV_FRAME_LABEL})
            user_content.append({"type": "image"})
            user_content.append({"type": "text", "text": DELTA_CURR_FRAME_LABEL})
        user_content.append({"type": "image"})
        user_content.append({"type": "text", "text": effective_user_text})
    else:
        user_content = effective_user_text

    assistant_msg: dict[str, Any] = {
        "role": "assistant",
        "thinking": "",
        "content": assistant_content,
    }
    if assistant_tool_calls:
        assistant_msg["tool_calls"] = [
            {
                "type": "function",
                "function": {
                    "name": (c.get("function", c))["name"],
                    "arguments": dict((c.get("function", c))["arguments"]),
                },
            }
            for c in assistant_tool_calls
        ]

    messages = [
        {"role": "system", "content": ti.system_prompt},
        {"role": "user", "content": user_content},
        assistant_msg,
    ]
    return {
        "messages": messages,
        "tools": tools,
        "grammar": ti.grammar,
        "system_prompt": ti.system_prompt,
        "user_text": effective_user_text,
    }


def render_v4_friday_mode_text(
    messages: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    add_generation_prompt: bool = False,
) -> str:
    """
    Render a v4 Friday Mode message sequence using the official LFM3 chat template.

    Passes `tools=None` because `<tools>...</tools>` is already embedded inside
    `messages[0]["content"]` (exact match with `OpenFriday` runtime prefix caching).
    """
    return tokenizer.apply_chat_template(
        list(messages),
        tools=None,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=False,
        preserve_thinking=True,
    )


def get_v4_contract_fingerprint() -> str:
    """Return a deterministic SHA-256 hash of the frozen v4 Dual-Mode contract."""
    sym = load_openfriday_symbols()
    payload = {
        "contract_version": CONTRACT_VERSION,
        "friday_mode_system_prompt": sym["FRIDAY_MODE_SYSTEM_PROMPT"],
        "friday_mode_tools": load_v4_friday_mode_tool_schemas(),
        "friday_mode_grammar": load_v4_friday_mode_grammar(),
        "docked_mode_system_prompt": sym["DOCKED_MODE_SYSTEM_PROMPT"],
        "docked_plan_prompt": sym["PLAN_PROMPT"],
        "docked_plan_grammar": sym["PLAN_GRAMMAR"],
        "delta_prev_label": DELTA_PREV_FRAME_LABEL,
        "delta_curr_label": DELTA_CURR_FRAME_LABEL,
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def verify_v4_contract_alignment() -> dict[str, Any]:
    """Verify live alignment with sibling `OpenFriday` repository."""
    sym = load_openfriday_symbols()
    fm_tools = load_v4_friday_mode_tool_schemas()
    fm_names = [t["name"] for t in fm_tools]
    fm_sys = load_v4_friday_mode_system_prompt()
    fm_grammar = load_v4_friday_mode_grammar()
    docked_tools = load_v4_docked_mode_tool_schemas(include_knowledge=True, include_gui=True)

    assert len(fm_tools) == 11, f"Expected 11 Friday Mode v5 tools, got {len(fm_tools)}"
    assert fm_names == sorted(sym["FRIDAY_MODE_TOOL_NAMES"]), "Friday Mode tools must stay sorted"
    assert "root ::= (tool-batch | plain-text)" in fm_grammar, "Expected tool-batch grammar"
    assert "thought-prefix" not in fm_grammar, "Friday Mode grammar must forbid <think>"
    assert "Live desktop state:" not in fm_sys, "Dynamic state leaked into static system_prompt"
    assert "frame=" not in fm_sys, "Dynamic frame leaked into static system_prompt"
    assert "output_mode" not in fm_sys, "output_mode leaked into static system_prompt"

    core_tools = load_v4_docked_mode_tool_schemas(include_knowledge=False, include_gui=True)
    assert len(core_tools) == 24, f"Expected 24 Core tools, got {len(core_tools)}"

    return {
        "contract_version": CONTRACT_VERSION,
        "fingerprint": get_v4_contract_fingerprint(),
        "friday_mode_tool_count": len(fm_tools),
        "friday_mode_tools_sorted": fm_names,
        "docked_core_count": len(core_tools),
        "docked_total_with_knowledge": len(docked_tools),
        "system_prompt_chars": len(fm_sys),
        "max_actions_per_tick": sym["LiveMotorContextBuilder"].DEFAULT_MAX_ACTIONS_PER_TICK,
    }


if __name__ == "__main__":
    print(json.dumps(verify_v4_contract_alignment(), indent=2))

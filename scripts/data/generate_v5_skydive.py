#!/usr/bin/env python3
"""Procedural generator for Friday v2 Skydive SFT trajectories on the frozen v5 contract."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data.v5_contract import (  # noqa: E402
    CONTRACT_VERSION,
    build_v5_friday_mode_messages,
    load_openfriday_v5_symbols,
    load_v5_docked_tool_schemas,
    load_v5_friday_mode_tool_schemas,
)

_DENSE_APPS: tuple[tuple[str, str, str, int, int], ...] = (
    ("GarageBand", "Track 1 - Piano Roll", "Enable 1/16 quantization checkbox", 162, 694),
    ("GarageBand", "Track 2 - Strings", "Transpose octave down on inspector knob", 218, 742),
    ("RuneLite", "Old School RuneScape - PvP World", "Switch to special attack orb", 844, 148),
    ("Blender", "Scene Collection", "Toggle wireframe overlay button", 912, 84),
    ("System Settings", "Desktop & Dock", "Toggle Automatically hide and show the Dock", 785, 312),
)

_DRAW_SKETCHES: tuple[tuple[str, list[dict[str, Any]], list[list[dict[str, Any]]] | None], ...] = (
    (
        "Point out the Save button on the top right.",
        [
            {"type": "circle", "x": 910, "y": 65, "r": 28, "color": "#60A5FA"},
            {"type": "arrow", "x1": 780, "y1": 160, "x2": 890, "y2": 82, "color": "#60A5FA"},
            {"type": "text", "x": 740, "y": 190, "text": "Save here"},
        ],
        None,
    ),
    (
        "Wave goodbye on screen while we finish up.",
        [],
        [
            [
                {"type": "path", "points": [[480, 560], [495, 470], [520, 440]], "color": "#4ADE80"},
                {"type": "text", "x": 470, "y": 610, "text": "Bye!"},
            ],
            [
                {"type": "path", "points": [[480, 560], [515, 470], [550, 445]], "color": "#4ADE80"},
                {"type": "text", "x": 470, "y": 610, "text": "Bye!"},
            ],
        ],
    ),
)


def _rec(
    rec_id: str,
    category: str,
    track: str,
    tools: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    group_id: str,
) -> dict[str, Any]:
    return {
        "id": rec_id,
        "source": "v5_skydive_procedural",
        "contract_version": CONTRACT_VERSION,
        "category": category,
        "track": track,
        "group_id": group_id,
        "tools": tools,
        "messages": messages,
    }


def generate_v5_skydive_records(*, count_per_bucket: int = 8, seed: int = 42) -> list[dict[str, Any]]:
    """Generate deterministic v5 trajectories covering all 6 Skydive capability buckets."""
    rng = random.Random(seed)
    fm_tools = load_v5_friday_mode_tool_schemas()
    docked_tools = load_v5_docked_tool_schemas(include_knowledge=True, include_gui=True, include_specialist_mcp=True)
    sym = load_openfriday_v5_symbols()
    docked_sys = sym["DOCKED_MODE_SYSTEM_PROMPT"]
    records: list[dict[str, Any]] = []

    for i in range(count_per_bucket):
        app, title, goal, gx, gy = _DENSE_APPS[i % len(_DENSE_APPS)]
        jx = max(20, min(980, gx + rng.randint(-12, 12)))
        jy = max(20, min(980, gy + rng.randint(-12, 12)))
        frame = {"frame_id": f"frm-fovea-{i}", "app_name": app, "window_title": title, "dimensions": (2560, 1440)}

        msgs_fovea = build_v5_friday_mode_messages(
            user_text=goal,
            frame=frame,
            ts_ms=1000 + i * 250,
            dt_ms=220,
            assistant_tool_calls=[{"name": "inspect_region", "arguments": {"x": jx, "y": jy, "radius": 140}}],
        )
        records.append(_rec(f"v5_fovea_{i}", "skydive_v5_foveation", "openfriday_friday_mode", fm_tools, msgs_fovea, f"fovea_{i}"))

        fx, fy = rng.randint(150, 450), rng.randint(250, 650)
        tx, ty = min(920, fx + rng.randint(120, 300)), fy
        msgs_drag = build_v5_friday_mode_messages(
            user_text=f"Drag the audio clip one beat right in {app}",
            frame={"frame_id": f"frm-drag-{i}", "app_name": app, "window_title": title, "dimensions": (1920, 1080)},
            recent_actions=[f"click(x={fx}, y={fy}) -> ok"],
            ui_changed=False,
            ts_ms=2000 + i * 200,
            dt_ms=190,
            assistant_tool_calls=[
                {
                    "name": "drag",
                    "arguments": {
                        "from_x": fx,
                        "from_y": fy,
                        "to_x": tx,
                        "to_y": ty,
                        "button": "left",
                        "modifier": "none",
                    },
                }
            ],
        )
        records.append(_rec(f"v5_drag_{i}", "skydive_v5_motor_drag", "openfriday_friday_mode", fm_tools, msgs_drag, f"drag_{i}"))

        msgs_fast = build_v5_friday_mode_messages(
            user_text="Swap weapon and fire special attack now",
            frame={"frame_id": f"frm-fast-{i}", "app_name": "RuneLite", "window_title": "OSRS PvP", "dimensions": (1920, 1080)},
            ui_changed=True,
            delta_summary=f"dhash_diff={12 + (i % 9)} region=700,480,960,900",
            ts_ms=4200 + i * 160,
            dt_ms=160,
            motor_profile="ultrafast",
            assistant_tool_calls=[
                {"name": "click", "arguments": {"x": 760, "y": 640, "button": "left", "clicks": 1, "action": "click", "modifier": "none"}},
                {"name": "click", "arguments": {"x": 844, "y": 148, "button": "left", "clicks": 1, "action": "click", "modifier": "none"}},
            ],
        )
        records.append(_rec(f"v5_fast_{i}", "skydive_v5_ultrafast", "openfriday_friday_mode", fm_tools, msgs_fast, f"fast_{i}"))

        if i % 2 == 0:
            msgs_voice = build_v5_friday_mode_messages(
                user_text="Hold off on bidding until I give the go-ahead",
                frame={"frame_id": f"frm-auc-{i}", "app_name": "Firefox", "window_title": "eBay Auction - 00:18 left", "dimensions": (1920, 1080)},
                ts_ms=8000 + i * 100,
                dt_ms=150,
                assistant_tool_calls=[{"name": "wait", "arguments": {"seconds": 8.0, "until": "speech"}}],
            )
        else:
            msgs_voice = build_v5_friday_mode_messages(
                user_text="Swap the synth for EDM lead",
                frame={"frame_id": f"frm-steer-{i}", "app_name": "GarageBand", "window_title": "Track 1", "dimensions": (1920, 1080)},
                interrupted=True,
                user_updates=["Actually undo that and use orchestral strings instead"],
                ts_ms=9100 + i * 100,
                dt_ms=140,
                assistant_tool_calls=[{"name": "press_key", "arguments": {"key": "cmd+z"}}],
            )
        records.append(_rec(f"v5_voice_{i}", "skydive_v5_voice_steering", "openfriday_friday_mode", fm_tools, msgs_voice, f"voice_{i}"))

        sketch_prompt, prims, frames = _DRAW_SKETCHES[i % len(_DRAW_SKETCHES)]
        draw_args: dict[str, Any] = {"ttl_ms": 3000, "fps": 4.0, "clear": False}
        if frames is not None:
            draw_args["frames"] = frames
        else:
            draw_args["primitives"] = prims
        msgs_draw = build_v5_friday_mode_messages(
            user_text=sketch_prompt,
            frame={"frame_id": f"frm-draw-{i}", "app_name": "Desktop", "window_title": "Workspace", "dimensions": (1920, 1080)},
            ts_ms=5000 + i * 100,
            dt_ms=200,
            assistant_tool_calls=[{"name": "draw_overlay", "arguments": draw_args}],
        )
        records.append(_rec(f"v5_draw_{i}", "skydive_v5_draw_overlay", "openfriday_friday_mode", fm_tools, msgs_draw, f"draw_{i}"))

        if i % 2 == 0:
            msgs_orch = build_v5_friday_mode_messages(
                user_text="Research my GitHub and draft a resume in the background while I keep working",
                frame={"frame_id": f"frm-orch-{i}", "app_name": "Firefox", "window_title": "Careers Portal", "dimensions": (1920, 1080)},
                ts_ms=6000 + i * 100,
                dt_ms=200,
                assistant_tool_calls=[
                    {
                        "name": "delegate_docked",
                        "arguments": {
                            "goal": "Research user's GitHub profile, synthesize resume.md, and prepare form fields",
                            "wait": False,
                        },
                    }
                ],
            )
            records.append(_rec(f"v5_delegate_{i}", "skydive_v5_delegate_docked", "openfriday_friday_mode", fm_tools, msgs_orch, f"orch_{i}"))
        else:
            msgs_mcp = [
                {"role": "system", "content": docked_sys},
                {
                    "role": "user",
                    "content": f"Use the exported audio /tmp/track_{i}.wav and /tmp/ref_{i}.png to render a 3D ASCII music video via the specialist media MCP.",
                },
                {
                    "role": "assistant",
                    "thinking": "The media_gen specialist MCP can render the synced video directly from the exported audio and reference image.",
                    "content": "",
                    "tool_calls": [
                        {
                            "name": "mcp__media_gen__render_video",
                            "arguments": {
                                "prompt": "Synced 3D ASCII music video matching beat energy",
                                "audio_path": f"/tmp/track_{i}.wav",
                                "reference_image_path": f"/tmp/ref_{i}.png",
                                "output_path": f"/tmp/video_{i}.mp4",
                            },
                        }
                    ],
                },
            ]
            records.append(_rec(f"v5_mcp_{i}", "skydive_v5_specialist_mcp", "openfriday_docked", docked_tools, msgs_mcp, f"orch_{i}"))

    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate v5 Skydive SFT trajectories.")
    parser.add_argument("--out", default="data/raw/v5_skydive_procedural.jsonl")
    parser.add_argument("--count-per-bucket", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    recs = generate_v5_skydive_records(count_per_bucket=args.count_per_bucket, seed=args.seed)
    out_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out_path), "count": len(recs), "contract": CONTRACT_VERSION}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

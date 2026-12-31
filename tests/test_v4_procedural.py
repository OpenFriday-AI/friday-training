"""Tests for the zero-teacher, anti-hallucination v4 procedural generator."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data.audit_friday_tokens import audit  # noqa: E402
from scripts.data.build_stage3_shards import build_stage3_shards  # noqa: E402
from scripts.data.generate_v4_procedural import (  # noqa: E402
    generate_v4_all,
    summarize_coverage,
)
from scripts.data.v4_friday_mode_contract import (  # noqa: E402
    load_v4_docked_mode_tool_schemas,
    load_v4_friday_mode_tool_schemas,
    validate_friday_mode_tool_calls,
)


def test_v4_procedural_generates_clean_schema_valid_records_and_builds_shards(tmp_path: Path) -> None:
    records = generate_v4_all(
        pairs_per_family=4,
        max_click_rows=10,
        highlight_rows=6,
        microbatch_rows=4,
        mech_per_kind=6,
        plan_per_kind=4,
        seed=42,
        include_real_gui=True,
    )
    summary = summarize_coverage(records)
    assert summary["total"] > 0
    assert set(summary["missing_friday_mode_tools"]).issubset(
        {"delegate_docked", "drag", "inspect_region", "key_hold", "move_mouse"}
    )

    # Every Friday Mode record must have empty thinking, static prefix, and valid tool calls
    fm_schemas = {t["name"]: t for t in load_v4_friday_mode_tool_schemas()}
    docked_names = {t["name"] for t in load_v4_docked_mode_tool_schemas(include_knowledge=True, include_gui=True)}
    for rec in records:
        assert rec.get("source") != "friday_harness/tinsel_alpha"
        if rec.get("mode") == "friday_mode":
            sys_msg = rec["messages"][0]["content"]
            assert "Live desktop state:" not in sys_msg
            assert "output_mode" not in sys_msg
            for m in rec["messages"]:
                if m["role"] == "assistant":
                    assert m.get("thinking", "") == ""
                    if m.get("tool_calls"):
                        validate_friday_mode_tool_calls(m["tool_calls"], schemas_by_name=fm_schemas)
        elif rec.get("category") != "docked_plan_v1":
            for m in rec["messages"]:
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function", tc)
                    assert fn["name"] in docked_names or fn["name"].startswith("mcp__")

    in_jsonl = tmp_path / "v4_proc.jsonl"
    in_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    out_dir = tmp_path / "v4_shards"
    rep = build_stage3_shards(input_jsonls=[in_jsonl], output_dir=out_dir)
    assert rep["dropped_invalid_or_over_budget"] == 0, f"Unexpected drops: {rep['drop_reasons']}"
    assert rep["contaminated_dropped"] == 0
    assert rep["excluded_source_count"] == 0
    audit(out_dir)

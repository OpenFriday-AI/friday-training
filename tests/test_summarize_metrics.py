from __future__ import annotations

import json
from pathlib import Path
import sys
from unittest.mock import patch

from evals.summarize_metrics import (
    default_runs_dirs,
    format_markdown_report,
    load_metrics_records,
    main,
    summarize_metrics,
)


def _sample_record(
    *,
    model_id: str = "LFM3-Omni-2B",
    adapter_id: str = "loop_v1",
    loop_depth: int = 2,
    quantization: str = "Q4_K_M",
    category: str = "computer_use",
    completed: bool = True,
    failure_reason: str | None = None,
    wall_clock_sec: float = 10.0,
    inp: int = 1000,
    cache: int = 600,
    reasoning: int = 150,
    out: int = 200,
    total: int = 1200,
    tps: float | None = 40.0,
    cu_tools: int = 2,
    code_tools: int = 0,
    other_tools: int = 0,
    tool_errors: int = 0,
    tool_retries: int = 0,
    schema_parse_errors: int = 0,
) -> dict:
    return {
        "provenance": {
            "model_id": model_id,
            "adapter_id": adapter_id,
            "loop_depth": loop_depth,
            "quantization": quantization,
        },
        "task": {
            "category": category,
            "completed": completed,
            "failure_reason": failure_reason,
            "wall_clock_sec": wall_clock_sec,
        },
        "tokens": {
            "input": inp,
            "cache": cache,
            "reasoning": reasoning,
            "output": out,
            "total": total,
            "tokens_per_sec": tps,
        },
        "tools": {
            "computer_use": cu_tools,
            "coding_terminal": code_tools,
            "other_tools": other_tools,
            "tool_errors": tool_errors,
            "tool_retries": tool_retries,
            "schema_parse_errors": schema_parse_errors,
        },
    }


def test_summarize_metrics_groups_and_computes_completed_reasoning_kpis(tmp_path: Path, capsys) -> None:
    run_a = tmp_path / "run_a" / "metrics.json"
    run_b = tmp_path / "run_b" / "metrics.json"
    run_c = tmp_path / "run_c" / "metrics.json"
    for p in (run_a, run_b, run_c):
        p.parent.mkdir(parents=True, exist_ok=True)

    run_a.write_text(
        json.dumps(_sample_record(category="computer_use", reasoning=100, wall_clock_sec=8.0, tps=50.0)),
        encoding="utf-8",
    )
    run_b.write_text(
        json.dumps(
            _sample_record(
                category="coding",
                reasoning=300,
                wall_clock_sec=12.0,
                tps=None,
                out=240,
                cu_tools=0,
                code_tools=3,
                schema_parse_errors=1,
            )
        ),
        encoding="utf-8",
    )
    # Incomplete run must NOT skew completed-run token stats (reasoning=9999 ignored).
    run_c.write_text(
        json.dumps(
            _sample_record(
                category="coding",
                completed=False,
                failure_reason="timeout",
                reasoning=9999,
                wall_clock_sec=20.0,
                tool_errors=2,
                tool_retries=1,
            )
        ),
        encoding="utf-8",
    )

    records = load_metrics_records([tmp_path])
    assert len(records) == 3

    summaries = summarize_metrics(records)
    assert len(summaries) == 1
    row = summaries[0]
    assert row["total_runs"] == 3
    assert row["completed_runs"] == 2
    assert row["completion_pct"] == 66.7
    assert row["categories"]["computer_use"]["completion_pct"] == 100.0
    assert row["categories"]["coding"]["completion_pct"] == 50.0
    assert row["tokens_completed"]["reasoning"]["median"] == 200.0
    assert row["tokens_completed"]["reasoning"]["p90"] == 280.0
    assert row["tools"]["tool_errors"] == 2
    assert row["tools"]["tool_retries"] == 1
    assert row["tools"]["schema_parse_errors"] == 1
    assert row["failure_reasons"] == {"timeout": 1}
    assert row["median_wall_clock_sec"] == 12.0

    md = format_markdown_report(summaries)
    assert "Reason (med/p90)" in md
    assert "200/280" in md
    assert "timeout:1" in md

    assert main(["--runs-dir", str(tmp_path), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total_files"] == 3
    assert payload["groups"][0]["group"]["loop_depth"] == 2


def test_default_runs_dirs_respects_platform_and_xdg(monkeypatch, tmp_path: Path) -> None:
    xdg = tmp_path / "xdg_state"
    monkeypatch.setenv("XDG_STATE_HOME", str(xdg))
    assert default_runs_dirs() == [str(xdg / "friday" / "runs"), "eval_runs"]

    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    fake_home = tmp_path / "home"
    with patch("pathlib.Path.home", return_value=fake_home), patch.object(sys, "platform", "darwin"):
        dirs = default_runs_dirs()
        assert dirs == [str(fake_home / "Library" / "Application Support" / "OpenFriday" / "state" / "runs"), "eval_runs"]

    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    monkeypatch.delenv("APPDATA", raising=False)
    with patch("pathlib.Path.home", return_value=fake_home), patch.object(sys, "platform", "win32"):
        dirs = default_runs_dirs()
        assert dirs == [str(fake_home / "AppData" / "Local" / "OpenFriday" / "state" / "runs"), "eval_runs"]

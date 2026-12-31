#!/usr/bin/env python3
"""
Sealed Phase 3 Evaluation Harness — Core 24 + MCP vs. Legacy 90 Desktop Generalization.

Deterministically evaluates tool-profile efficiency, schema compliance,
tool-selection accuracy, and stale-frame recovery across `daily_tasks_20_v2`
and `daily_tasks_generalization_v2`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.data.v4_friday_mode_contract import (  # noqa: E402
    load_v4_docked_mode_tool_schemas,
)

DEFAULT_SUITES = (
    ROOT / "data" / "benchmarks" / "sealed" / "daily_tasks_20_v2.json",
    ROOT / "data" / "benchmarks" / "sealed" / "daily_tasks_generalization_v2.json",
)


def load_profile_tool_names(profile: str) -> set[str]:
    """Load exact tool names registered in OpenFriday for `profile` ('core' or 'legacy')."""
    if profile == "core":
        schemas = load_v4_docked_mode_tool_schemas(
            include_knowledge=True, include_gui=True, include_mcp_samples=True
        )
        return {s["name"] for s in schemas}

    if profile != "legacy":
        raise ValueError(f"Unknown profile: {profile}")
    # Frozen from OpenFriday 0368f94, friday_harness/prompt.py:get_action_schema.
    # The live registry no longer ships this historical comparison profile.
    return set("""
        add_meeting add_todo backup_files bash check_bank_balance check_documentation
        check_email check_schedule checkout_order click compare_prices complete_todo
        create_file create_folder create_presentation create_spreadsheet delete_spam double_click
        download_package draft_email draft_report drag edit_file edit_image
        empty_trash find_documents find_files focus_window get_web_content git_commit
        git_push git_status hotkey install_package join_video_call launch_game
        list_files list_notes list_todos login_account lookup_password_entry lookup_tutorial
        move move_file move_to_trash open_app open_communication_channel open_discord
        open_file open_folder open_slack open_spotify open_teams open_url
        open_whatsapp open_youtube organize_downloads organize_files pause_media pay_bill
        play_ambient_sound play_local_media play_media play_podcast press_key quick_answer
        read_email read_file read_news read_spreadsheet rename_file review_document
        right_click run_system_update scroll search search_package search_text
        send_chat_message send_email set_reminder set_timer sort_email take_note
        take_screenshot type_text update_spreadsheet verify_audio_playback wait write_file
    """.split())


def evaluate_desktop_generalization(
    suite_path: Path,
    *,
    profile: str,
    runner_fn: Callable[[dict[str, Any], set[str]], dict[str, Any]],
) -> dict[str, Any]:
    """
    Evaluate `runner_fn(task, available_tools) -> {
        "tools_used": list[str],
        "recovered": bool,
        "success": bool,
    }`.
    """
    data = json.loads(suite_path.read_text(encoding="utf-8"))
    tasks: list[dict[str, Any]] = data["tasks"]
    available = load_profile_tool_names(profile)

    passed = 0
    schema_compliant = 0
    recovery_needed = 0
    recovery_passed = 0
    tool_recall_sum = 0.0

    for task in tasks:
        res = runner_fn(task, available)
        used = list(res.get("tools_used") or [])
        all_valid = all(t in available for t in used)
        if all_valid:
            schema_compliant += 1
        if res.get("success") and all_valid:
            passed += 1

        expected = set(task.get("expected_core_tools") or [])
        if expected:
            tool_recall_sum += len(expected & set(used)) / len(expected)

        if task.get("requires_recovery"):
            recovery_needed += 1
            if res.get("recovered"):
                recovery_passed += 1

    n = max(1, len(tasks))
    return {
        "suite": data["suite"],
        "profile": profile,
        "available_tool_count": len(available),
        "task_count": len(tasks),
        "task_success_rate": round(passed / n, 4),
        "schema_compliance_rate": round(schema_compliant / n, 4),
        "tool_selection_recall": round(tool_recall_sum / n, 4),
        "recovery_success_rate": (
            round(recovery_passed / recovery_needed, 4) if recovery_needed > 0 else None
        ),
    }


def _deterministic_profile_runner(task: dict[str, Any], available: set[str]) -> dict[str, Any]:
    """Deterministic dry-run runner showing which tasks are natively covered by `profile`."""
    expected = list(task.get("expected_core_tools") or [])
    covered = [t for t in expected if t in available]
    full_match = len(covered) == len(expected)
    return {
        "tools_used": covered,
        "recovered": bool(task.get("requires_recovery") and full_match),
        "success": full_match,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run sealed Phase 3 Desktop Generalization comparison (Core 24 + MCP vs Legacy 90)"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not args.dry_run:
        raise SystemExit(
            "Pass --dry-run for deterministic profile comparison, or import evaluate_desktop_generalization()."
        )

    results = []
    for suite in DEFAULT_SUITES:
        for profile in ("core", "legacy"):
            results.append(
                evaluate_desktop_generalization(suite, profile=profile, runner_fn=_deterministic_profile_runner)
            )
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

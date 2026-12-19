"""Docked planner v1. Plans are data and grant no tool permissions."""
from __future__ import annotations

import json
import re

PLAN_CATEGORY = "docked_plan_v1"
PLAN_PROMPT = (
    "Split the request into the minimum ordered steps. Output a JSON list of short commands. "
    "Start with opening the required app unless already open. Keep all names and constraints. "
    "If a required detail is missing, output [].\n"
    'Find Rome in Maps -> ["Open Maps", "Find Rome in Maps"]\n'
    'Open Mail -> ["Open Mail"]\n'
    'Send it to her -> []'
)
PLAN_GRAMMAR = (
    'root ::= "[" (goal ("," " "? goal){0,3})? "]"\n'
    r'goal ::= "\"" [^"\\<>\r\n]{1,96} "\""'
)


def parse_plan(content: str) -> list[str]:
    """Validate one planner target. Invalid output must never be treated as a request to act."""
    if not isinstance(content, str) or len(content) > 2048 or "\\" in content:
        raise ValueError("Invalid or oversized plan")
    goals = json.loads(content)
    if isinstance(goals, list) and not re.fullmatch(r'\[(?:"[^"]*"(?:, ?"[^"]*")*)?\]', content):
        raise ValueError("Unexpected planner delimiters")
    if not isinstance(goals, list) or len(goals) > 4:
        raise ValueError("Expected zero to four ordered goals")
    for goal in goals:
        if (not isinstance(goal, str) or goal != goal.strip()
                or not re.fullmatch(r'[^"\\<>\x00-\x1f]{1,96}', goal)):
            raise ValueError("Expected short, nonempty plain text goals")
    if len(set(g.casefold() for g in goals)) != len(goals):
        raise ValueError("Duplicate goals")
    return goals


def planner_messages(request: str, goals: list[str]) -> list[dict[str, str]]:
    """Build a Docked SFT message sequence for the native LFM chat template."""
    if (not isinstance(request, str) or not request.strip()
            or re.search(r"<(?:\||/?(?:think|thought|tool_call)>)", request, re.I)):
        raise ValueError("Expected an unformatted user request")
    if not isinstance(goals, list):
        raise ValueError("Expected a list")
    content = json.dumps(goals, ensure_ascii=False)
    parse_plan(content)
    return [
        {"role": "system", "content": PLAN_PROMPT},
        {"role": "user", "content": request},
        {"role": "assistant", "thinking": "", "content": content},
    ]

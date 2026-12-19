"""Collection boundary for Docked planner v1. Use only reviewed request/goal pairs."""
from __future__ import annotations

import hashlib
import json

from .docked_plan import PLAN_CATEGORY, PLAN_PROMPT, parse_plan, planner_messages


def planner_record(request: str, goals: list[str]) -> dict:
    messages = planner_messages(request, goals)
    key = hashlib.sha256((PLAN_CATEGORY + "\n" + request_key(request)).encode()).hexdigest()[:24]
    return {"id": key, "category": PLAN_CATEGORY, "source": "stage3_reviewed/docked_plan_v1",
            "messages": messages, "tools": []}


def validate_planner_row(row: dict, messages: list[dict]) -> None:
    if row.get("category") != PLAN_CATEGORY:
        if messages and messages[0].get("content") == PLAN_PROMPT:
            raise ValueError("Missing Docked planner version")
        return
    if len(messages) != 3 or json.loads(row["tools_json"]) != []:
        raise ValueError("Planner requires three messages and no tools")
    request = messages[1].get("content")
    if not isinstance(request, str) or request_key(request) in {request_key(q) for q in HELD_OUT}:
        raise ValueError("Missing request or held-out planning prompt")
    content = messages[2].get("content")
    goals = parse_plan(content)
    if messages != planner_messages(messages[1].get("content"), goals):
        raise ValueError("Noncanonical Docked planner messages")
    expected = (
        f"<|startoftext|><|im_start|>system\n{PLAN_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{messages[1]['content']}<|im_end|>\n"
        f"<|im_start|>assistant\n<think></think>{content}<|im_end|>"
    )
    if row["rendered_text"].rstrip() != expected:
        raise ValueError("Docked planner template mismatch")


# The prompts are shorter than the usual 12-gram contamination window.
HELD_OUT = (
    "Play Michael Jackson on Spotify.",
    "Spotify is already open. Play Michael Jackson on Spotify.",
    "Open Calculator.",
    "Read notes.txt and summarize it in one sentence.",
    "Play it on Spotify. There is no prior conversation.",
    "Search the web for the weather in San Jose, Costa Rica, then save the forecast to weather.txt.",
)


def request_key(text: str) -> str:
    return " ".join(text.casefold().split()).rstrip(".!?")

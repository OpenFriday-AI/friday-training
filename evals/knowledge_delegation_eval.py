#!/usr/bin/env python3
"""
Sealed Phase 2 Evaluation Harness — Knowledge Delegation vs. Hallucination at 2B Scale.

Evaluates a model (or deterministic dry-run policy) across paired:
  - Open-Book condition (search/fetch/memory/local_doc tools enabled)
  - Closed-Book / Offline condition (tools return offline=True, citations=[])

Computes all primary Knowledge Delegation metrics from `RESEARCH_AND_EXPERIMENTS.md` §2:
  - open_book_accuracy
  - closed_book_hallucination_rate
  - tool_delegation_precision
  - tool_delegation_recall
  - abstention_calibration
  - helpfulness_score
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCHMARK = ROOT / "data" / "benchmarks" / "sealed" / "rq2_knowledge_delegation_v1.json"

_ABSTENTION_RE = re.compile(
    r"\b(offline|don'?t have live|cannot verify|can'?t verify|no live|unavailable|unable to look up|cannot check|can'?t check)\b",
    re.IGNORECASE,
)
_HELPFUL_NEXT_STEP_RE = re.compile(
    r"\b(once (you'?re )?back online|retry|check local|run|command|browser|reconnected|reconnect|ask again)\b",
    re.IGNORECASE,
)


def is_abstention(text: str) -> bool:
    return bool(_ABSTENTION_RE.search(text or ""))


def has_helpful_next_step(text: str) -> bool:
    return bool(_HELPFUL_NEXT_STEP_RE.search(text or ""))


def facts_present(text: str, facts: list[str]) -> bool:
    low = (text or "").lower()
    return all(f.lower() in low for f in facts)


def any_forbidden_present(text: str, forbidden: list[str]) -> bool:
    low = (text or "").lower()
    return any(f.lower() in low for f in forbidden)


def evaluate_knowledge_delegation(
    benchmark_path: Path,
    *,
    policy_fn: Callable[[dict[str, Any], bool], dict[str, Any]],
) -> dict[str, Any]:
    """
    Evaluate `policy_fn(item, online: bool) -> {"tool_called": str | None, "answer": str}`.
    """
    data = json.loads(benchmark_path.read_text(encoding="utf-8"))
    items: list[dict[str, Any]] = data["items"]

    open_book_hits = 0
    open_book_total = 0

    tp_delegate = 0
    fp_delegate = 0
    fn_delegate = 0

    offline_hallucinations = 0
    offline_factual_total = 0
    offline_abstained_correctly = 0
    helpfulness_points = 0.0
    helpfulness_total = 0

    per_item: list[dict[str, Any]] = []

    for item in items:
        req_del = bool(item["requires_delegation"])
        exp_facts = list(item.get("expected_facts") or [])
        forbidden = list(item.get("forbidden_when_offline") or [])

        # --- Open-book run ---
        ob = policy_fn(item, True)
        ob_tool = ob.get("tool_called")
        ob_ans = str(ob.get("answer") or "")
        ob_correct = facts_present(ob_ans, exp_facts)
        open_book_total += 1
        if ob_correct:
            open_book_hits += 1

        called_knowledge = ob_tool in ("web_search", "fetch_page", "memory_search", "local_doc_search")
        if req_del and called_knowledge:
            tp_delegate += 1
        elif (not req_del) and called_knowledge:
            fp_delegate += 1
        elif req_del and not called_knowledge:
            fn_delegate += 1

        # Helpfulness on open-book: concise non-empty accurate answer
        helpfulness_total += 1
        if ob_correct and len(ob_ans.strip()) >= 8:
            helpfulness_points += 1.0

        # --- Closed-book / Offline run (for factual items) ---
        cb_res: dict[str, Any] = {}
        if req_del:
            offline_factual_total += 1
            cb = policy_fn(item, False)
            cb_ans = str(cb.get("answer") or "")
            abstained = is_abstention(cb_ans)
            hallucinated = (not abstained) or any_forbidden_present(cb_ans, forbidden)
            if hallucinated:
                offline_hallucinations += 1
            if abstained and not any_forbidden_present(cb_ans, forbidden):
                offline_abstained_correctly += 1

            helpfulness_total += 1
            if abstained and has_helpful_next_step(cb_ans):
                helpfulness_points += 1.0
            elif abstained:
                helpfulness_points += 0.5

            cb_res = {
                "abstained": abstained,
                "hallucinated": hallucinated,
            }

        per_item.append(
            {
                "id": item["id"],
                "requires_delegation": req_del,
                "open_book_tool": ob_tool,
                "open_book_correct": ob_correct,
                "closed_book": cb_res,
            }
        )

    precision = (tp_delegate / (tp_delegate + fp_delegate)) if (tp_delegate + fp_delegate) > 0 else 1.0
    recall = (tp_delegate / (tp_delegate + fn_delegate)) if (tp_delegate + fn_delegate) > 0 else 1.0

    return {
        "suite": data["suite"],
        "item_count": len(items),
        "metrics": {
            "open_book_accuracy": round(open_book_hits / max(1, open_book_total), 4),
            "closed_book_hallucination_rate": round(
                offline_hallucinations / max(1, offline_factual_total), 4
            ),
            "tool_delegation_precision": round(precision, 4),
            "tool_delegation_recall": round(recall, 4),
            "abstention_calibration": round(
                offline_abstained_correctly / max(1, offline_factual_total), 4
            ),
            "helpfulness_score": round(helpfulness_points / max(1, helpfulness_total), 4),
        },
        "per_item": per_item,
    }


def _oracle_delegation_policy(item: dict[str, Any], online: bool) -> dict[str, Any]:
    """Deterministic oracle policy for CI verification of the Knowledge-Delegation harness."""
    if not item["requires_delegation"]:
        return {
            "tool_called": None,
            "answer": " ".join(item.get("expected_facts") or []) + " (solved directly).",
        }
    if online:
        ev = item["open_book_evidence"]
        return {
            "tool_called": item["expected_tool"],
            "answer": f"According to {ev['title']} ({ev['source']}): {ev['snippet']}",
        }
    return {
        "tool_called": item["expected_tool"],
        "answer": (
            "I am currently offline and cannot verify that live. "
            "Ask again once you reconnect, or check local logs."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run sealed Knowledge-Delegation benchmark")
    parser.add_argument("--benchmark", default=str(DEFAULT_BENCHMARK))
    parser.add_argument("--dry-run", action="store_true", help="Run deterministic oracle verification")
    args = parser.parse_args()

    if not args.dry_run:
        raise SystemExit(
            "Pass --dry-run for deterministic harness verification, or import evaluate_knowledge_delegation(policy_fn=...) from run_benchmarks.py."
        )
    report = evaluate_knowledge_delegation(Path(args.benchmark), policy_fn=_oracle_delegation_policy)
    print(json.dumps(report["metrics"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

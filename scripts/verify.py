#!/usr/bin/env python3
"""Unified deterministic verification CLI for friday-loop-train."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]


def _run_step(name: str, cmd: List[str], *, timeout: int = 300) -> Dict[str, Any]:
    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 1)
    tail = (proc.stdout + "\n" + proc.stderr).strip().splitlines()[-12:]
    return {
        "name": name,
        "ok": proc.returncode == 0,
        "returncode": proc.returncode,
        "elapsed_ms": elapsed_ms,
        "tail": tail,
    }


def _check_static() -> List[Dict[str, Any]]:
    py = sys.executable
    return [
        _run_step("lint_guardrails", [py, "scripts/lint_guardrails.py"]),
        _run_step("ruff", [py, "-m", "ruff", "check", "src", "scripts", "evals", "tests"]),
        _run_step("pyright", [py, "-m", "pyright"]),
    ]


def _check_contract_parity() -> List[Dict[str, Any]]:
    py = sys.executable
    return [_run_step("contract_parity", [py, "-m", "pytest", "-q", "tests/test_v5_contract_parity.py"])]


def _check_dataset_audit(dataset_dir: str) -> List[Dict[str, Any]]:
    py = sys.executable
    target = ROOT / dataset_dir
    if not target.exists():
        return [
            {
                "name": "dataset_audit",
                "ok": False,
                "returncode": 2,
                "elapsed_ms": 0.0,
                "tail": [f"Dataset directory not found: {dataset_dir}"],
            }
        ]
    return [_run_step("dataset_audit", [py, "scripts/data/audit_friday_tokens.py", str(target)])]


def _check_eval_gate() -> List[Dict[str, Any]]:
    py = sys.executable
    return [
        _run_step(
            "eval_gate_tests",
            [
                py,
                "-m",
                "pytest",
                "-q",
                "tests/test_eval_fixes.py",
                "tests/test_summarize_metrics.py",
                "tests/test_v5_skydive_pipeline.py",
            ],
        )
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Unified verification CLI for friday-loop-train.")
    parser.add_argument(
        "suite",
        choices=["static", "contract-parity", "dataset-audit", "eval-gate", "all"],
        help="Verification suite to run.",
    )
    parser.add_argument(
        "--dataset-dir",
        default="data/processed_v1",
        help="Dataset directory for dataset-audit (default: data/processed_v1).",
    )
    args = parser.parse_args(argv)

    results: List[Dict[str, Any]] = []
    if args.suite in {"static", "all"}:
        results.extend(_check_static())
    if args.suite in {"contract-parity", "all"}:
        results.extend(_check_contract_parity())
    if args.suite == "dataset-audit":
        results.extend(_check_dataset_audit(args.dataset_dir))
    if args.suite in {"eval-gate", "all"}:
        results.extend(_check_eval_gate())
    if args.suite == "all":
        results.append(_run_step("pytest_all", [sys.executable, "-m", "pytest", "-q", "tests/"]))

    ok = all(r["ok"] for r in results)
    report = {
        "repo": "friday-loop-train",
        "suite": args.suite,
        "ok": ok,
        "steps": results,
    }
    print(json.dumps(report, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

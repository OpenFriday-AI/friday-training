#!/usr/bin/env python3
"""Automated Friday v1 promotion gate and optional post-v1 recurrent-depth evaluator."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class GateDecision:
    passed: bool
    retain_recurrent_depth: bool
    failures: list[str]
    metrics: dict[str, float]


def evaluate_skydive_gate(
    metrics: Mapping[str, Any],
    *,
    t1_control_downstream_avg: float | None = None,
    t3_loop_downstream_avg: float | None = None,
) -> GateDecision:
    """Enforce Skydive v5 promotion gates and Phase 1 recurrent-depth kill-gate."""
    failures: list[str] = []
    parsed: dict[str, float] = {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}

    thresholds = (
        ("librispeech_clean", 0.955, ">="),
        ("screenspot_pro", 0.45, ">="),
        ("osworld_g", 0.60, ">="),
        ("interrupted_pivot_compliance", 0.90, ">="),
        ("draw_overlay_schema_valid", 0.99, ">="),
        ("warm_tick_p50_ms", 400.0, "<="),
    )
    for key, limit, op in thresholds:
        if key not in parsed:
            failures.append(f"Missing required metric '{key}'")
            continue
        val = parsed[key]
        if op == ">=" and val < limit:
            failures.append(f"{key}={val:.4f} < required {limit:.4f}")
        elif op == "<=" and val > limit:
            failures.append(f"{key}={val:.1f}ms > max {limit:.1f}ms")

    retain_loops = False
    if t1_control_downstream_avg is not None and t3_loop_downstream_avg is not None:
        retain_loops = float(t3_loop_downstream_avg) > float(t1_control_downstream_avg) + 0.01

    return GateDecision(
        passed=len(failures) == 0,
        retain_recurrent_depth=retain_loops,
        failures=failures,
        metrics=parsed,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Skydive v5 promotion & loop kill-gate.")
    parser.add_argument("metrics_json", type=Path)
    parser.add_argument("--t1-avg", type=float, default=None)
    parser.add_argument("--t3-avg", type=float, default=None)
    args = parser.parse_args()
    data = json.loads(args.metrics_json.read_text(encoding="utf-8"))
    decision = evaluate_skydive_gate(
        data,
        t1_control_downstream_avg=args.t1_avg,
        t3_loop_downstream_avg=args.t3_avg,
    )
    print(json.dumps(asdict(decision), indent=2))
    return 0 if decision.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

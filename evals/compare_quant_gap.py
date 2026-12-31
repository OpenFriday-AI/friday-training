#!/usr/bin/env python3
"""Compare Q4_K_M (e.g. OpenFriday llama-server) vs BF16 eval runs for Phase 3 quantization rescue.

Computes:
  - quant_gap     = BF16 - Q4_base
  - rescue_delta  = Q4_loop - Q4_base   (when --q4-loop is supplied)
  - rescue_ratio  = rescue_delta / quant_gap  (fraction of quantization loss recovered)

Usage:
  python evals/compare_quant_gap.py \
    --bf16 eval_runs/0lora_glm_damp_t1/summary.json \
    --q4-base eval_runs/openfriday_q4km_base/summary.json \
    --q4-loop eval_runs/openfriday_q4km_t2/summary.json \
    --json-out eval_runs/phase3_quant_gap.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def compare_quant(
    bf16_sum: dict[str, Any],
    q4_base_sum: dict[str, Any],
    q4_loop_sum: dict[str, Any] | None = None,
) -> dict[str, Any]:
    benches = sorted(set(bf16_sum.keys()) & set(q4_base_sum.keys()))
    rows: dict[str, dict[str, Any]] = {}
    for b in benches:
        if int(bf16_sum[b].get("n") or 0) == 0 or int(q4_base_sum[b].get("n") or 0) == 0:
            continue
        bf16 = float(bf16_sum[b]["score"])
        q4b = float(q4_base_sum[b]["score"])
        gap = round(bf16 - q4b, 4)
        entry: dict[str, Any] = {
            "bf16": round(bf16, 4),
            "q4_base": round(q4b, 4),
            "quant_gap": gap,
        }
        if q4_loop_sum is not None and b in q4_loop_sum and int(q4_loop_sum[b].get("n") or 0) > 0:
            q4l = float(q4_loop_sum[b]["score"])
            delta = round(q4l - q4b, 4)
            entry["q4_loop"] = round(q4l, 4)
            entry["rescue_delta"] = delta
            entry["rescue_ratio"] = round(delta / gap, 4) if gap > 1e-6 else None
        rows[b] = entry
    return {"benchmarks": rows}


def _print_table(res: dict[str, Any], has_loop: bool) -> None:
    if has_loop:
        print(f"{'Benchmark':<20} {'BF16':>8} {'Q4_base':>8} {'Gap':>8} {'Q4_loop':>8} {'Rescue':>8} {'Ratio':>8}")
        print("-" * 74)
    else:
        print(f"{'Benchmark':<20} {'BF16':>8} {'Q4_base':>8} {'Gap(BF16-Q4)':>13}")
        print("-" * 52)
    for b, e in res["benchmarks"].items():
        if has_loop and "q4_loop" in e:
            ratio_s = f"{e['rescue_ratio']*100:7.1f}%" if e.get("rescue_ratio") is not None else f"{'n/a':>8}"
            print(
                f"{b:<20} {e['bf16']:8.4f} {e['q4_base']:8.4f} {e['quant_gap']:+8.4f} "
                f"{e['q4_loop']:8.4f} {e['rescue_delta']:+8.4f} {ratio_s}"
            )
        else:
            print(f"{b:<20} {e['bf16']:8.4f} {e['q4_base']:8.4f} {e['quant_gap']:+13.4f}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare BF16 vs Q4_K_M quantization gap and loop rescue.")
    parser.add_argument("--bf16", type=Path, required=True, help="Path to BF16 summary.json")
    parser.add_argument("--q4-base", type=Path, required=True, help="Path to Q4_K_M base summary.json")
    parser.add_argument("--q4-loop", type=Path, default=None, help="Optional path to Q4_K_M looped summary.json")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    bf16_sum = json.loads(args.bf16.read_text(encoding="utf-8"))
    q4_base_sum = json.loads(args.q4_base.read_text(encoding="utf-8"))
    q4_loop_sum = json.loads(args.q4_loop.read_text(encoding="utf-8")) if args.q4_loop else None

    res = compare_quant(bf16_sum, q4_base_sum, q4_loop_sum)
    _print_table(res, has_loop=q4_loop_sum is not None)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

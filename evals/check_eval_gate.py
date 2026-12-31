#!/usr/bin/env python3
"""Fast diagnostic gate checker for direct batched LFM3 benchmark evaluations.

Checks a run (single depth or multi-depth `<tag>_t{1,2,3}`) for:
  - Unresolved sample errors (`summary["errors"] > 0` or JSONL `error` lines)
  - Fake execution-output hallucinations (```` ```output ```` in `gsm8k` / `math500`)
  - Stray `</think>` leakage in assistant `content`
  - `bfcl_v3` `live_irrelevance` over-calling accuracy
  - Same-weights `Δ(T=2 - T=1)` / `Δ(T=3 - T=1)` accuracy scoreboard

Usage:
  python evals/check_eval_gate.py --eval-dir eval_runs --run-name phase1_loop_lora_gated --depths 1,2,3
  python evals/check_eval_gate.py --eval-dir eval_runs --run-name 0lora_glm_damp --depths 1,2,3 --strict
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except Exception:
            continue
    return rows


def _resolve_run_dir(eval_dir: Path, run_name: str, depth: int, multi: bool) -> Path:
    if multi:
        return eval_dir / f"{run_name}_t{depth}"
    cand_exact = eval_dir / run_name
    cand_d = eval_dir / f"{run_name}_t{depth}"
    if cand_exact.is_dir():
        return cand_exact
    return cand_d


def analyze_depth_dir(run_dir: Path) -> dict[str, Any]:
    summary_path = run_dir / "summary.json"
    summary: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}

    benchmarks: dict[str, dict[str, Any]] = {}
    total_unresolved_errors = 0
    fake_output_stats: dict[str, dict[str, Any]] = {}
    think_leak_stats: dict[str, int] = {}
    bfcl_live_irrel: float | None = None

    for bname, info in summary.items():
        rows = _load_jsonl(run_dir / f"{bname}.jsonl")
        ok_ids = {str(r.get("id")) for r in rows if not r.get("error")}
        err_ids = {str(r.get("id")) for r in rows if r.get("error") and str(r.get("id")) not in ok_ids}
        unresolved = max(int(info.get("errors") or 0), len(err_ids))
        total_unresolved_errors += unresolved

        ok_rows = [r for r in rows if not r.get("error")]
        if bname in ("gsm8k", "math500") and ok_rows:
            fake_cnt = sum("```output" in str(r.get("content", "")) for r in ok_rows)
            fake_output_stats[bname] = {
                "count": fake_cnt,
                "total": len(ok_rows),
                "rate": round(fake_cnt / len(ok_rows), 4),
            }

        leaks = sum("</think>" in str(r.get("content", "")) for r in ok_rows)
        if leaks:
            think_leak_stats[bname] = leaks

        if bname == "bfcl_v3" and ok_rows:
            irrel_rows = [r for r in ok_rows if "irrelevance" in str(r.get("id", ""))]
            if irrel_rows:
                bfcl_live_irrel = round(
                    sum(float(r.get("score") or 0.0) for r in irrel_rows) / len(irrel_rows),
                    4,
                )

        benchmarks[bname] = {
            "score": float(info.get("score") or 0.0),
            "n": int(info.get("n") or 0),
            "errors": unresolved,
            "metric": str(info.get("metric") or ""),
        }

    return {
        "run_dir": str(run_dir),
        "exists": run_dir.is_dir() and summary_path.is_file(),
        "benchmarks": benchmarks,
        "total_unresolved_errors": total_unresolved_errors,
        "fake_output": fake_output_stats,
        "think_leaks": think_leak_stats,
        "bfcl_live_irrelevance": bfcl_live_irrel,
    }


def evaluate_gate(
    eval_dir: Path,
    run_name: str,
    depths: list[int],
    *,
    max_fake_output_rate: float = 0.02,
    max_regression: float = 0.03,
    min_wins_vs_t1: int = 1,
    require_no_errors: bool = True,
) -> dict[str, Any]:
    multi = len(depths) > 1
    by_depth: dict[int, dict[str, Any]] = {}
    for d in depths:
        by_depth[d] = analyze_depth_dir(_resolve_run_dir(eval_dir, run_name, d, multi))

    reasons: list[str] = []
    for d, rep in by_depth.items():
        if not rep["exists"]:
            reasons.append(f"Missing summary.json for T={d} ({rep['run_dir']})")
            continue
        if require_no_errors and rep["total_unresolved_errors"] > 0:
            reasons.append(f"T={d} has {rep['total_unresolved_errors']} unresolved sample error(s)")
        for bname, fo in rep["fake_output"].items():
            if fo["rate"] > max_fake_output_rate:
                reasons.append(
                    f"T={d} {bname} fake ```output rate {fo['rate']:.3f} "
                    f"({fo['count']}/{fo['total']}) > {max_fake_output_rate:.3f}"
                )

    deltas_vs_t1: dict[str, dict[str, float]] = {}
    wins_by_depth: dict[int, int] = {}
    if 1 in by_depth and by_depth[1]["exists"]:
        base_b = by_depth[1]["benchmarks"]
        for d in depths:
            if d <= 1 or not by_depth[d]["exists"]:
                continue
            d_map: dict[str, float] = {}
            wins = 0
            for bname, info in by_depth[d]["benchmarks"].items():
                if bname not in base_b or info["n"] == 0 or base_b[bname]["n"] == 0:
                    continue
                delta = round(info["score"] - base_b[bname]["score"], 4)
                d_map[bname] = delta
                if delta > 0.0:
                    wins += 1
                if delta < -max_regression:
                    reasons.append(
                        f"T={d} {bname} regressed {delta:+.4f} vs T=1 (limit {-max_regression:+.4f})"
                    )
            deltas_vs_t1[f"t{d}"] = d_map
            wins_by_depth[d] = wins
        if wins_by_depth and max(wins_by_depth.values()) < min_wins_vs_t1:
            reasons.append(
                f"No looped depth achieved >= {min_wins_vs_t1} benchmark win(s) vs T=1 (wins={wins_by_depth})"
            )

    return {
        "run_name": run_name,
        "depths": depths,
        "passed": len(reasons) == 0,
        "fail_reasons": reasons,
        "wins_vs_t1": wins_by_depth,
        "deltas_vs_t1": deltas_vs_t1,
        "by_depth": {f"t{d}": rep for d, rep in by_depth.items()},
    }


def _print_report(report: dict[str, Any]) -> None:
    print(f"=== Eval Gate Report: {report['run_name']} (depths={report['depths']}) ===")
    depths = report["depths"]
    all_benches = sorted(
        set().union(*(report["by_depth"][f"t{d}"]["benchmarks"].keys() for d in depths))
    )
    if all_benches:
        header = f"{'Benchmark':<20}" + "".join(f"{f'T={d}':>9}" for d in depths)
        if 1 in depths:
            header += "".join(f"{f'T{d}-T1':>9}" for d in depths if d > 1)
        print(header)
        print("-" * len(header))
        for b in all_benches:
            line = f"{b:<20}"
            for d in depths:
                info = report["by_depth"][f"t{d}"]["benchmarks"].get(b)
                line += f"{info['score']:9.4f}" if info else f"{'-':>9}"
            if 1 in depths:
                for d in depths:
                    if d <= 1:
                        continue
                    dlt = report["deltas_vs_t1"].get(f"t{d}", {}).get(b)
                    line += f"{dlt:+9.4f}" if dlt is not None else f"{'-':>9}"
            print(line)

    print("\n--- Diagnostics ---")
    for d in depths:
        rep = report["by_depth"][f"t{d}"]
        fo_str = ", ".join(f"{k}={v['count']}/{v['total']} ({v['rate']:.3f})" for k, v in rep["fake_output"].items()) or "none"
        lk_str = ", ".join(f"{k}={v}" for k, v in rep["think_leaks"].items()) or "0"
        ir_str = f"{rep['bfcl_live_irrelevance']:.4f}" if rep["bfcl_live_irrelevance"] is not None else "n/a"
        print(
            f"  T={d}: errors={rep['total_unresolved_errors']} | fake_output=[{fo_str}] "
            f"| </think>_leaks=[{lk_str}] | bfcl_live_irrel={ir_str}"
        )

    verdict = "PASS" if report["passed"] else "FAIL"
    print(f"\n[GATE VERDICT] {verdict}")
    for r in report["fail_reasons"]:
        print(f"  - {r}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Check fast diagnostic eval gate for LFM3 looped runs.")
    parser.add_argument("--eval-dir", type=Path, default=Path("eval_runs"))
    parser.add_argument("--run-name", type=str, required=True)
    parser.add_argument("--depths", type=str, default="1,2,3")
    parser.add_argument("--max-fake-output-rate", type=float, default=0.02)
    parser.add_argument("--max-regression", type=float, default=0.03)
    parser.add_argument("--min-wins-vs-t1", type=int, default=1)
    parser.add_argument("--allow-errors", action="store_true")
    parser.add_argument("--strict", action="store_true", help="Exit code 1 if gate fails.")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    depths = [int(x.strip()) for x in args.depths.split(",") if x.strip()]
    report = evaluate_gate(
        eval_dir=args.eval_dir,
        run_name=args.run_name,
        depths=depths,
        max_fake_output_rate=args.max_fake_output_rate,
        max_regression=args.max_regression,
        min_wins_vs_t1=args.min_wins_vs_t1,
        require_no_errors=not args.allow_errors,
    )
    _print_report(report)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if (report["passed"] or not args.strict) else 1


if __name__ == "__main__":
    raise SystemExit(main())

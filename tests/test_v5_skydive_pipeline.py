"""End-to-end tests for the Friday v1 Skydive v5 dataset pipeline and promotion gates."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.check_skydive_gate import evaluate_skydive_gate  # noqa: E402
from scripts.data.build_v5_skydive_scaffold import build_friday_v1_scaffold  # noqa: E402
from scripts.data.generate_v5_skydive import generate_v5_skydive_records  # noqa: E402
from scripts.data.v5_contract import CONTRACT_VERSION  # noqa: E402


def test_generate_v5_skydive_covers_all_six_buckets() -> None:
    recs = generate_v5_skydive_records(count_per_bucket=4, seed=7)
    categories = {r["category"] for r in recs}
    assert {
        "skydive_v5_foveation",
        "skydive_v5_motor_drag",
        "skydive_v5_ultrafast",
        "skydive_v5_voice_steering",
        "skydive_v5_draw_overlay",
        "skydive_v5_delegate_docked",
        "skydive_v5_specialist_mcp",
    }.issubset(categories)
    for rec in recs:
        assert rec["contract_version"] == CONTRACT_VERSION
        if rec["track"] == "openfriday_friday_mode":
            assert rec["messages"][-1]["thinking"] == ""


def test_build_friday_v1_scaffold_grouped_split_and_report(tmp_path: Path) -> None:
    from scripts.data.audit_friday_tokens import audit

    out_dir = tmp_path / "processed_v1"
    report = build_friday_v1_scaffold(output_dir=out_dir, count_per_bucket=6, val_ratio=0.2, seed=42)
    assert report["dataset_version"] == "processed_v1"
    assert report["model_target"] == "Friday v1"
    assert report["contract_version"] == CONTRACT_VERSION
    assert report["modality_summary"] == "text_only_scaffold"
    assert report["train_val_group_overlap"] == 0
    assert report["train_count"] > 0 and report["val_count"] > 0
    assert (out_dir / "dataset_report.json").exists()
    assert (out_dir / "train" / "v5_skydive.parquet").exists()
    assert (out_dir / "val" / "val.parquet").exists()
    assert "train/v5_skydive.parquet" in report["shards"]
    assert "val/val.parquet" in report["shards"]
    audit(out_dir)


def test_skydive_promotion_gate_and_loop_kill_gate() -> None:
    passing = {
        "librispeech_clean": 0.962,
        "screenspot_pro": 0.51,
        "osworld_g": 0.64,
        "interrupted_pivot_compliance": 0.94,
        "draw_overlay_schema_valid": 0.995,
        "warm_tick_p50_ms": 280.0,
    }
    res_keep = evaluate_skydive_gate(passing, t1_control_downstream_avg=0.58, t3_loop_downstream_avg=0.63)
    assert res_keep.passed is True
    assert res_keep.retain_recurrent_depth is True

    res_kill = evaluate_skydive_gate(passing, t1_control_downstream_avg=0.58, t3_loop_downstream_avg=0.585)
    assert res_kill.passed is True
    assert res_kill.retain_recurrent_depth is False

    failing = dict(passing, librispeech_clean=0.91, warm_tick_p50_ms=650.0)
    res_fail = evaluate_skydive_gate(failing)
    assert res_fail.passed is False
    assert len(res_fail.failures) == 2

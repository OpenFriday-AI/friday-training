from __future__ import annotations

import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

_DATA_DIR = Path(__file__).resolve().parent.parent / "scripts" / "data"
if str(_DATA_DIR) not in sys.path:
    sys.path.insert(0, str(_DATA_DIR))

from quarantine_loop_data import classify_row_reasons, run_quarantine  # noqa: E402


def _make_row(
    rid: str,
    source: str,
    category: str,
    messages: list[dict],
    rendered_text: str = "<|im_start|>assistant\n<think></think>ok<|im_end|>",
    bucket: str = "le_1k",
) -> dict:
    return {
        "id": rid,
        "source": source,
        "category": category,
        "modality": "text",
        "length_bucket": bucket,
        "token_count": 100,
        "num_images": 0,
        "images_json": "[]",
        "tools_json": "[]",
        "messages_json": json.dumps(messages),
        "rendered_text": rendered_text,
    }


def test_classify_row_reasons_flags_real_contamination_only() -> None:
    clean = _make_row(
        "c1",
        "gsm_clean",
        "assistant_replay",
        [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "2+2 = 4. \\boxed{4}"}],
    )
    assert classify_row_reasons(clean) == []

    # Tool-call-only assistant turns are valid and must NOT be dropped as empty
    tc_only = _make_row(
        "tc1",
        "ServiceNow/GroundCUA",
        "computer_use_gui",
        [
            {"role": "user", "content": "click ok"},
            {"role": "assistant", "content": "", "tool_calls": [{"name": "click", "arguments": {"x": 10, "y": 20}}]},
        ],
    )
    assert classify_row_reasons(tc_only) == []

    fake_out = _make_row(
        "f1",
        "allenai/tulu-3-sft-mixture",
        "assistant_replay",
        [
            {"role": "user", "content": "solve"},
            {"role": "assistant", "content": "```python\nimport sympy as sp\n```\n```output\n30\n```\n\\boxed{30}"},
        ],
    )
    r_fake = classify_row_reasons(fake_out)
    assert "code_output_fence" in r_fake
    assert "py_sympy_boxed" in r_fake

    empty_row = _make_row(
        "e1",
        "allenai/tulu-3-sft-mixture",
        "assistant_replay",
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "   "}],
    )
    assert classify_row_reasons(empty_row) == ["truly_empty_assistant"]

    think_leak = _make_row(
        "t1",
        "Nanbeige/ToolMind",
        "tool_calling",
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "<think>unclosed"}],
        rendered_text="<|im_start|>assistant\n<think></think><think>unclosed<|im_end|>",
    )
    r_think = classify_row_reasons(think_leak)
    assert "content_think_tag" in r_think
    assert "rendered_think_mismatch" in r_think


def test_run_quarantine_preserves_schema_and_writes_reports(tmp_path: Path) -> None:
    in_dir = tmp_path / "processed"
    out_dir = tmp_path / "processed_v2"
    q_dir = tmp_path / "quarantine_v2"
    (in_dir / "train").mkdir(parents=True)
    (in_dir / "val").mkdir(parents=True)

    train_rows = [
        _make_row("ok_1", "clean_src", "assistant_replay", [{"role": "assistant", "content": "clean \\boxed{1}"}]),
        _make_row("ok_tc", "GroundCUA", "computer_use_gui", [{"role": "assistant", "content": "", "tool_calls": [{"name": "click"}]}]),
        _make_row("bad_out", "allenai/tulu-3-sft-mixture", "assistant_replay", [{"role": "assistant", "content": "```output\n42\n```"}]),
    ]
    val_rows = [
        _make_row("ok_v", "clean_src", "assistant_replay", [{"role": "assistant", "content": "clean val"}]),
        _make_row("bad_empty", "allenai/tulu-3-sft-mixture", "assistant_replay", [{"role": "assistant", "content": ""}]),
    ]
    train_tbl = pa.Table.from_pylist(train_rows)
    val_tbl = pa.Table.from_pylist(val_rows)
    pq.write_table(train_tbl, in_dir / "train" / "bucket_le_1k.parquet")
    pq.write_table(val_tbl, in_dir / "val" / "val.parquet")

    report = run_quarantine(in_dir, out_dir, q_dir)
    assert report["counts"] == {
        "input_total": 5,
        "kept_total": 3,
        "dropped_total": 2,
        "drop_rate_pct": 40.0,
        "train_kept": 2,
        "train_dropped": 1,
        "val_kept": 1,
        "val_dropped": 1,
    }

    out_train = pq.read_table(out_dir / "train" / "bucket_le_1k.parquet")
    out_val = pq.read_table(out_dir / "val" / "val.parquet")
    assert out_train.schema == train_tbl.schema
    assert out_val.schema == val_tbl.schema
    assert [r["id"] for r in out_train.to_pylist()] == ["ok_1", "ok_tc"]
    assert [r["id"] for r in out_val.to_pylist()] == ["ok_v"]

    q_tbl = pq.read_table(q_dir / "quarantined.parquet")
    assert {r["id"] for r in q_tbl.to_pylist()} == {"bad_out", "bad_empty"}
    assert (q_dir / "quarantine_report.json").exists()
    assert (out_dir / "dataset_report.json").exists()
    ds_rep = json.loads((out_dir / "dataset_report.json").read_text(encoding="utf-8"))
    assert ds_rep["counts"]["final_total"] == 3
    assert len(ds_rep["shards"]["train/bucket_le_1k.parquet"]["sha256"]) == 64

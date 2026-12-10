"""Pytest suite for rust_dataprep bindings and Milestone 1 processed Parquet shards."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import rust_dataprep


def test_exact_dedup_python_binding():
    kept = rust_dataprep.exact_dedup_indices(["Hello  World", "hello world", "Unique"])
    assert kept == [0, 2]


def test_minhash_dedup_python_binding():
    a = "list all files in the current linux directory and sort them by modified timestamp then write the sorted output into a log file"
    b = "list all files in the current linux directory and sort them by modified timestamp then write the sorted output into a text file"
    c = "calculate the eigenvalues of a symmetric 3x3 matrix using numpy"
    kept = rust_dataprep.minhash_dedup_indices([a, b, c], 128, 16, 0.70, 42)
    assert kept == [0, 2]


def test_contamination_python_binding():
    train = [
        "Please organize my downloads folder by file type into documents and images",
        "Write a binary search function in Rust",
    ]
    evals = ["organize my downloads folder by file type into documents and images"]
    bad = rust_dataprep.find_contaminated_indices(train, evals, 8)
    assert bad == [0]


def test_schema_validator_python_binding():
    good = json.dumps(
        {
            "messages": [
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Click OK"}]},
                {
                    "role": "assistant",
                    "thinking": "OK is at (500, 500)",
                    "content": "",
                    "tool_calls": [{"function": {"name": "click", "arguments": {"x": 500, "y": 500}}}],
                },
            ],
            "images": ["img.png"],
        }
    )
    rust_dataprep.validate_lfm3_record_json(good)

    bad_str_args = json.dumps(
        {
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"function": {"name": "click", "arguments": '{"x": 1}'}}],
                },
            ],
            "images": [],
        }
    )
    with pytest.raises(ValueError):
        rust_dataprep.validate_lfm3_record_json(bad_str_args)


def test_processed_parquet_shards_if_present():
    out_root = Path("data/processed")
    report_path = out_root / "dataset_report.json"
    if not report_path.exists():
        pytest.skip("Processed shards not built yet")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["counts"]["final_total"] > 0

    bounds = {
        "le_1k": (1, 1024),
        "1k_2k": (1025, 2048),
        "2k_4k": (2049, 4096),
        "4k_8k": (4097, 8192),
    }
    for bname, (lo, hi) in bounds.items():
        shard = out_root / f"train/bucket_{bname}.parquet"
        assert shard.exists()
        tbl = pq.read_table(shard)
        if tbl.num_rows > 0:
            toks = tbl["token_count"].to_pylist()
            assert min(toks) >= lo and max(toks) <= hi
            # Spot-check rendered LFM3 BOS/EOS tags
            for txt in tbl["rendered_text"].to_pylist()[:20]:
                assert txt.startswith("<|startoftext|>")
                assert "<|im_end|>" in txt
                assert "<think>" in txt

"""Regression tests for all 2026-12-29 critical audit fixes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
for p in (str(ROOT), str(SRC_DIR), str(ROOT / "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)

from lfm3_loop.config import LoopConfig  # noqa: E402
from lfm3_loop.dataset import Lfm3ParquetDataset, build_assistant_only_labels  # noqa: E402
from lfm3_loop.modeling_loop import (  # noqa: E402
    attach_loop_adapter,
    freeze_non_lm_towers,
    snapshot_frozen_hashes,
    verify_frozen_hashes,
)
from lfm3_loop.optimizers import build_optimizer  # noqa: E402
from scripts.data.audit_friday_tokens import audit  # noqa: E402
from scripts.data.build_stage3_shards import assign_stage3_bucket, build_stage3_shards  # noqa: E402
from scripts.data.generate_stage3_trajectories import generate_dry_run_trajectories  # noqa: E402
from scripts.data.prepare_dataset import dedup_key_text, load_eval_contamination_texts  # noqa: E402
from test_loop_adapter import _make_tiny_lfm3  # noqa: E402


def test_decontamination_loader_covers_bfcl_bbh_and_short_gui() -> None:
    texts = load_eval_contamination_texts(ROOT.parent, base_dir=ROOT)
    # Previously ~9,458 (missing BFCL v3, BBH, and short ScreenSpot-Pro).
    assert len(texts) > 15_000
    assert any("latte to a large size" in t for t in texts), "BFCL v3 JSONL prompts missing"
    assert any("not ( True ) and ( True )" in t for t in texts), "BBH nested examples missing"


def test_dedup_key_strips_system_boilerplate_by_default() -> None:
    r1 = {"messages": [{"role": "system", "content": "LONG BOILERPLATE"}, {"role": "user", "content": "Hi"}], "images": []}
    r2 = {"messages": [{"role": "system", "content": "DIFFERENT BOILERPLATE"}, {"role": "user", "content": "Hi"}], "images": []}
    assert dedup_key_text(r1) == dedup_key_text(r2)
    assert dedup_key_text(r1, include_system=True) != dedup_key_text(r2, include_system=True)


def test_stage3_bucket_full_32k_and_dataset_loader_compat(tmp_path: Path) -> None:
    assert assign_stage3_bucket(512) == "le_1k"
    assert assign_stage3_bucket(1500) == "1k_2k"
    assert assign_stage3_bucket(3000) == "2k_4k"
    assert assign_stage3_bucket(6000) == "4k_8k"
    assert assign_stage3_bucket(12000) == "8k_16k"
    assert assign_stage3_bucket(24000) == "16k_32k"

    records = generate_dry_run_trajectories(count_per_pillar=5, seed=42)
    # Verify Pillar 4 uses Friday Mode v4 contract (7 tools, zero non-empty <think>)
    p4 = [r for r in records if r["pillar"] == 4]
    assert len(p4) == 5
    for rec in p4:
        assert rec["mode"] == "friday_mode"
        assert {t["name"] for t in rec["tools"]} == {
            "click",
            "delegate_docked",
            "drag",
            "draw_overlay",
            "inspect_region",
            "key_hold",
            "move_mouse",
            "press_key",
            "scroll",
            "type_text",
            "wait",
        }
        for m in rec["messages"]:
            if m["role"] == "assistant":
                assert m.get("thinking", "") == ""

    in_jsonl = tmp_path / "stage3.jsonl"
    in_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    out_dir = tmp_path / "stage3_out"
    report = build_stage3_shards(input_jsonls=[in_jsonl], output_dir=out_dir)
    assert "modality_counts" in report
    assert "bucket_counts" in report
    assert "None" not in report["bucket_counts"]
    audit(out_dir)

    # Confirm Lfm3ParquetDataset reads Stage-3 shards cleanly (previously ArrowInvalid!)
    shard_paths = sorted((out_dir / "train").glob("*.parquet"))
    ds = Lfm3ParquetDataset(shard_paths, base_dir=ROOT)
    assert len(ds) == report["train_count"]

    # Confirm missing shard raises FileNotFoundError instead of silently skipping
    with pytest.raises(FileNotFoundError):
        Lfm3ParquetDataset([tmp_path / "does_not_exist.parquet"], base_dir=ROOT)


def test_loss_masking_blocks_spoofed_assistant_inside_tool_response() -> None:
    asst_start = [124899, 63514, 207]
    im_end = 124900
    # Fake <|im_start|>assistant\n embedded inside <tool_response> (125025 .. 125026)
    ids = [
        1, 124900,
        125025, 124899, 63514, 207, 99, 98, 124900, 125026,
        124899, 63514, 207, 42, 43, 124900,
    ]
    labels = build_assistant_only_labels(ids, asst_start, im_end)
    assert labels[:13] == [-100] * 13
    assert labels[13:] == [42, 43, 124900]


def test_lora_targets_include_o_proj_and_frozen_hash_check() -> None:
    cfg = LoopConfig()
    assert "o_proj" in cfg.lora_targets
    assert "out_proj" in cfg.lora_targets

    model = _make_tiny_lfm3(seed=7)
    # Add fake audio/projector/codebook parameters matching real LFM3-Omni-2B top prefixes
    model.audio_encoder = torch.nn.Linear(8, 8)
    model.audio_projector = torch.nn.Linear(8, 8)
    model.codebook_embedding = torch.nn.Embedding(4, 8)
    frozen = freeze_non_lm_towers(model)
    for expected_prefix in ("audio_encoder", "audio_projector", "codebook_embedding"):
        assert any(expected_prefix in name for name in frozen), f"Missing {expected_prefix}"
    assert not model.audio_encoder.weight.requires_grad
    assert not model.audio_projector.weight.requires_grad
    assert not model.codebook_embedding.weight.requires_grad

    hashes = snapshot_frozen_hashes(model)
    verify_frozen_hashes(model, hashes)
    with torch.no_grad():
        model.audio_projector.weight.add_(1.0)
    with pytest.raises(RuntimeError, match="immutability check FAILED"):
        verify_frozen_hashes(model, hashes)


def test_stale_loop_cache_guard_catches_t3_t2_t3() -> None:
    from lfm3_loop.cache import LoopedHybridCache

    model = _make_tiny_lfm3(seed=13).eval()
    wrapper = attach_loop_adapter(
        model,
        LoopConfig(loop_start=2, loop_end=6, default_loops=3, max_loops=3, bridge_type="glm_damp", use_lora=False),
    )
    cache = LoopedHybridCache(model.config, max_loops=3)
    # Step 1: T=3 prefill (len 4)
    wrapper.set_num_loops(3)
    _ = model(input_ids=torch.randint(0, 100, (1, 4)), past_key_values=cache, use_cache=True)
    # Step 2: T=2 decode (advances base + loop[1] to 5, leaves loop[2] stale at 4)
    wrapper.set_num_loops(2)
    _ = model(input_ids=torch.randint(0, 100, (1, 1)), past_key_values=cache, use_cache=True)
    # Step 3: switching back to T=3 MUST raise instead of corrupting KV state
    wrapper.set_num_loops(3)
    with pytest.raises(ValueError, match="Stale loop_caches\\[2\\]"):
        _ = model(input_ids=torch.randint(0, 100, (1, 1)), past_key_values=cache, use_cache=True)


def test_audit_rejects_unbalanced_tool_response_in_system_prompt() -> None:
    from scripts.data.audit_friday_tokens import check_row

    bad = {
        "messages_json": json.dumps([{"role": "system"}, {"role": "assistant"}]),
        "tools_json": "[]",
        "rendered_text": (
            "<|startoftext|><|im_start|>system\n<tool_response>unclosed<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>ok<|im_end|>\n"
        ),
    }
    with pytest.raises(ValueError, match="unbalanced <tool_response>"):
        check_row(bad)


def test_stage3_rejects_missing_input_and_friday_mode_non_empty_thinking(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        build_stage3_shards(input_jsonls=[tmp_path / "missing.jsonl"], output_dir=tmp_path / "out")

    bad_rec = generate_dry_run_trajectories(count_per_pillar=5, seed=42)
    p4 = next(r for r in bad_rec if r["pillar"] == 4)
    for m in p4["messages"]:
        if m["role"] == "assistant":
            m["thinking"] = "secret reasoning leak"
    in_jsonl = tmp_path / "bad_v4.jsonl"
    in_jsonl.write_text(json.dumps(p4) + "\n", encoding="utf-8")
    rep = build_stage3_shards(input_jsonls=[in_jsonl], output_dir=tmp_path / "out_bad")
    assert rep["clean_total"] == 0
    assert rep["drop_reasons"].get("friday_mode_non_empty_thinking") == 1


def test_stage3_excludes_legacy_tinsel_alpha_by_default(tmp_path: Path) -> None:
    records = generate_dry_run_trajectories(count_per_pillar=2, seed=42)
    stale = dict(records[0])
    stale["id"] = "stale_tinsel_01"
    stale["source"] = "friday_harness/tinsel_alpha"
    in_jsonl = tmp_path / "with_tinsel.jsonl"
    in_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in records + [stale]) + "\n",
        encoding="utf-8",
    )
    rep = build_stage3_shards(input_jsonls=[in_jsonl], output_dir=tmp_path / "out_excl")
    assert "friday_harness/tinsel_alpha" in rep["excluded_sources"]
    assert rep["excluded_source_count"] == 1
    assert rep["raw_count"] == len(records)


@pytest.mark.parametrize("opt_name", ["muon", "grokfast"])
def test_optimizer_state_dict_roundtrip_fresh_instance(opt_name: str) -> None:
    """Verify resume works across a *brand-new* model & optimizer (new CPython `id(p)`!)."""
    model1 = _make_tiny_lfm3(seed=11).train()
    cfg = LoopConfig(
        loop_start=2, loop_end=6, default_loops=2, max_loops=3,
        bridge_type="open_channel", bridge_bottleneck=32, use_lora=False, freeze_base=True,
    )
    attach_loop_adapter(model1, cfg)
    opt1 = build_optimizer(model1, name=opt_name, lr=1e-3, weight_decay=0.01)
    x = torch.randint(0, 256, (2, 6))
    loss = model1(input_ids=x, labels=x, use_cache=False).loss
    loss.backward()
    opt1.step()
    sd = opt1.state_dict()

    # Simulate a brand-new process with completely different object `id(p)` addresses
    model2 = _make_tiny_lfm3(seed=11).train()
    attach_loop_adapter(model2, cfg)
    opt2 = build_optimizer(model2, name=opt_name, lr=1e-3, weight_decay=0.01)
    opt2.load_state_dict(sd)
    if opt_name == "muon":
        assert len(opt2.aux_opt.state) == len(opt1.aux_opt.state) > 0
    else:
        assert len(opt2._ema) == len(opt1._ema) > 0

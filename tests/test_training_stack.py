"""Milestone 3 verification suite: optimizers, multimodal bucketed dataset, and checkpoint/resume."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lfm3_loop import LoopConfig, attach_loop_adapter
from lfm3_loop.dataset import (
    BucketBatchSampler,
    Lfm3MultimodalCollator,
    Lfm3ParquetDataset,
    build_assistant_only_labels,
)
from lfm3_loop.optimizers import build_cosine_scheduler, build_optimizer
from lfm3_loop.train import _load_checkpoint, _save_atomic_checkpoint, evaluate_multi_depth

# Reuse tiny real LFM3 factory from test_loop_adapter
sys.path.insert(0, str(ROOT / "tests"))
from test_loop_adapter import _make_tiny_lfm3


@pytest.mark.parametrize("opt_name", ["adamw", "grokfast", "muon"])
def test_pluggable_optimizers_step_and_scheduler(opt_name: str):
    """AdamW, Grokfast, and Muon all step cleanly over frozen-base loop adapters."""
    model = _make_tiny_lfm3(seed=21).train()
    cfg = LoopConfig(
        loop_start=2,
        loop_end=6,
        default_loops=2,
        max_loops=3,
        bridge_type="open_channel",
        bridge_bottleneck=32,
        use_lora=False,
        freeze_base=True,
    )
    attach_loop_adapter(model, cfg)
    opt = build_optimizer(model, name=opt_name, lr=1e-3, weight_decay=0.01)
    sched = build_cosine_scheduler(opt, warmup_steps=2, total_steps=6)

    x = torch.randint(0, 256, (2, 6))
    for _ in range(3):
        opt.zero_grad()
        loss = model(input_ids=x, labels=x, use_cache=False).loss
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        sched.step()

    for p in model.parameters():
        assert torch.isfinite(p).all()


def test_assistant_only_loss_masking():
    """Only tokens after `<|im_start|>assistant\\n` up to `<|im_end|>` are supervised."""
    asst_start = [10, 11]
    im_end = 12
    # [sys... 12] [user... 12] [10, 11, 20, 21, 12] [user 30, 12] [10, 11, 40, 12]
    ids = [1, 2, 12, 3, 4, 12, 10, 11, 20, 21, 12, 30, 12, 10, 11, 40, 12]
    labels = build_assistant_only_labels(ids, asst_start, im_end)
    expected = [-100, -100, -100, -100, -100, -100, -100, -100, 20, 21, 12, -100, -100, -100, -100, 40, 12]
    assert labels == expected


def test_real_parquet_dataset_and_collator():
    """Load real rows from `data/processed/val/val.parquet` and verify text + image_text collation."""
    val_p = ROOT / "data" / "processed" / "val" / "val.parquet"
    if not val_p.is_file():
        pytest.skip("val.parquet not present")

    from transformers import AutoProcessor, AutoTokenizer

    model_dir = ROOT / "models" / "LFM3-Omni-2B"
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    proc = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True)

    ds = Lfm3ParquetDataset([val_p], base_dir=ROOT, max_samples=64, text_only=False, seed=42)
    assert len(ds) > 0
    sampler = BucketBatchSampler(ds, bucket_batch_sizes={"le_1k": 2, "1k_2k": 2, "2k_4k": 1, "4k_8k": 1}, shuffle=False)
    collator = Lfm3MultimodalCollator(tokenizer=tok, processor=proc, base_dir=ROOT, max_length=2048)

    text_checked = False
    img_checked = False
    for idxs in sampler:
        items = [ds[i] for i in idxs]
        # Verify homogeneous bucket & modality within every batch
        assert len({it["length_bucket"] for it in items}) == 1
        assert len({it["modality"] for it in items}) == 1
        mod = items[0]["modality"]
        if mod == "text" and not text_checked:
            batch = collator(items)
            assert "input_ids" in batch and "labels" in batch
            assert (batch["labels"] != -100).any(), "No supervised assistant tokens!"
            assert (batch["labels"] == -100).any(), "Non-assistant tokens were not masked!"
            text_checked = True
        elif mod == "image_text" and not img_checked:
            batch = collator(items)
            assert "input_ids" in batch and "labels" in batch
            assert (batch["labels"] != -100).any()
            img_checked = True
        if text_checked and img_checked:
            break

    assert text_checked, "Expected at least one text batch in val.parquet"
    assert img_checked, "Expected at least one image_text batch in val.parquet"


def test_atomic_checkpoint_and_multi_depth_eval(tmp_path: Path):
    """Atomic checkpoint save/resume + multi-depth ΔNLL(T=1 -> T=2,3) evaluation."""
    model = _make_tiny_lfm3(seed=33).train()
    cfg = LoopConfig(loop_start=2, loop_end=6, default_loops=2, max_loops=3, bridge_type="gated", bridge_bottleneck=32)
    wrapper = attach_loop_adapter(model, cfg)
    opt = build_optimizer(model, name="adamw", lr=1e-3)
    sched = build_cosine_scheduler(opt, warmup_steps=1, total_steps=5)

    x = torch.randint(0, 256, (2, 6))
    opt.zero_grad()
    model(input_ids=x, labels=x, use_cache=False).loss.backward()
    opt.step()
    sched.step()

    ckpt_dir = tmp_path / "latest_ckpt"
    _save_atomic_checkpoint(ckpt_dir, wrapper, opt, sched, step=1, epoch=0, best_val_nll=4.2)

    # Reload into a fresh model & optimizer
    model2 = _make_tiny_lfm3(seed=33).train()
    wrapper2 = attach_loop_adapter(model2, cfg)
    opt2 = build_optimizer(model2, name="adamw", lr=1e-3)
    sched2 = build_cosine_scheduler(opt2, warmup_steps=1, total_steps=5)
    st = _load_checkpoint(ckpt_dir, wrapper2, opt2, sched2)
    assert st["step"] == 1
    assert abs(st["best_val_nll"] - 4.2) < 1e-6

    # Evaluate multi-depth ΔNLL(T=1 -> T=2, 3)
    dummy_val = [{"input_ids": x, "attention_mask": torch.ones_like(x), "labels": x}]
    metrics = evaluate_multi_depth(model2, wrapper2, dummy_val, [1, 2, 3], torch.device("cpu"), torch.float32)
    assert "val/nll_t1" in metrics and "val/nll_t2" in metrics and "val/nll_t3" in metrics
    assert "val/delta_nll_t1_to_t2" in metrics and "val/delta_nll_t1_to_t3" in metrics

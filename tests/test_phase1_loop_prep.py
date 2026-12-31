from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import yaml

_ROOT = Path(__file__).resolve().parent.parent
_EVALS_DIR = _ROOT / "evals"
_SRC_DIR = _ROOT / "src"
for d in (_EVALS_DIR, _SRC_DIR):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

from check_eval_gate import evaluate_gate  # noqa: E402
from compare_quant_gap import compare_quant  # noqa: E402
from lfm3_loop.adapters import PerPassLoRALinear  # noqa: E402
from lfm3_loop.config import LoopConfig  # noqa: E402


def test_per_pass_shared_loop_and_all_passes_lora_modes() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 4, 16)

    for mode, expected_adapters in [("per_pass", 2), ("shared_loop", 1), ("all_passes", 1)]:
        base = nn.Linear(16, 16, bias=False)
        mod = PerPassLoRALinear(base, num_extra_passes=2, rank=4, alpha=8.0, lora_mode=mode)
        assert len(mod.lora_A) == expected_adapters
        assert len(mod.lora_B) == expected_adapters

        # Make LoRA weights non-zero so pass gating is observable
        with torch.no_grad():
            for b in mod.lora_B:
                b.fill_(0.25)

        base_out = base(x)
        mod.active_pass = 0
        if mode in ("per_pass", "shared_loop"):
            assert torch.equal(mod(x), base_out)
        else:
            assert not torch.equal(mod(x), base_out)

        mod.active_pass = 1
        out_p1 = mod(x)
        assert not torch.equal(out_p1, base_out)

        mod.active_pass = 2
        out_p2 = mod(x)
        if mode in ("shared_loop", "all_passes"):
            assert torch.equal(out_p1, out_p2)
        else:
            # Give pass 2 a distinct adapter weight to confirm per-pass isolation
            with torch.no_grad():
                mod.lora_B[1].fill_(0.75)
            assert not torch.equal(out_p1, mod(x))


def test_phase1_configs_validate_and_point_to_processed_v1() -> None:
    expected = [
        "phase1_control_t1_lora_r32.yaml",
        "phase1_0lora_gated.yaml",
        "phase1_0lora_loopres.yaml",
        "phase1_loop_lora_gated.yaml",
        "phase1_shared_loop_lora_gated.yaml",
    ]
    for fn in expected:
        cfg_path = _ROOT / "configs" / fn
        assert cfg_path.is_file(), f"Missing {cfg_path}"
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        loop_cfg = LoopConfig.from_dict(raw["loop"])
        loop_cfg.validate(24)
        for shard in raw["data"]["train_shards"] + raw["data"]["val_shards"]:
            assert shard.startswith("data/archive_pre_v1/"), f"{fn} should reference data/archive_pre_v1: {shard}"
            assert (_ROOT / shard).is_file(), f"Missing shard referenced by {fn}: {shard}"
        assert loop_cfg.loop_start == 8 and loop_cfg.loop_end == 16

    # Verify parameter-matched T=1 LoRA control matches 2x rank-16 in phase1_loop_lora_gated
    ctrl = yaml.safe_load((_ROOT / "configs/phase1_control_t1_lora_r32.yaml").read_text(encoding="utf-8"))
    main = yaml.safe_load((_ROOT / "configs/phase1_loop_lora_gated.yaml").read_text(encoding="utf-8"))
    assert ctrl["loop"]["lora_mode"] == "all_passes"
    assert ctrl["loop"]["lora_rank"] == main["loop"]["lora_rank"] * (main["loop"]["max_loops"] - 1)


def test_check_eval_gate_catches_errors_and_fake_output_and_passes_clean(tmp_path: Path) -> None:
    # Failing run: unresolved error + fake ```output + regression
    for d, g_score, fake in [(1, 0.78, False), (2, 0.56, True)]:
        d_dir = tmp_path / f"bad_t{d}"
        d_dir.mkdir()
        (d_dir / "summary.json").write_text(
            json.dumps(
                {
                    "gsm8k": {"n": 10, "score": g_score, "metric": "exact_match", "errors": 0},
                    "librispeech_clean": {"n": 0, "score": 0.0, "metric": "1-wer", "errors": 200},
                }
            ),
            encoding="utf-8",
        )
        rows = [
            {"id": f"gsm_{i}", "score": 1.0, "content": "```output\n30\n```" if fake else "ok"}
            for i in range(10)
        ]
        (d_dir / "gsm8k.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    rep_bad = evaluate_gate(tmp_path, "bad", [1, 2])
    assert not rep_bad["passed"]
    joined = " | ".join(rep_bad["fail_reasons"])
    assert "unresolved sample error" in joined
    assert "fake ```output" in joined
    assert "regressed" in joined

    # Passing run: clean + T=2 wins
    for d, g_score in [(1, 0.78), (2, 0.81)]:
        d_dir = tmp_path / f"good_t{d}"
        d_dir.mkdir()
        (d_dir / "summary.json").write_text(
            json.dumps({"gsm8k": {"n": 10, "score": g_score, "metric": "exact_match", "errors": 0}}),
            encoding="utf-8",
        )
        rows = [{"id": f"gsm_{i}", "score": 1.0, "content": "step by step \\boxed{4}"} for i in range(10)]
        (d_dir / "gsm8k.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    rep_good = evaluate_gate(tmp_path, "good", [1, 2])
    assert rep_good["passed"]
    assert rep_good["wins_vs_t1"][2] == 1


def test_compare_quant_gap_computes_exact_recovery_ratio() -> None:
    bf16 = {"screenspot_v2": {"n": 100, "score": 0.83}, "gsm8k": {"n": 100, "score": 0.79}}
    q4b = {"screenspot_v2": {"n": 100, "score": 0.73}, "gsm8k": {"n": 100, "score": 0.75}}
    q4l = {"screenspot_v2": {"n": 100, "score": 0.78}, "gsm8k": {"n": 100, "score": 0.77}}
    res = compare_quant(bf16, q4b, q4l)
    assert res["benchmarks"]["screenspot_v2"]["quant_gap"] == pytest.approx(0.10)
    assert res["benchmarks"]["screenspot_v2"]["rescue_delta"] == pytest.approx(0.05)
    assert res["benchmarks"]["screenspot_v2"]["rescue_ratio"] == pytest.approx(0.50)
    assert res["benchmarks"]["gsm8k"]["rescue_ratio"] == pytest.approx(0.50)

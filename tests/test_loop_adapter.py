"""Milestone 2 verification suite for `lfm3_loop` recurrent-depth adapters.

Tests against LiquidAI's real `Lfm3Config` / `Lfm3ForCausalLM` implementation
from `models/LFM3-Omni-2B/modeling_lfm3.py`:
  1. Bit-for-bit `T = 1` parity with stock LFM3 (both 0-LoRA and Per-Pass LoRA).
  2. Strict `(layer_idx, loop_step)` virtual cache isolation for `ShortConv`
     (`conv_L_cache = 7`) and GQA KV caches via prefill-vs-decode equivalence at T=2, 3.
  3. All 4 bridge architectures (`gated`, `open_channel`, `loop_res`, `ungated`):
     forward/backward gradient flow, frozen base weights, and telemetry stats.
  4. Adapter save/load round-trip parity & `LoopCD-Hidden` behavior.
  5. Parameter count / MB footprint audit at full `hidden_size=2048`.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models" / "LFM3-Omni-2B"
SRC_DIR = ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lfm3_loop import (
    LoopConfig,
    LoopedHybridCache,
    attach_loop_adapter,
    load_loop_adapter,
    save_loop_adapter,
)


def _load_real_lfm3_classes():
    """Dynamically load LiquidAI's actual Lfm3Config and Lfm3ForCausalLM from local model dir."""
    pkg_name = "local_lfm3_pkg"
    if pkg_name not in sys.modules:
        pkg = importlib.util.module_from_spec(
            importlib.util.spec_from_loader(pkg_name, loader=None)
        )
        pkg.__path__ = [str(MODEL_DIR)]
        sys.modules[pkg_name] = pkg

    def _load_sub(name: str, filename: str):
        full = f"{pkg_name}.{name}"
        if full in sys.modules:
            return sys.modules[full]
        spec = importlib.util.spec_from_file_location(full, MODEL_DIR / filename)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
        return mod

    cfg_mod = _load_sub("configuration_lfm3", "configuration_lfm3.py")
    _load_sub("lfm3_conv", "lfm3_conv.py")
    mdl_mod = _load_sub("modeling_lfm3", "modeling_lfm3.py")
    return cfg_mod.Lfm3Config, mdl_mod.Lfm3ForCausalLM


def _make_tiny_lfm3(seed: int = 42):
    """Build a fast 8-layer tri-hybrid LFM3 with exact LFM3 layer types & conv_L_cache=7."""
    torch.manual_seed(seed)
    Lfm3Config, Lfm3ForCausalLM = _load_real_lfm3_classes()
    cfg = Lfm3Config(
        vocab_size=256,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        conv_L_cache=7,
        conv_bias=False,
        sliding_window=32,
        use_sandwich_norm=True,
        use_cache=True,
        layer_types=[
            "conv",
            "full_attention",
            "conv",
            "sliding_attention",
            "conv",
            "full_attention",
            "conv",
            "conv",
        ],
    )
    model = Lfm3ForCausalLM(cfg).eval()
    return model


@pytest.mark.parametrize("use_lora", [False, True])
def test_t1_bit_for_bit_parity(use_lora: bool):
    """T=1 with LoopAdapter attached must match stock Lfm3ForCausalLM bit-for-bit."""
    model = _make_tiny_lfm3(seed=123)
    input_ids = torch.randint(0, 256, (2, 10))

    with torch.no_grad():
        stock_out = model(input_ids=input_ids, use_cache=False).logits.clone()
        stock_cached = model(input_ids=input_ids, use_cache=True).logits.clone()

    loop_cfg = LoopConfig(
        loop_start=2,
        loop_end=6,
        default_loops=1,
        max_loops=3,
        bridge_type="gated",
        bridge_bottleneck=32,
        use_lora=use_lora,
        lora_rank=4,
    )
    wrapper = attach_loop_adapter(model, loop_cfg)
    wrapper.set_num_loops(1)

    with torch.no_grad():
        loop_out = model(input_ids=input_ids, use_cache=False).logits
        loop_cached = model(input_ids=input_ids, use_cache=True).logits

    assert torch.equal(stock_out, loop_out), f"T=1 mismatch (no cache, use_lora={use_lora})"
    assert torch.equal(stock_cached, loop_cached), f"T=1 mismatch (with cache, use_lora={use_lora})"


@pytest.mark.parametrize("num_loops", [2, 3])
@pytest.mark.parametrize("bridge_type", ["gated", "glm_damp", "open_channel", "loop_res", "ungated"])
def test_virtual_cache_isolation_prefill_vs_decode(num_loops: int, bridge_type: str):
    """Full-sequence forward at T=2,3 must match prefill + step-by-step cached decode.

    This directly verifies that neither `Lfm3ShortConv` (`conv_L_cache=7`) rolling
    states nor GQA KV caches bleed across loop passes `t = 0 .. T-1`.
    """
    model = _make_tiny_lfm3(seed=7)
    loop_cfg = LoopConfig(
        loop_start=2,
        loop_end=6,
        default_loops=num_loops,
        max_loops=4,
        bridge_type=bridge_type,
        bridge_bottleneck=32,
        use_lora=False,
    )
    wrapper = attach_loop_adapter(model, loop_cfg)
    # Give bridge non-zero random weights so every pass genuinely diverges
    torch.manual_seed(99)
    for p in wrapper.loop_bridge.parameters():
        p.data.normal_(0.0, 0.05)

    input_ids = torch.randint(0, 256, (1, 6))

    with torch.no_grad():
        # Reference pass-0-only (T=1) cache states
        wrapper.set_num_loops(1)
        t1_out = model(input_ids=input_ids[:, :5], use_cache=True)
        t1_cache = t1_out.past_key_values

        # Full 6-token forward at T=num_loops (no cache)
        wrapper.set_num_loops(num_loops)
        full_logits = model(input_ids=input_ids, use_cache=False).logits

        # Prefill 5 tokens + 1 cached decode step with LoopedHybridCache
        cache = LoopedHybridCache(config=model.config, max_loops=4)
        out_prefill = model(input_ids=input_ids[:, :5], past_key_values=cache, use_cache=True)
        past = out_prefill.past_key_values
        assert isinstance(past, LoopedHybridCache)
        assert past.num_active_passes == num_loops

        # 1. Mathematical proof of zero bleed into pass 0: pass-0 conv & KV states equal T=1 stock states!
        for l_idx in range(loop_cfg.loop_start, loop_cfg.loop_end):
            lt = model.config.layer_types[l_idx]
            if lt == "conv":
                s0 = past.for_pass(0).layers[l_idx].conv_states[0]
                s_ref = t1_cache.layers[l_idx].conv_states[0]
                assert torch.equal(s0, s_ref), f"Pass 0 conv state corrupted at layer {l_idx}"
                for p_step in range(1, num_loops):
                    sp = past.for_pass(p_step).layers[l_idx].conv_states[0]
                    assert sp is not s0
                    assert not torch.equal(sp, s0), f"Pass {p_step} conv state identical to pass 0 at layer {l_idx}"
            else:
                k0 = past.for_pass(0).layers[l_idx].keys
                k_ref = t1_cache.layers[l_idx].keys
                assert torch.equal(k0, k_ref), f"Pass 0 KV keys corrupted at layer {l_idx}"
                for p_step in range(1, num_loops):
                    kp = past.for_pass(p_step).layers[l_idx].keys
                    assert kp is not k0
                    assert not torch.equal(kp, k0), f"Pass {p_step} KV keys identical to pass 0 at layer {l_idx}"

        # 2. Prefill + cached decode step matches full-sequence forward within strict float tolerance
        out_step = model(input_ids=input_ids[:, 5:6], past_key_values=past, use_cache=True)
        dec_logits = torch.cat([out_prefill.logits, out_step.logits], dim=1)

    max_diff = (full_logits - dec_logits).abs().max().item()
    assert max_diff < 1e-4, f"Cache bleed detected (T={num_loops}, bridge={bridge_type}): max_diff={max_diff}"


@pytest.mark.parametrize("bridge_type", ["gated", "glm_damp", "open_channel", "loop_res", "ungated"])
@pytest.mark.parametrize("use_lora", [False, True])
def test_bridges_gradients_frozen_base_and_telemetry(bridge_type: str, use_lora: bool):
    """All 4 bridges (+ optional per-pass LoRA) must train with frozen base weights & valid telemetry."""
    model = _make_tiny_lfm3(seed=11).train()
    loop_cfg = LoopConfig(
        loop_start=2,
        loop_end=6,
        default_loops=3,
        max_loops=3,
        bridge_type=bridge_type,
        bridge_bottleneck=32,
        use_lora=use_lora,
        lora_rank=4,
        freeze_base=True,
    )
    wrapper = attach_loop_adapter(model, loop_cfg)

    # Verify base backbone weights are frozen
    for name, p in wrapper.base_model.named_parameters():
        if "lora_" in name:
            assert p.requires_grad, f"LoRA param {name} should be trainable"
        else:
            assert not p.requires_grad, f"Base param {name} should be frozen!"

    input_ids = torch.randint(0, 256, (2, 6))
    labels = input_ids.clone()
    out = model(input_ids=input_ids, labels=labels, use_cache=False)
    loss = out.loss
    assert torch.isfinite(loss)
    loss.backward()

    # Check gradients flow to adapter parameters
    adapter_grads = [p.grad for p in wrapper.loop_bridge.parameters() if p.grad is not None]
    assert len(adapter_grads) > 0, f"No gradients reached loop_bridge ({bridge_type})"
    assert all(torch.isfinite(g).all() for g in adapter_grads)
    assert any(g.abs().sum().item() > 0 for g in adapter_grads), f"All-zero grads for {bridge_type}"

    # Verify telemetry populated cleanly for T=3 (2 extra passes)
    tel = wrapper.last_telemetry
    assert tel is not None and tel.num_loops == 3
    assert len(tel.pass_delta_norms) == 2
    assert len(tel.pass_rel_deltas) == 2
    if bridge_type in ("gated", "glm_damp"):
        assert len(tel.gate_means) == 2
        assert len(tel.gate_stds) == 2
        assert len(tel.gate_open_fracs) == 2
        assert all(0.0 <= g <= 1.0 for g in tel.gate_means)
        assert all(s >= 0.0 for s in tel.gate_stds)
        assert all(0.0 <= f <= 1.0 for f in tel.gate_open_fracs)
    if bridge_type == "loop_res":
        assert len(tel.depth_attn_entropies) == 2
        assert all(e >= 0.0 for e in tel.depth_attn_entropies)


def test_adapter_save_load_roundtrip_and_loopcd(tmp_path: Path):
    """Saved adapter weights must reload bit-for-bit identically, and LoopCD-Hidden must run cleanly."""
    model_a = _make_tiny_lfm3(seed=55)
    model_b = _make_tiny_lfm3(seed=55)

    loop_cfg = LoopConfig(
        loop_start=2,
        loop_end=6,
        default_loops=2,
        max_loops=3,
        bridge_type="loop_res",
        bridge_bottleneck=32,
        use_lora=True,
        lora_rank=4,
    )
    wrapper_a = attach_loop_adapter(model_a, loop_cfg)
    torch.manual_seed(77)
    for p in wrapper_a.loop_bridge.parameters():
        p.data.normal_(0.0, 0.05)
    for m in wrapper_a.lora_manager.wrapped:
        for b in m.lora_B:
            b.data.normal_(0.0, 0.02)

    save_dir = tmp_path / "adapter_ckpt"
    save_loop_adapter(wrapper_a, save_dir)
    wrapper_b = load_loop_adapter(model_b, save_dir)

    input_ids = torch.randint(0, 256, (1, 7))
    with torch.no_grad():
        logits_a = model_a(input_ids=input_ids, use_cache=False).logits
        logits_b = model_b(input_ids=input_ids, use_cache=False).logits
    assert torch.equal(logits_a, logits_b), "Reloaded adapter outputs diverged from saved model!"

    # Verify LoopCD-Hidden changes output relative to loopcd_mode="none"
    wrapper_b.loop_cfg.loopcd_mode = "hidden"
    wrapper_b.loop_cfg.loopcd_alpha = 0.3
    with torch.no_grad():
        logits_cd = model_b(input_ids=input_ids, use_cache=False).logits
    assert not torch.equal(logits_b, logits_cd)
    assert torch.isfinite(logits_cd).all()


def test_full_scale_2048_adapter_footprint():
    """Verify full LFM3-Omni-2B (hidden_size=2048) 0-LoRA bridge stays lightweight (~4-6 MB BF16)."""
    from lfm3_loop.adapters import build_loop_bridge

    for btype in ("gated", "glm_damp", "open_channel", "loop_res", "ungated"):
        cfg = LoopConfig(bridge_type=btype, bridge_bottleneck=512, max_loops=4)
        bridge = build_loop_bridge(hidden_size=2048, loop_cfg=cfg)
        n_params = sum(p.numel() for p in bridge.parameters())
        mb_bf16 = (n_params * 2) / (1024 * 1024)
        assert mb_bf16 < 10.0, f"{btype} bridge unexpectedly large: {mb_bf16:.2f} MB"


def test_glm_damp_smooth_start_and_roundtrip(tmp_path: Path):
    """Verify glm_damp T=1 parity, smooth sigmoid(-2.0) damping at T=2, and save/load round-trip."""
    import math

    expected_beta = 1.0 / (1.0 + math.exp(2.0))  # sigmoid(-2.0)
    torch.manual_seed(21)
    input_ids = torch.randint(0, 256, (2, 8))

    # 1. T=1 bit-for-bit parity with glm_damp
    model_damp = _make_tiny_lfm3(seed=21)
    with torch.no_grad():
        stock_logits = model_damp(input_ids=input_ids, use_cache=False).logits.clone()

    damp_cfg = LoopConfig(
        loop_start=2,
        loop_end=6,
        default_loops=2,
        max_loops=3,
        bridge_type="glm_damp",
        bridge_bottleneck=32,
        damp_init_bias=-2.0,
        use_lora=False,
    )
    wrapper_damp = attach_loop_adapter(model_damp, damp_cfg)
    wrapper_damp.set_num_loops(1)
    with torch.no_grad():
        t1_logits = model_damp(input_ids=input_ids, use_cache=False).logits
    assert torch.equal(stock_logits, t1_logits), "glm_damp T=1 parity mismatch!"

    # 2. Smooth start at T=2 vs identically seeded ungated baseline
    model_ungated = _make_tiny_lfm3(seed=21)
    ungated_cfg = LoopConfig(
        loop_start=2,
        loop_end=6,
        default_loops=2,
        max_loops=3,
        bridge_type="ungated",
        use_lora=False,
    )
    wrapper_ungated = attach_loop_adapter(model_ungated, ungated_cfg)

    wrapper_damp.set_num_loops(2)
    wrapper_ungated.set_num_loops(2)
    with torch.no_grad():
        _ = model_damp(input_ids=input_ids, use_cache=False)
        _ = model_ungated(input_ids=input_ids, use_cache=False)

    tel_damp = wrapper_damp.last_telemetry
    tel_ungated = wrapper_ungated.last_telemetry
    assert tel_damp is not None and tel_ungated is not None
    assert tel_damp.gate_means[0] == pytest.approx(expected_beta, rel=1e-4)
    assert tel_damp.gate_open_fracs[0] == 0.0
    ratio = tel_damp.pass_rel_deltas[0] / tel_ungated.pass_rel_deltas[0]
    assert ratio == pytest.approx(expected_beta, rel=1e-3)

    # 3. Save/load round-trip parity
    torch.manual_seed(77)
    for p in wrapper_damp.loop_bridge.parameters():
        p.data.normal_(0.0, 0.05)

    save_dir = tmp_path / "glm_damp_ckpt"
    save_loop_adapter(wrapper_damp, save_dir)

    model_reloaded = _make_tiny_lfm3(seed=21)
    wrapper_reloaded = load_loop_adapter(model_reloaded, save_dir)
    wrapper_reloaded.set_num_loops(2)
    with torch.no_grad():
        logits_a = model_damp(input_ids=input_ids, use_cache=False).logits
        logits_b = model_reloaded(input_ids=input_ids, use_cache=False).logits
    assert torch.equal(logits_a, logits_b), "glm_damp save/load round-trip diverged!"

"""Unit tests for fast_batched_generate, hybrid conv+KV cache compaction, and eval telemetry gating."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
_MODEL_DIR = _REPO_ROOT / "models" / "LFM3-Omni-2B"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from lfm3_loop import (  # noqa: E402
    LoopConfig,
    LoopedHybridCache,
    attach_loop_adapter,
    fast_batched_generate,
    select_cache_batch_indices,
)


def _load_real_lfm3_classes():
    pkg_name = "local_lfm3_pkg"
    if pkg_name not in sys.modules:
        pkg = importlib.util.module_from_spec(
            importlib.util.spec_from_loader(pkg_name, loader=None)
        )
        pkg.__path__ = [str(_MODEL_DIR)]
        sys.modules[pkg_name] = pkg

    def _load_sub(name: str, filename: str):
        full = f"{pkg_name}.{name}"
        if full in sys.modules:
            return sys.modules[full]
        spec = importlib.util.spec_from_file_location(full, _MODEL_DIR / filename)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[full] = mod
        spec.loader.exec_module(mod)
        return mod

    cfg_mod = _load_sub("configuration_lfm3", "configuration_lfm3.py")
    _load_sub("lfm3_conv", "lfm3_conv.py")
    mdl_mod = _load_sub("modeling_lfm3", "modeling_lfm3.py")
    return cfg_mod.Lfm3Config, mdl_mod.Lfm3ForCausalLM


Lfm3Config, Lfm3ForCausalLM = _load_real_lfm3_classes()


def _make_tiny_lfm3(seed: int = 123) -> Lfm3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Lfm3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        conv_L_cache=7,
        sliding_window=16,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        layer_types=[
            "conv",
            "full_attention",
            "sliding_attention",
            "conv",
            "full_attention",
            "conv",
            "sliding_attention",
            "conv",
        ],
    )
    return Lfm3ForCausalLM(cfg)


def _left_pad_batch(seqs: list[list[int]], pad_id: int = 0) -> dict[str, torch.Tensor]:
    max_len = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), max_len), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, max_len - len(s) :] = torch.tensor(s, dtype=torch.long)
        mask[i, max_len - len(s) :] = 1
    return {"input_ids": ids, "attention_mask": mask}


@pytest.mark.parametrize("num_loops", [1, 2, 3])
def test_fast_batched_generate_matches_single_row_parity(num_loops: int) -> None:
    """Batched left-padded generation with mid-decode row compaction must match B=1 bit-for-bit."""
    model = _make_tiny_lfm3(seed=42)
    loop_cfg = LoopConfig(
        loop_start=2,
        loop_end=6,
        default_loops=num_loops,
        max_loops=3,
        bridge_type="glm_damp",
        use_lora=False,
    )
    wrapper = attach_loop_adapter(model, loop_cfg)
    # Give bridge non-zero weights so T=2 and T=3 actually diverge from T=1
    torch.manual_seed(99)
    for p in wrapper.loop_bridge.parameters():
        p.data.normal_(0.0, 0.05)
    wrapper.set_num_loops(num_loops)
    model.eval()

    # 4 prompts with different lengths AND different max_new_tokens to force multiple compactions
    prompts = [
        [1, 10, 20, 30],
        [1, 11, 21, 31, 41, 51, 61],
        [1, 12, 22],
        [1, 13, 23, 33, 43, 53],
    ]
    row_caps = [3, 9, 5, 7]

    # Reference: B=1 sequential runs
    ref_results = []
    for p, cap in zip(prompts, row_caps):
        inp = _left_pad_batch([p])
        res = fast_batched_generate(model, inp, max_new_tokens=cap, temperature=0.0)[0]
        ref_results.append(res)

    # Batched: B=4 with heterogeneous left padding and heterogeneous caps (compaction at steps 3, 5, 7)
    batched_inp = _left_pad_batch(prompts)
    batched_results = fast_batched_generate(model, batched_inp, max_new_tokens=row_caps, temperature=0.0)

    assert len(batched_results) == len(ref_results)
    for i, (b_res, r_res) in enumerate(zip(batched_results, ref_results)):
        assert b_res.prompt_tokens == r_res.prompt_tokens, f"Row {i} prompt_tokens mismatch"
        assert b_res.token_ids == r_res.token_ids, (
            f"T={num_loops} row {i} mismatch: batched={b_res.token_ids} vs single={r_res.token_ids}"
        )
        assert b_res.finish_reason == r_res.finish_reason


def test_select_cache_batch_indices_compacts_conv_and_kv() -> None:
    """select_cache_batch_indices must compact both LinearAttentionLayer conv_states and KV caches."""
    model = _make_tiny_lfm3(seed=7)
    loop_cfg = LoopConfig(loop_start=2, loop_end=6, default_loops=3, max_loops=3, bridge_type="gated")
    wrapper = attach_loop_adapter(model, loop_cfg)
    wrapper.set_num_loops(3)
    model.eval()

    inp = _left_pad_batch([[1, 5, 6, 7], [1, 8, 9, 10], [1, 11, 12, 13]])
    cache = LoopedHybridCache(config=model.config, max_loops=3)
    with torch.inference_mode():
        _ = model.model(
            input_ids=inp["input_ids"],
            attention_mask=inp["attention_mask"],
            past_key_values=cache,
            use_cache=True,
        )

    keep = torch.tensor([0, 2], dtype=torch.long)
    select_cache_batch_indices(cache, keep)

    # Verify both base_cache and loop_caches[1], loop_caches[2] have batch dim == 2
    for sub_cache in [cache.base_cache, *cache.loop_caches.values()]:
        for layer in sub_cache.layers:
            if hasattr(layer, "keys") and layer.keys is not None:
                assert layer.keys.shape[0] == 2
                assert layer.values.shape[0] == 2
            conv_states = getattr(layer, "conv_states", None)
            if conv_states is not None:
                vals = conv_states.values() if isinstance(conv_states, dict) else conv_states
                for st in vals:
                    if isinstance(st, torch.Tensor):
                        assert st.shape[0] == 2
                        assert st.is_contiguous()


def test_eval_mode_disables_telemetry_by_default() -> None:
    """In eval() mode, telemetry is skipped unless return_telemetry=True (zero per-token CUDA syncs)."""
    model = _make_tiny_lfm3(seed=11)
    loop_cfg = LoopConfig(loop_start=2, loop_end=6, default_loops=2, max_loops=3, bridge_type="glm_damp")
    wrapper = attach_loop_adapter(model, loop_cfg)
    wrapper.set_num_loops(2)
    model.eval()
    wrapper.last_telemetry = None

    inp = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    with torch.inference_mode():
        _ = model(input_ids=inp, use_cache=False)
    assert wrapper.last_telemetry is None

    # Explicit opt-in still works in eval() mode
    with torch.inference_mode():
        _ = model.model(input_ids=inp, use_cache=False, return_telemetry=True)
    assert wrapper.last_telemetry is not None
    assert len(wrapper.last_telemetry.pass_delta_norms) == 1


def test_run_benchmark_batched_resumable_and_length_sorted(tmp_path: Path) -> None:
    """Verify run_benchmark_batched sorts by length, batches cleanly, writes JSONL, and resumes."""
    evals_dir = _REPO_ROOT / "evals"
    if str(evals_dir) not in sys.path:
        sys.path.insert(0, str(evals_dir))
    import run_benchmarks as rb

    seen_batches: list[list[str]] = []

    class _FakeEngine:
        def prepare_request(self, messages, tools=None, max_tokens=1024, temperature=0.0):
            return {"prompt": messages[-1]["content"], "max_tokens": max_tokens}

        def generate_batch_prepared(self, batch):
            seen_batches.append([b["prompt"] for b in batch])
            return [
                {
                    "content": f"\\boxed{{{len(b['prompt'])}}}",
                    "reasoning": "",
                    "tool_calls": [],
                    "finish_reason": "stop",
                    "truncated": False,
                    "prompt_tokens": len(b["prompt"]),
                    "completion_tokens": 5,
                    "latency_sec": 0.01,
                }
                for b in batch
            ]

    items = [
        ("id_long", {"q": "aaaaaaaaaa"}),
        ("id_short", {"q": "a"}),
        ("id_med", {"q": "aaaaa"}),
        ("id_med2", {"q": "aaaaaa"}),
    ]

    def _prompt_fn(iid, row):
        return [{"role": "user", "content": row["q"]}], None, 64

    def _score_fn(iid, row, res):
        ok = res["content"] == f"\\boxed{{{len(row['q'])}}}"
        return {"id": iid, "score": 1.0 if ok else 0.0, "correct": ok, **res}

    summary = rb.run_benchmark_batched(
        name="synthetic_math",
        metric_name="exact_match",
        modality="text",
        items=items,
        prompt_fn=_prompt_fn,
        score_fn=_score_fn,
        sort_key_fn=lambda _, r: len(r["q"]),
        engine=_FakeEngine(),
        run_dir=tmp_path,
        limit=0,
        batch_size=2,
        prefetch_workers=2,
    )
    assert summary["n"] == 4
    assert summary["score"] == 1.0
    # Verify length-sorted batching: shortest 2 together, longest 2 together
    assert seen_batches == [["a", "aaaaa"], ["aaaaaa", "aaaaaaaaaa"]]

    # Resuming should skip all 4 already-done IDs
    seen_batches.clear()
    summary2 = rb.run_benchmark_batched(
        name="synthetic_math",
        metric_name="exact_match",
        modality="text",
        items=items,
        prompt_fn=_prompt_fn,
        score_fn=_score_fn,
        sort_key_fn=lambda _, r: len(r["q"]),
        engine=_FakeEngine(),
        run_dir=tmp_path,
        limit=0,
        batch_size=2,
        prefetch_workers=2,
    )
    assert seen_batches == []
    assert summary2["n"] == 4
    assert summary2["score"] == 1.0


"""High-throughput vectorized batched text generation for LFM3 / LFM3-Omni (+ Looped Adapters).

Replaces the per-row Python `lm_head` loop in `Lfm3OmniForConditionalGeneration.generate()` with:
  1. Single batched left-padded prefill (supporting text, variable-res vision, and audio inputs).
  2. Single batched `lm_head` GEMM + vectorized suppression + argmax/sampling per decode step.
  3. Dynamic active-row compaction via `select_cache_batch_indices` so finished rows exit
     immediately without wasting compute waiting for longer generations in the same batch.
  4. Zero per-token telemetry GPU-CPU sync stalls (paired with eval-mode telemetry gating).
  5. Automatic OOM backoff helper (`generate_batch_with_oom_backoff`) for safe high-batch serving.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from .cache import LoopedHybridCache, select_cache_batch_indices


@dataclass
class FastGenerateResult:
    """Per-item generation output from `fast_batched_generate`."""

    token_ids: List[int]
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str  # "stop" | "length"


def _get_backbone_and_lm(model: nn.Module) -> Tuple[nn.Module, nn.Module, Any]:
    """Return `(prefill_model, decode_language_model, text_config)` for Lfm3Omni or Lfm3ForCausalLM."""
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        # Lfm3OmniForConditionalGeneration
        prefill_model = model.model
        decode_lm = model.model.language_model
        text_cfg = getattr(model.config, "text_config", model.config)
        return prefill_model, decode_lm, text_cfg
    if hasattr(model, "model"):
        # Lfm3ForCausalLM
        prefill_model = model.model
        decode_lm = model.model
        text_cfg = getattr(model.config, "text_config", model.config)
        return prefill_model, decode_lm, text_cfg
    raise TypeError(f"Unsupported model type for fast_batched_generate: {type(model).__name__}")


def _collect_eos_and_suppress_ids(model: nn.Module, text_cfg: Any) -> Tuple[set[int], List[int]]:
    """Collect text EOS token IDs and multimodal placeholder/mode token IDs to suppress."""
    eos_set: set[int] = set()
    for candidate in (
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
        getattr(text_cfg, "eos_token_id", None),
        getattr(model.config, "text_end_token_id", None),
    ):
        if candidate is None:
            continue
        if isinstance(candidate, (list, tuple, set)):
            eos_set.update(int(x) for x in candidate if x is not None)
        else:
            eos_set.add(int(candidate))

    suppress: List[int] = []
    placeholder_ids = getattr(model, "_placeholder_token_ids", None)
    if placeholder_ids:
        suppress.extend(int(x) for x in placeholder_ids if x is not None)
    for attr in ("mixed_start_token_id", "audio_start_token_id"):
        tid = getattr(model.config, attr, None)
        if tid is not None:
            suppress.append(int(tid))
    # Deduplicate while preserving order
    suppress = list(dict.fromkeys(suppress))
    return eos_set, suppress


def _is_looped_active(decode_lm: nn.Module) -> Tuple[bool, int]:
    """Return `(uses_loop_cache, max_loops)` for a possibly wrapped `language_model`."""
    num_loops = getattr(decode_lm, "num_loops", 1)
    loop_cfg = getattr(decode_lm, "loop_cfg", None)
    if loop_cfg is not None and int(num_loops) > 1:
        return True, int(loop_cfg.max_loops)
    return False, 1


@torch.inference_mode()
def fast_batched_generate(
    model: nn.Module,
    inputs: dict[str, Any],
    max_new_tokens: int | Sequence[int] = 1024,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
) -> List[FastGenerateResult]:
    """Run vectorized, active-row-compacted batched text generation on LFM3 / LFM3-Omni.

    Args:
        model: `Lfm3OmniForConditionalGeneration` or `Lfm3ForCausalLM` (with or without loop adapter).
        inputs: Dict produced by `processor(..., padding=True, return_tensors="pt")` with
            **left-padded** `input_ids` and `attention_mask`, plus optional `pixel_values`,
            `image_grid_thw`, `input_features`, `feature_attention_mask`.
        max_new_tokens: Scalar max tokens for all rows, or per-row sequence of length `B`.
        temperature: `0.0` for deterministic greedy decoding; `> 0.0` for sampling.
        top_p: Optional nucleus sampling threshold (only used when `temperature > 0`).
        top_k: Optional top-k sampling threshold (only used when `temperature > 0`).

    Returns:
        List of `FastGenerateResult` in the exact input batch order `0..B-1`.
    """
    input_ids: torch.Tensor = inputs["input_ids"]
    batch_size, prompt_len = input_ids.shape
    device = input_ids.device

    attention_mask = inputs.get("attention_mask")
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids, dtype=torch.long)

    # Exact per-row unpadded prompt token counts
    prompt_lens = attention_mask.sum(dim=-1).tolist()

    if isinstance(max_new_tokens, int):
        row_max_tokens = [max(1, int(max_new_tokens))] * batch_size
    else:
        row_max_tokens = [max(1, int(m)) for m in max_new_tokens]
        if len(row_max_tokens) != batch_size:
            raise ValueError(f"max_new_tokens length {len(row_max_tokens)} != batch_size {batch_size}")
    global_max_tokens = max(row_max_tokens)

    prefill_model, decode_lm, text_cfg = _get_backbone_and_lm(model)
    eos_set, suppress_ids = _collect_eos_and_suppress_ids(model, text_cfg)
    lm_head = model.lm_head

    # Build fresh cache (LoopedHybridCache if T > 1, else standard DynamicCache)
    uses_loop_cache, max_loops = _is_looped_active(decode_lm)
    if uses_loop_cache:
        cache: Any = LoopedHybridCache(config=text_cfg, max_loops=max_loops)
    else:
        cache = DynamicCache(config=text_cfg)

    # Left-padded position_ids: [0, 0, ..., 0, 1, 2, ...]
    position_ids = attention_mask.long().cumsum(-1).sub(1).clamp_min(0)

    # Forward all multimodal kwargs (pixel_values, image_grid_thw, input_features, etc.) for prefill
    prefill_kwargs = {
        k: v
        for k, v in inputs.items()
        if k not in ("input_ids", "attention_mask", "position_ids", "past_key_values", "use_cache")
    }

    outputs = prefill_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        past_key_values=cache,
        use_cache=True,
        **prefill_kwargs,
    )
    hidden = outputs.last_hidden_state[:, -1]  # (B, hidden_size)
    cache = outputs.past_key_values

    # Pre-allocate full attention mask buffer (B, prompt_len + global_max_tokens) to avoid per-step torch.cat
    full_attn_mask = attention_mask.new_ones((batch_size, prompt_len + global_max_tokens))
    full_attn_mask[:, :prompt_len] = attention_mask
    # Track last valid position_id per active row: shape (B_active, 1)
    cur_pos_ids = position_ids[:, -1:].contiguous()

    suppress_t: Optional[torch.Tensor] = (
        torch.tensor(suppress_ids, dtype=torch.long, device=device) if suppress_ids else None
    )

    orig_indices: List[int] = list(range(batch_size))
    generated_tokens: List[List[int]] = [[] for _ in range(batch_size)]
    finish_reasons: List[str] = ["length"] * batch_size

    for step in range(global_max_tokens):
        # 1. Single batched lm_head GEMM over all active rows
        logits = lm_head(hidden)  # (B_active, vocab_size)
        if suppress_t is not None:
            logits.index_fill_(1, suppress_t, float("-inf"))

        if temperature <= 0.0:
            next_tokens = logits.argmax(dim=-1)
        else:
            scaled = logits.float() / float(temperature)
            if top_k > 0 and top_k < scaled.shape[-1]:
                topk_vals, _ = torch.topk(scaled, top_k, dim=-1)
                scaled = scaled.masked_fill(scaled < topk_vals[:, -1:], float("-inf"))
            if 0.0 < top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                remove = cum_probs > top_p
                remove[:, 1:] = remove[:, :-1].clone()
                remove[:, 0] = False
                sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                scaled = torch.empty_like(scaled).scatter_(1, sorted_idx, sorted_logits)
            probs = F.softmax(scaled, dim=-1)
            next_tokens = torch.multinomial(probs, num_samples=1).squeeze(-1)

        # 2. Single lightweight D2H transfer of B_active token IDs
        tok_list = next_tokens.tolist()
        keep_positions: List[int] = []
        any_finished = False

        for slot, tok_id in enumerate(tok_list):
            oid = orig_indices[slot]
            generated_tokens[oid].append(tok_id)
            hit_eos = tok_id in eos_set
            hit_cap = (step + 1) >= row_max_tokens[oid]
            if hit_eos:
                finish_reasons[oid] = "stop"
                any_finished = True
            elif hit_cap:
                finish_reasons[oid] = "length"
                any_finished = True
            else:
                keep_positions.append(slot)

        # 3. Stop immediately if all rows finished (skip unused decode forward)
        if not keep_positions or step == global_max_tokens - 1:
            break

        # 4. Compact active batch whenever >=1 row finished so short answers exit immediately
        if any_finished:
            keep_t = torch.tensor(keep_positions, dtype=torch.long, device=device)
            select_cache_batch_indices(cache, keep_t)
            full_attn_mask = full_attn_mask.index_select(0, keep_t)
            cur_pos_ids = cur_pos_ids.index_select(0, keep_t)
            next_tokens = next_tokens.index_select(0, keep_t)
            orig_indices = [orig_indices[i] for i in keep_positions]

        # 5. Single-token batched decode step directly on language_model (bypasses multimodal checks)
        cur_pos_ids = cur_pos_ids + 1
        step_attn_mask = full_attn_mask[:, : prompt_len + step + 1]
        outputs = decode_lm(
            input_ids=next_tokens.unsqueeze(1),
            attention_mask=step_attn_mask,
            position_ids=cur_pos_ids,
            past_key_values=cache,
            use_cache=True,
        )
        hidden = outputs.last_hidden_state[:, -1]
        cache = outputs.past_key_values

    return [
        FastGenerateResult(
            token_ids=generated_tokens[i],
            prompt_tokens=int(prompt_lens[i]),
            completion_tokens=len(generated_tokens[i]),
            finish_reason=finish_reasons[i],
        )
        for i in range(batch_size)
    ]


def configure_fast_cuda_backend() -> None:
    """Enable TF32 / high-precision matmul on Ampere/Ada/Hopper GPUs for faster BF16/FP32 ops."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass


def check_lfm3_triton_conv_available(model: nn.Module) -> bool:
    """Diagnostic check: verify whether LFM3's native Triton width-7 conv kernel will activate."""
    try:
        _, decode_lm, _ = _get_backbone_and_lm(model)
        base = getattr(decode_lm, "base_model", decode_lm)
        mod_name = base.__class__.__module__
        import sys

        mod = sys.modules.get(mod_name)
        fn = getattr(mod, "can_use_lfm3_conv", None)
        if fn is None:
            return False
        ref_param = next(base.parameters())
        if not ref_param.is_cuda:
            return False
        dummy_x = torch.empty((1, 1, 1), device=ref_param.device, dtype=ref_param.dtype)
        dummy_w = torch.empty((1, 7), device=ref_param.device, dtype=ref_param.dtype)
        with torch.inference_mode():
            return bool(fn(dummy_x, dummy_w))
    except Exception:
        return False


def run_with_oom_backoff(
    items: Sequence[Any],
    run_batch_fn: Callable[[Sequence[Any]], List[Any]],
) -> List[Any]:
    """Run `run_batch_fn(items)`, recursively splitting in half on CUDA OOM until `len == 1`."""
    try:
        return run_batch_fn(items)
    except torch.cuda.OutOfMemoryError:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if len(items) <= 1:
            raise
        mid = len(items) // 2
        return run_with_oom_backoff(items[:mid], run_batch_fn) + run_with_oom_backoff(
            items[mid:], run_batch_fn
        )

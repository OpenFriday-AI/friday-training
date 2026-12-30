"""Recurrent-depth loop wrapper for LiquidAI LFM3 and LFM3-Omni backbones.

Wraps `Lfm3Model` directly (whether standalone, inside `Lfm3ForCausalLM`, or
inside `Lfm3OmniForConditionalGeneration.model.language_model`) with:
  - Prelude (`L0..loop_start-1`) -> Looped Core (`L[loop_start..loop_end-1] x T`) -> Coda (`L[loop_end..L23]`)
  - Strict `(layer_idx, loop_step)` virtual cache isolation via `LoopedHybridCache`
  - Bit-for-bit `T = 1` identity with stock LFM3 / LFM3-Omni
  - Optional training-free `LoopCD-Hidden` contrastive sharpening
  - Lightweight adapter-only checkpoint save/load (~5-15 MB safetensors/pt)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from transformers.cache_utils import Cache
from transformers.modeling_outputs import BaseModelOutputWithPast

from .adapters import LoopBridgeBase, PerPassLoRAManager, RecurrenceTelemetry, build_loop_bridge
from .cache import LoopedHybridCache
from .config import LoopConfig


class Lfm3LoopedModelWrapper(nn.Module):
    """Drop-in recurrent-depth replacement for `Lfm3Model` (`language_model`).

    Preserves all stock `Lfm3Model` attributes (`config`, `embed_tokens`, `layers`,
    `rotary_emb`, `embedding_norm`) and forward signature so both `Lfm3ForCausalLM`
    and `Lfm3OmniForConditionalGeneration` (including vision & audio towers) work
    without modification.
    """

    def __init__(self, base_model: nn.Module, loop_cfg: LoopConfig) -> None:
        super().__init__()
        self.base_model = base_model
        self.config = base_model.config
        self.loop_cfg = loop_cfg
        loop_cfg.validate(self.config.num_hidden_layers)

        # Active inference/training loop depth (can be overridden per forward call)
        self.num_loops: int = loop_cfg.default_loops

        # Freeze base backbone if requested
        if loop_cfg.freeze_base:
            for p in self.base_model.parameters():
                p.requires_grad = False

        # Build bridge adapter on same device/dtype as base backbone
        ref_param = next(self.base_model.parameters())
        norm_eps = getattr(self.config, "norm_eps", 1e-5)
        self.loop_bridge: LoopBridgeBase = build_loop_bridge(
            hidden_size=self.config.hidden_size,
            loop_cfg=loop_cfg,
            norm_eps=norm_eps,
        ).to(device=ref_param.device, dtype=ref_param.dtype)

        # Optional per-pass LoRA (no-op when use_lora=False -> 0-LoRA pure recurrence)
        self.lora_manager = PerPassLoRAManager(self.base_model.layers, loop_cfg)

        # Latest telemetry snapshot (detached floats). Disabled automatically in eval() mode
        # unless `return_telemetry=True` or `collect_telemetry=True` to avoid per-token CUDA syncs.
        self.collect_telemetry: Optional[bool] = None
        self.last_telemetry: Optional[RecurrenceTelemetry] = None

    # Forward attribute lookups (embed_tokens, layers, etc.) to base_model
    def __getattr__(self, name: str) -> Any:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.base_model, name)

    def get_input_embeddings(self) -> nn.Module:
        return self.base_model.get_input_embeddings()

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.base_model.set_input_embeddings(value)

    def set_num_loops(self, num_loops: int) -> None:
        if num_loops < 1 or num_loops > self.loop_cfg.max_loops:
            raise ValueError(
                f"num_loops must be in [1, {self.loop_cfg.max_loops}], got {num_loops}"
            )
        self.num_loops = num_loops

    def _create_masks(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache],
        position_ids: torch.Tensor,
    ) -> Dict[str, Any]:
        """Delegate mask creation to the stock LFM3 module's `create_masks_by_layer_type`."""
        if isinstance(attention_mask, dict):
            return attention_mask
        import sys

        mod = sys.modules[self.base_model.__class__.__module__]
        create_masks_fn = getattr(mod, "create_masks_by_layer_type")
        return create_masks_fn(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        num_loops: Optional[int] = None,
        return_telemetry: bool = False,
        **kwargs: Any,
    ) -> BaseModelOutputWithPast:
        T = self.num_loops if num_loops is None else int(num_loops)
        if T < 1 or T > self.loop_cfg.max_loops:
            raise ValueError(f"num_loops must be in [1, {self.loop_cfg.max_loops}], got {T}")

        want_telemetry = return_telemetry or (
            self.collect_telemetry if self.collect_telemetry is not None else self.training
        )

        # Fast-path T = 1: delegate directly to stock base_model.forward for bit-for-bit parity!
        if T == 1:
            self.lora_manager.set_pass(0)
            if want_telemetry:
                self.last_telemetry = RecurrenceTelemetry(num_loops=1)
            # If caller passed a LoopedHybridCache, unwrap base_cache for exact parity
            base_kv = past_key_values.base_cache if isinstance(past_key_values, LoopedHybridCache) else past_key_values
            out = self.base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=base_kv,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )
            if isinstance(past_key_values, LoopedHybridCache):
                out.past_key_values = past_key_values
            return out

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.base_model.embed_tokens(input_ids)

        if use_cache is None:
            use_cache = getattr(self.config, "use_cache", False)

        if use_cache:
            if past_key_values is None:
                past_key_values = LoopedHybridCache(config=self.config, max_loops=self.loop_cfg.max_loops)
            elif not isinstance(past_key_values, LoopedHybridCache):
                # Upgrade a fresh DynamicCache transparently
                wrapped_cache = LoopedHybridCache(config=self.config, max_loops=self.loop_cfg.max_loops)
                wrapped_cache.base_cache = past_key_values  # type: ignore[assignment]
                wrapped_cache.layers = past_key_values.layers
                past_key_values = wrapped_cache

        seq_idx = kwargs.pop("seq_idx", None)
        past_seen_tokens = int(past_key_values.get_seq_length()) if past_key_values is not None else 0
        if isinstance(past_key_values, LoopedHybridCache) and past_seen_tokens > 0:
            # Find the first attention layer inside [loop_start, loop_end) so we check
            # an actually populated KV slot (layer 0 is Prelude and never written in loop_caches).
            loop_attn_idx = next(
                (
                    i
                    for i in range(self.loop_cfg.loop_start, self.loop_cfg.loop_end)
                    if self.config.layer_types[i] in ("full_attention", "sliding_attention")
                ),
                None,
            )
            for t_check in range(1, T):
                if t_check not in past_key_values.loop_caches:
                    raise ValueError(
                        f"Cannot dynamically increase num_loops to {T} mid-sequence "
                        f"(base_cache has {past_seen_tokens} tokens, missing loop_caches[{t_check}]). "
                        "Reset cache before increasing num_loops."
                    )
                if loop_attn_idx is not None:
                    base_slot_len = int(past_key_values.base_cache.get_seq_length(loop_attn_idx))
                    slot_len = int(past_key_values.loop_caches[t_check].get_seq_length(loop_attn_idx))
                    if slot_len != base_slot_len:
                        raise ValueError(
                            f"Stale loop_caches[{t_check}] detected mid-sequence "
                            f"(slot_len={slot_len} != base_cache={base_slot_len}). "
                            "Reset cache before switching num_loops."
                        )
        if position_ids is None:
            position_ids = torch.arange(
                inputs_embeds.shape[1], device=inputs_embeds.device
            ) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        causal_mask_mapping = self._create_masks(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            past_key_values=past_key_values.base_cache if isinstance(past_key_values, LoopedHybridCache) else past_key_values,
            position_ids=position_ids,
        )

        hidden_states = inputs_embeds
        position_embeddings = {
            layer_type: self.base_model.rotary_emb(hidden_states, position_ids=position_ids, layer_type=layer_type)
            for layer_type in self.base_model.rotary_emb.layer_types
        }

        layers = self.base_model.layers
        layer_types = self.config.layer_types
        loop_start = self.loop_cfg.loop_start
        loop_end = self.loop_cfg.loop_end
        num_layers = self.config.num_hidden_layers

        telemetry: Optional[RecurrenceTelemetry] = RecurrenceTelemetry(num_loops=T) if want_telemetry else None
        base_cache = past_key_values.for_pass(0) if isinstance(past_key_values, LoopedHybridCache) else past_key_values

        # 1. Prelude: L0 .. loop_start - 1 (always pass 0)
        self.lora_manager.set_pass(0)
        for i in range(0, loop_start):
            lt = layer_types[i]
            hidden_states = layers[i](
                hidden_states,
                attention_mask=causal_mask_mapping[lt],
                position_embeddings=position_embeddings.get(lt),
                position_ids=position_ids,
                past_key_values=base_cache,
                seq_idx=seq_idx,
                **kwargs,
            )

        # 2. Looped Core: L[loop_start .. loop_end - 1] repeated T times
        history: List[torch.Tensor] = [hidden_states]
        pass1_exit_hidden: Optional[torch.Tensor] = None

        for t in range(T):
            self.lora_manager.set_pass(t)
            x_prev = hidden_states
            if t > 0:
                hidden_states = self.loop_bridge(
                    h_curr=hidden_states,
                    history=history,
                    loop_step=t,
                    telemetry=telemetry,
                )

            h_pass_in = hidden_states
            pass_cache = (
                past_key_values.for_pass(t)
                if isinstance(past_key_values, LoopedHybridCache)
                else past_key_values
            )
            for i in range(loop_start, loop_end):
                lt = layer_types[i]
                hidden_states = layers[i](
                    hidden_states,
                    attention_mask=causal_mask_mapping[lt],
                    position_embeddings=position_embeddings.get(lt),
                    position_ids=position_ids,
                    past_key_values=pass_cache,
                    seq_idx=seq_idx,
                    **kwargs,
                )

            if t == 0:
                pass1_exit_hidden = hidden_states
            else:
                hidden_states = self.loop_bridge.apply_post_pass(
                    x_prev=x_prev,
                    h_curr=hidden_states,
                    loop_step=t,
                    telemetry=telemetry,
                )
                if telemetry is not None:
                    with torch.no_grad():
                        prev_h = history[-1].float()
                        curr_h = hidden_states.float()
                        diff = (curr_h - prev_h).norm(dim=-1).mean().item()
                        denom = prev_h.norm(dim=-1).mean().clamp(min=1e-6).item()
                        telemetry.pass_delta_norms.append(float(diff))
                        telemetry.pass_rel_deltas.append(float(diff / denom))
            history.append(hidden_states)

        # Optional training-free LoopCD-Hidden contrastive sharpening before coda
        if (
            self.loop_cfg.loopcd_mode == "hidden"
            and T >= 2
            and pass1_exit_hidden is not None
            and self.loop_cfg.loopcd_alpha != 0.0
        ):
            alpha = self.loop_cfg.loopcd_alpha
            hidden_states = hidden_states + alpha * (hidden_states - pass1_exit_hidden)

        # 3. Coda: L[loop_end .. num_layers - 1] (always pass 0)
        self.lora_manager.set_pass(0)
        for i in range(loop_end, num_layers):
            lt = layer_types[i]
            hidden_states = layers[i](
                hidden_states,
                attention_mask=causal_mask_mapping[lt],
                position_embeddings=position_embeddings.get(lt),
                position_ids=position_ids,
                past_key_values=base_cache,
                seq_idx=seq_idx,
                **kwargs,
            )

        hidden_states = self.base_model.embedding_norm(hidden_states)
        if telemetry is not None:
            self.last_telemetry = telemetry

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
        )


NON_LM_TOWER_PREFIXES: Tuple[str, ...] = (
    "vision_tower",
    "audio_encoder",
    "audio_projector",
    "audio_tower",
    "codebook_embedding",
    "multi_modal_projector",
    "mm_projector",
    "depth_decoder",
    "speech_tokenizer",
    "audio_embed",
)


def freeze_non_lm_towers(model: nn.Module) -> List[str]:
    """Freeze vision/audio encoders, projectors, and speech/depth heads while keeping LM trainable."""
    frozen: List[str] = []
    for name, p in model.named_parameters():
        lname = name.lower()
        if any(tok in lname for tok in NON_LM_TOWER_PREFIXES):
            p.requires_grad = False
            frozen.append(name)
    return frozen


def snapshot_frozen_hashes(model: nn.Module) -> Dict[str, str]:
    """Compute SHA-256 digests of all frozen parameters to prove zero drift."""
    import hashlib

    hashes: Dict[str, str] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            t = p.detach().cpu().contiguous()
            # View raw bytes safely across dtypes (including bfloat16)
            raw = t.view(torch.uint8).numpy().tobytes()
            hashes[name] = hashlib.sha256(raw).hexdigest()
    return hashes


def verify_frozen_hashes(model: nn.Module, expected: Dict[str, str]) -> None:
    """Raise RuntimeError if any supposedly frozen parameter changed."""
    current = snapshot_frozen_hashes(model)
    changed = [k for k, h in expected.items() if current.get(k) != h]
    if changed:
        preview = ", ".join(changed[:5])
        raise RuntimeError(
            f"Frozen parameter immutability check FAILED for {len(changed)} tensors: {preview}"
        )


def attach_loop_adapter(model: nn.Module, loop_cfg: LoopConfig) -> Lfm3LoopedModelWrapper:
    """Attach `Lfm3LoopedModelWrapper` in-place to Lfm3Omni, Lfm3ForCausalLM, or Lfm3Model.

    Freezes all non-adapter parameters (including vision/audio encoders & lm_head)
    when `loop_cfg.freeze_base` is True. When `freeze_base` is False (Stage-2 Full
    SFT), vision/audio/projector/depth towers stay selectively frozen so multimodal
    encoders cannot drift silently.
    """
    if loop_cfg.freeze_base:
        for p in model.parameters():
            p.requires_grad = False
    else:
        freeze_non_lm_towers(model)

    # Case 1: Lfm3OmniForConditionalGeneration -> model.language_model
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        wrapper = Lfm3LoopedModelWrapper(model.model.language_model, loop_cfg)
        model.model.language_model = wrapper
        return wrapper

    # Case 2: Lfm3OmniModel -> language_model
    if hasattr(model, "language_model"):
        wrapper = Lfm3LoopedModelWrapper(model.language_model, loop_cfg)
        model.language_model = wrapper
        return wrapper

    # Case 3: Lfm3ForCausalLM -> model
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        wrapper = Lfm3LoopedModelWrapper(model.model, loop_cfg)
        model.model = wrapper
        return wrapper

    # Case 4: Bare Lfm3Model
    if hasattr(model, "layers"):
        return Lfm3LoopedModelWrapper(model, loop_cfg)

    raise TypeError(f"Unsupported model type for attach_loop_adapter: {type(model).__name__}")


def get_adapter_state_dict(wrapper: Lfm3LoopedModelWrapper) -> Dict[str, torch.Tensor]:
    """Extract only trainable loop-adapter weights (bridge + optional per-pass LoRA)."""
    state: Dict[str, torch.Tensor] = {}
    for k, v in wrapper.loop_bridge.state_dict().items():
        state[f"loop_bridge.{k}"] = v.detach().cpu()
    for idx, lora_mod in enumerate(wrapper.lora_manager.wrapped):
        for p_idx, p in enumerate(lora_mod.lora_A):
            state[f"lora.{idx}.A.{p_idx}"] = p.detach().cpu()
        for p_idx, p in enumerate(lora_mod.lora_B):
            state[f"lora.{idx}.B.{p_idx}"] = p.detach().cpu()
    return state


def save_loop_adapter(wrapper: Lfm3LoopedModelWrapper, out_dir: Path | str) -> Path:
    """Save lightweight loop adapter config + weights (~5-15 MB)."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    (out_p / "loop_config.json").write_text(
        json.dumps(wrapper.loop_cfg.to_dict(), indent=2), encoding="utf-8"
    )
    state = get_adapter_state_dict(wrapper)
    try:
        from safetensors.torch import save_file

        save_file(state, str(out_p / "loop_adapter.safetensors"))
    except ImportError:
        torch.save(state, out_p / "loop_adapter.pt")
    return out_p


def load_loop_adapter(model: nn.Module, adapter_dir: Path | str) -> Lfm3LoopedModelWrapper:
    """Load a saved loop adapter onto a base LFM3 / LFM3-Omni model."""
    ad_p = Path(adapter_dir)
    cfg = LoopConfig.from_dict(json.loads((ad_p / "loop_config.json").read_text(encoding="utf-8")))
    wrapper = attach_loop_adapter(model, cfg)

    st_path = ad_p / "loop_adapter.safetensors"
    pt_path = ad_p / "loop_adapter.pt"
    if st_path.is_file():
        from safetensors.torch import load_file

        state = load_file(str(st_path))
    elif pt_path.is_file():
        state = torch.load(pt_path, map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(f"No loop_adapter.safetensors or loop_adapter.pt in {ad_p}")

    bridge_state = {k[len("loop_bridge."):]: v for k, v in state.items() if k.startswith("loop_bridge.")}
    wrapper.loop_bridge.load_state_dict(bridge_state, strict=True)

    for idx, lora_mod in enumerate(wrapper.lora_manager.wrapped):
        for p_idx, p in enumerate(lora_mod.lora_A):
            p.data.copy_(state[f"lora.{idx}.A.{p_idx}"].to(device=p.device, dtype=p.dtype))
        for p_idx, p in enumerate(lora_mod.lora_B):
            p.data.copy_(state[f"lora.{idx}.B.{p_idx}"].to(device=p.device, dtype=p.dtype))
    return wrapper

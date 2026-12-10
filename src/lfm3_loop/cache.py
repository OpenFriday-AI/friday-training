"""Virtual cache isolation for generic T >= 1 recurrent-depth LFM3 execution.

Every loop pass `t in {0, 1, ..., T-1}` inside the looped core gets its own
isolated `DynamicCache` slot so neither GQA KV caches nor width-7
`Lfm3ShortConv` (`conv_L_cache = 7`) rolling states ever overwrite or corrupt
an earlier pass's state.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
from transformers.cache_utils import Cache, DynamicCache


def select_cache_batch_indices(cache: Cache, indices: torch.Tensor) -> None:
    """Safely compact batch rows for both attention KV layers and LFM3 ShortConv layers.

    HF `LinearAttentionLayer` (used for `conv` layers in `DynamicCache(config=lfm3_config)`)
    does not implement `.batch_select_indices()`, so calling `DynamicCache.batch_select_indices`
    directly raises `AttributeError`. This helper handles both attention KV layers and linear/conv
    layers across `DynamicCache` and `LoopedHybridCache`, keeping `conv_states` contiguous for
    LFM3's Triton decode kernel.
    """
    if isinstance(cache, LoopedHybridCache):
        select_cache_batch_indices(cache.base_cache, indices)
        for c in cache.loop_caches.values():
            select_cache_batch_indices(c, indices)
        return

    layers = getattr(cache, "layers", None)
    if layers is None:
        cache.batch_select_indices(indices)
        return

    for layer in layers:
        if hasattr(layer, "batch_select_indices"):
            layer.batch_select_indices(indices)
            continue

        # LinearAttentionLayer (Lfm3ShortConv) stores `conv_states` and optional `recurrent_states`
        # (may be a dict[int, Tensor] or list[Optional[Tensor]] depending on transformers version)
        for attr_name, init_attr in (
            ("conv_states", "is_conv_states_initialized"),
            ("recurrent_states", "is_recurrent_states_initialized"),
        ):
            states = getattr(layer, attr_name, None)
            is_init = getattr(layer, init_attr, None)
            if states is None:
                continue
            items = list(states.items()) if isinstance(states, dict) else list(enumerate(states))
            for s_idx, st in items:
                if isinstance(st, torch.Tensor) and (is_init is None or is_init[s_idx]):
                    states[s_idx] = st.index_select(0, indices).contiguous()


class LoopedHybridCache(Cache):
    """Cache wrapper indexing both GQA KV and Lfm3ShortConv states by `(layer_idx, loop_step)`.

    - Pass `t = 0` (plus Prelude and Coda layers) uses `self.base_cache`.
      At `T = 1`, this is bit-for-bit identical to a stock `DynamicCache`.
    - Passes `t >= 1` inside `[loop_start, loop_end)` each receive their own
      lazily instantiated `DynamicCache(config=self._config)` via `for_pass(t)`.
    """

    def __init__(self, config: Any, max_loops: int = 4) -> None:
        # Delegate Cache storage to base_cache while satisfying Cache ABC
        self._config = config
        self.max_loops = max_loops
        self.base_cache = DynamicCache(config=config)
        self.loop_caches: Dict[int, DynamicCache] = {}
        # Expose `layers` attribute pointing to base_cache.layers for HF utilities
        self.layers = self.base_cache.layers

    def for_pass(self, loop_step: int) -> DynamicCache:
        """Return the isolated DynamicCache for `loop_step` (0-indexed)."""
        if loop_step <= 0:
            return self.base_cache
        cache = self.loop_caches.get(loop_step)
        if cache is None:
            cache = DynamicCache(config=self._config)
            self.loop_caches[loop_step] = cache
        return cache

    @property
    def num_active_passes(self) -> int:
        return 1 + len(self.loop_caches)

    # --- Standard HF Cache interface delegated to base_cache (+ synced across loop_caches) ---

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.base_cache.get_seq_length(layer_idx)

    def get_max_cache_shape(self, layer_idx: int = 0) -> int:
        return self.base_cache.get_max_cache_shape(layer_idx)

    def has_previous_state(self, layer_idx: Optional[int] = None) -> bool:
        if layer_idx is None:
            return self.base_cache.has_previous_state()
        return self.base_cache.has_previous_state(layer_idx)

    def update(self, *args: Any, **kwargs: Any) -> Any:
        return self.base_cache.update(*args, **kwargs)

    def update_conv_state(self, *args: Any, **kwargs: Any) -> Any:
        return self.base_cache.update_conv_state(*args, **kwargs)

    def crop(self, max_length: int) -> None:
        self.base_cache.crop(max_length)
        for c in self.loop_caches.values():
            c.crop(max_length)

    def batch_repeat_interleave(self, repeats: int) -> None:
        self.base_cache.batch_repeat_interleave(repeats)
        for c in self.loop_caches.values():
            c.batch_repeat_interleave(repeats)

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        select_cache_batch_indices(self.base_cache, indices)
        for c in self.loop_caches.values():
            select_cache_batch_indices(c, indices)

    def reset(self) -> None:
        self.base_cache.reset()
        for c in self.loop_caches.values():
            c.reset()

    @property
    def is_compileable(self) -> bool:
        return self.base_cache.is_compileable

    def __len__(self) -> int:
        return len(self.base_cache)

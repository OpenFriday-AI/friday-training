"""lfm3_loop — Recurrent-depth loop adapter package for LiquidAI LFM3 / LFM3-Omni."""

from .adapters import (
    GatedLoopBridge,
    GlmDampLoopBridge,
    LoopBridgeBase,
    LoopResBridge,
    OpenChannelLoopBridge,
    PerPassLoRAManager,
    RecurrenceTelemetry,
    UngatedLoopBridge,
    build_loop_bridge,
)
from .cache import LoopedHybridCache, select_cache_batch_indices
from .config import LoopConfig
from .fast_generate import (
    FastGenerateResult,
    check_lfm3_triton_conv_available,
    configure_fast_cuda_backend,
    fast_batched_generate,
    run_with_oom_backoff,
)
from .modeling_loop import (
    Lfm3LoopedModelWrapper,
    attach_loop_adapter,
    load_loop_adapter,
    save_loop_adapter,
)

__all__ = [
    "LoopConfig",
    "LoopedHybridCache",
    "select_cache_batch_indices",
    "FastGenerateResult",
    "fast_batched_generate",
    "configure_fast_cuda_backend",
    "check_lfm3_triton_conv_available",
    "run_with_oom_backoff",
    "LoopBridgeBase",
    "GatedLoopBridge",
    "GlmDampLoopBridge",
    "OpenChannelLoopBridge",
    "LoopResBridge",
    "UngatedLoopBridge",
    "PerPassLoRAManager",
    "RecurrenceTelemetry",
    "build_loop_bridge",
    "Lfm3LoopedModelWrapper",
    "attach_loop_adapter",
    "save_loop_adapter",
    "load_loop_adapter",
]

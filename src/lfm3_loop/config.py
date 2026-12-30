"""Configuration for LFM3 Recurrent-Depth Loop Adapters."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal, Optional, Tuple

BridgeType = Literal["gated", "glm_damp", "open_channel", "loop_res", "ungated"]
KvMode = Literal["full", "hybrid_sliding"]
LoopCDMode = Literal["none", "hidden", "logits"]


@dataclass
class LoopConfig:
    """Configuration controlling recurrent-depth looping over an LFM3 24L backbone.

    LFM3-Omni-2B's 24-layer tri-hybrid layout has repeating 4-layer cycles
    `[conv, sliding_attention, conv, full_attention]` starting at L3:
      - Prelude:     L0..L6  ([conv, conv, full_attn] + Cycle 1 L3..L6)
      - Looped Core: L7..L14 (default, 8 layers = 2 complete tri-hybrid cycles)
      - Coda:        L15..L23
    `loop_start` is inclusive, `loop_end` is exclusive (Python slice semantics),
    so default `(7, 15)` loops layers 7, 8, 9, 10, 11, 12, 13, 14.
    """

    # Looped layer span [loop_start, loop_end)
    loop_start: int = 7
    loop_end: int = 15

    # Default and maximum recurrence depth T >= 1
    default_loops: int = 2
    max_loops: int = 4

    # Bridge ablation: "gated" | "glm_damp" | "open_channel" | "loop_res" | "ungated"
    bridge_type: BridgeType = "gated"

    # Bridge bottleneck dimension (for gated / glm_damp / open_channel MLP projections)
    bridge_bottleneck: int = 512

    # Zero-init gate bias for GLM-5.4 style gated bridge (sigmoid(-2.0) ~ 0.12 or 0.0 -> 0.5 with zero-init output proj)
    gate_init_bias: float = 0.0

    # Post-pass Damp Gate initial bias for `glm_damp` (sigmoid(-2.0) ~ 0.1192 smooth start)
    damp_init_bias: float = -2.0

    # LoopRes sliding window size W over previous loop iterates (W=1 or W=2)
    loop_res_window: int = 2

    # Optional per-pass LoRA (False by default -> 0-LoRA pure recurrence!)
    use_lora: bool = False
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.0
    lora_targets: Tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "w1", "w2", "w3")

    # Multi-pass KV memory mode for full_attention layers inside the loop
    kv_mode: KvMode = "full"
    hybrid_kv_window: int = 256

    # Training-free Loop-wise Contrastive Decoding (LoopCD)
    loopcd_mode: LoopCDMode = "none"
    loopcd_alpha: float = 0.3

    # Freeze all base backbone (+ vision/audio) weights by default
    freeze_base: bool = True

    def validate(self, num_hidden_layers: int) -> None:
        if not (0 <= self.loop_start < self.loop_end <= num_hidden_layers):
            raise ValueError(
                f"Invalid loop span [{self.loop_start}, {self.loop_end}) for {num_hidden_layers}-layer model"
            )
        if self.default_loops < 1 or self.max_loops < self.default_loops:
            raise ValueError(
                f"Invalid loop depths: default_loops={self.default_loops}, max_loops={self.max_loops}"
            )
        if self.bridge_type not in ("gated", "glm_damp", "open_channel", "loop_res", "ungated"):
            raise ValueError(f"Unsupported bridge_type: {self.bridge_type}")
        if self.loop_res_window < 1:
            raise ValueError(f"loop_res_window must be >= 1, got {self.loop_res_window}")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["lora_targets"] = list(self.lora_targets)
        return d

    @classmethod
    def from_dict(cls, data: dict) -> "LoopConfig":
        d = dict(data)
        if "lora_targets" in d and isinstance(d["lora_targets"], list):
            d["lora_targets"] = tuple(d["lora_targets"])
        return cls(**d)

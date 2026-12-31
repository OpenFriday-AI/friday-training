"""Loop bridge adapters, optional per-pass LoRA, and recurrence health telemetry.

Implements the 4-way loop bridge ablation defined in README.md / AGENTS.md:
  1. `gated`:        GLM-5.4 style zero-initialized per-token sigmoid gate + bottleneck MLP
  2. `open_channel`: Looped-Qwen4 style open-channel residual bridge (guaranteed grad flow)
  3. `loop_res`:     Windowed Block Attention Residuals with trainable loop-aware keys
  4. `ungated`:      Control baseline (step embedding + identity residual)

Plus `PerPassLoRAManager` which activates LoRA ONLY on passes `t >= 1`, guaranteeing
that `T = 1` (pass `t = 0`) remains bit-for-bit identical to stock LFM3 weights.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import LoopConfig


class _RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        var = x_f.pow(2).mean(dim=-1, keepdim=True)
        out = x_f * torch.rsqrt(var + self.eps)
        return (out * self.weight.float()).to(orig_dtype)


@dataclass
class RecurrenceTelemetry:
    """Detached scalar health metrics collected during a looped forward pass."""

    num_loops: int = 1
    pass_delta_norms: List[float] = field(default_factory=list)
    pass_rel_deltas: List[float] = field(default_factory=list)
    gate_means: List[float] = field(default_factory=list)
    gate_stds: List[float] = field(default_factory=list)
    gate_open_fracs: List[float] = field(default_factory=list)
    depth_attn_entropies: List[float] = field(default_factory=list)
    depth_attn_weights: List[List[float]] = field(default_factory=list)

    def to_flat_dict(self) -> Dict[str, float]:
        out: Dict[str, float] = {"loop/num_loops": float(self.num_loops)}
        for i, v in enumerate(self.pass_delta_norms, 1):
            out[f"loop/pass{i}_delta_norm"] = v
        for i, v in enumerate(self.pass_rel_deltas, 1):
            out[f"loop/pass{i}_rel_delta"] = v
        for i, v in enumerate(self.gate_means, 1):
            out[f"loop/pass{i}_gate_mean"] = v
        for i, v in enumerate(self.gate_stds, 1):
            out[f"loop/pass{i}_gate_std"] = v
        for i, v in enumerate(self.gate_open_fracs, 1):
            out[f"loop/pass{i}_gate_open_frac"] = v
        for i, v in enumerate(self.depth_attn_entropies, 1):
            out[f"loop/pass{i}_depth_attn_entropy"] = v
        return out


class LoopBridgeBase(nn.Module):
    """Base interface for loop bridge modules connecting pass `t-1` output to pass `t` input."""

    def __init__(self, hidden_size: int, max_loops: int, norm_eps: float = 1e-5) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.max_loops = max_loops
        self.norm_eps = norm_eps

    def forward(
        self,
        h_curr: torch.Tensor,
        history: List[torch.Tensor],
        loop_step: int,
        telemetry: Optional[RecurrenceTelemetry] = None,
    ) -> torch.Tensor:
        raise NotImplementedError

    def apply_post_pass(
        self,
        x_prev: torch.Tensor,
        h_curr: torch.Tensor,
        loop_step: int,
        telemetry: Optional[RecurrenceTelemetry] = None,
    ) -> torch.Tensor:
        return h_curr


class GatedLoopBridge(LoopBridgeBase):
    """GLM-5.4 style zero-initialized per-token sigmoid gate + bottleneck MLP bridge."""

    def __init__(
        self,
        hidden_size: int,
        max_loops: int,
        bottleneck: int = 512,
        gate_init_bias: float = 0.0,
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__(hidden_size, max_loops, norm_eps)
        self.norm = _RMSNorm(hidden_size, eps=norm_eps)
        self.down = nn.Linear(hidden_size, bottleneck, bias=False)
        self.up = nn.Linear(bottleneck, hidden_size, bias=False)
        self.gate_proj = nn.Linear(hidden_size, 1, bias=True)
        # Learnable per-step embedding for loop_step >= 1 (index = loop_step - 1)
        self.step_embed = nn.Parameter(torch.zeros(max(1, max_loops - 1), hidden_size))

        # Smooth identity start: zero-init output projection & step_embed
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.constant_(self.gate_proj.bias, gate_init_bias)

    def forward(
        self,
        h_curr: torch.Tensor,
        history: List[torch.Tensor],
        loop_step: int,
        telemetry: Optional[RecurrenceTelemetry] = None,
    ) -> torch.Tensor:
        h_norm = self.norm(h_curr)
        gate = torch.sigmoid(self.gate_proj(h_norm))  # (B, S, 1)
        delta = self.up(F.silu(self.down(h_norm)))
        step_idx = min(max(loop_step - 1, 0), self.step_embed.shape[0] - 1)
        step_vec = self.step_embed[step_idx].to(dtype=h_curr.dtype)
        out = h_curr + gate * (delta + step_vec)

        if telemetry is not None:
            with torch.no_grad():
                g_f = gate.float()
                telemetry.gate_means.append(float(g_f.mean().item()))
                telemetry.gate_stds.append(float(g_f.std(unbiased=False).item()))
                telemetry.gate_open_fracs.append(float((g_f > 0.5).float().mean().item()))
        return out


class GlmDampLoopBridge(LoopBridgeBase):
    """GLM-5.4 style pre-pass bottleneck bridge + post-pass Damp Gate."""

    def __init__(
        self,
        hidden_size: int,
        max_loops: int,
        bottleneck: int = 512,
        damp_init_bias: float = -2.0,
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__(hidden_size, max_loops, norm_eps)
        num_extra = max(1, max_loops - 1)

        # Pre-pass modules
        self.norm = _RMSNorm(hidden_size, eps=norm_eps)
        self.down = nn.Linear(hidden_size, bottleneck, bias=False)
        self.up = nn.Linear(bottleneck, hidden_size, bias=False)
        self.step_embed = nn.Parameter(torch.zeros(num_extra, hidden_size))

        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

        # Post-pass Damp Gate modules (per extra loop pass)
        self.damp_norm = nn.ModuleList([_RMSNorm(hidden_size, eps=norm_eps) for _ in range(num_extra)])
        self.damp_proj = nn.ModuleList([nn.Linear(hidden_size, 1, bias=True) for _ in range(num_extra)])
        for proj in self.damp_proj:
            nn.init.zeros_(proj.weight)
            nn.init.constant_(proj.bias, damp_init_bias)

    def forward(
        self,
        h_curr: torch.Tensor,
        history: List[torch.Tensor],
        loop_step: int,
        telemetry: Optional[RecurrenceTelemetry] = None,
    ) -> torch.Tensor:
        h_norm = self.norm(h_curr)
        delta = self.up(F.silu(self.down(h_norm)))
        step_idx = min(max(loop_step - 1, 0), self.step_embed.shape[0] - 1)
        step_vec = self.step_embed[step_idx].to(dtype=h_curr.dtype)
        return h_curr + delta + step_vec

    def apply_post_pass(
        self,
        x_prev: torch.Tensor,
        h_curr: torch.Tensor,
        loop_step: int,
        telemetry: Optional[RecurrenceTelemetry] = None,
    ) -> torch.Tensor:
        step_idx = min(max(loop_step - 1, 0), len(self.damp_proj) - 1)
        beta = torch.sigmoid(self.damp_proj[step_idx](self.damp_norm[step_idx](x_prev))).to(dtype=h_curr.dtype)
        out = x_prev + beta * (h_curr - x_prev)

        if telemetry is not None:
            with torch.no_grad():
                b_f = beta.float()
                telemetry.gate_means.append(float(b_f.mean().item()))
                telemetry.gate_stds.append(float(b_f.std(unbiased=False).item()))
                telemetry.gate_open_fracs.append(float((b_f > 0.5).float().mean().item()))
        return out


class OpenChannelLoopBridge(LoopBridgeBase):
    """Looped-Qwen4 style open-channel residual bridge with guaranteed gradient flow."""

    def __init__(
        self,
        hidden_size: int,
        max_loops: int,
        bottleneck: int = 512,
        init_scale: float = 0.1,
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__(hidden_size, max_loops, norm_eps)
        self.norm = _RMSNorm(hidden_size, eps=norm_eps)
        self.down = nn.Linear(hidden_size, bottleneck, bias=False)
        self.up = nn.Linear(bottleneck, hidden_size, bias=False)
        self.residual_scale = nn.Parameter(torch.tensor(float(init_scale)))
        self.step_embed = nn.Parameter(torch.zeros(max(1, max_loops - 1), hidden_size))

        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.normal_(self.up.weight, mean=0.0, std=0.01)

    def forward(
        self,
        h_curr: torch.Tensor,
        history: List[torch.Tensor],
        loop_step: int,
        telemetry: Optional[RecurrenceTelemetry] = None,
    ) -> torch.Tensor:
        h_norm = self.norm(h_curr)
        delta = self.up(F.silu(self.down(h_norm)))
        step_idx = min(max(loop_step - 1, 0), self.step_embed.shape[0] - 1)
        step_vec = self.step_embed[step_idx].to(dtype=h_curr.dtype)
        scale = self.residual_scale.to(dtype=h_curr.dtype)
        return h_curr + scale * delta + step_vec


class LoopResBridge(LoopBridgeBase):
    """Windowed Block Attention Residuals with trainable loop-aware keys (LoopRes).

    Attends depth-wise over the sliding window of the latest `W + 1` states
    (including prelude output + previous loop outputs) using trainable per-loop-step
    query vectors, preventing indistinguishable iterates and shortcut collapse.
    """

    def __init__(
        self,
        hidden_size: int,
        max_loops: int,
        window: int = 2,
        bottleneck: int = 512,
        norm_eps: float = 1e-5,
    ) -> None:
        super().__init__(hidden_size, max_loops, norm_eps)
        self.window = window
        self.norm = _RMSNorm(hidden_size, eps=norm_eps)
        # Trainable per-(loop_step) depth query vectors
        self.depth_queries = nn.Parameter(torch.randn(max(1, max_loops - 1), hidden_size) * 0.02)
        # Lightweight projection to distinguish loop iterates cleanly
        self.down = nn.Linear(hidden_size, bottleneck, bias=False)
        self.up = nn.Linear(bottleneck, hidden_size, bias=False)
        self.step_embed = nn.Parameter(torch.zeros(max(1, max_loops - 1), hidden_size))

        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(
        self,
        h_curr: torch.Tensor,
        history: List[torch.Tensor],
        loop_step: int,
        telemetry: Optional[RecurrenceTelemetry] = None,
    ) -> torch.Tensor:
        # Take the latest (window + 1) states from history (always ending with h_curr)
        win_states = history[-(self.window + 1) :] if history else [h_curr]
        stacked = torch.stack(win_states, dim=0)  # (K, B, S, D)
        normed = self.norm(stacked)  # (K, B, S, D)

        step_idx = min(max(loop_step - 1, 0), self.depth_queries.shape[0] - 1)
        q = self.depth_queries[step_idx].to(dtype=normed.dtype)  # (D,)
        # Depth attention logits: (K, B, S)
        scores = torch.einsum("d,kbsd->kbs", q, normed) / math.sqrt(self.hidden_size)
        weights = F.softmax(scores.float(), dim=0).to(dtype=stacked.dtype)  # (K, B, S)

        mixed = torch.einsum("kbs,kbsd->bsd", weights, stacked)
        delta = self.up(F.silu(self.down(self.norm(mixed))))
        step_vec = self.step_embed[step_idx].to(dtype=mixed.dtype)
        out = mixed + delta + step_vec

        if telemetry is not None:
            with torch.no_grad():
                w_f = weights.float().clamp(min=1e-8)
                ent = -(w_f * w_f.log()).sum(dim=0).mean().item()
                mean_w = w_f.mean(dim=(1, 2)).tolist()
                telemetry.depth_attn_entropies.append(float(ent))
                telemetry.depth_attn_weights.append([round(float(x), 4) for x in mean_w])
        return out


class UngatedLoopBridge(LoopBridgeBase):
    """Control baseline: pure identity residual + learnable per-step embedding."""

    def __init__(self, hidden_size: int, max_loops: int, norm_eps: float = 1e-5) -> None:
        super().__init__(hidden_size, max_loops, norm_eps)
        self.step_embed = nn.Parameter(torch.zeros(max(1, max_loops - 1), hidden_size))

    def forward(
        self,
        h_curr: torch.Tensor,
        history: List[torch.Tensor],
        loop_step: int,
        telemetry: Optional[RecurrenceTelemetry] = None,
    ) -> torch.Tensor:
        step_idx = min(max(loop_step - 1, 0), self.step_embed.shape[0] - 1)
        return h_curr + self.step_embed[step_idx].to(dtype=h_curr.dtype)


def build_loop_bridge(hidden_size: int, loop_cfg: LoopConfig, norm_eps: float = 1e-5) -> LoopBridgeBase:
    if loop_cfg.bridge_type == "gated":
        return GatedLoopBridge(
            hidden_size=hidden_size,
            max_loops=loop_cfg.max_loops,
            bottleneck=loop_cfg.bridge_bottleneck,
            gate_init_bias=loop_cfg.gate_init_bias,
            norm_eps=norm_eps,
        )
    if loop_cfg.bridge_type == "glm_damp":
        return GlmDampLoopBridge(
            hidden_size=hidden_size,
            max_loops=loop_cfg.max_loops,
            bottleneck=loop_cfg.bridge_bottleneck,
            damp_init_bias=loop_cfg.damp_init_bias,
            norm_eps=norm_eps,
        )
    if loop_cfg.bridge_type == "open_channel":
        return OpenChannelLoopBridge(
            hidden_size=hidden_size,
            max_loops=loop_cfg.max_loops,
            bottleneck=loop_cfg.bridge_bottleneck,
            norm_eps=norm_eps,
        )
    if loop_cfg.bridge_type == "loop_res":
        return LoopResBridge(
            hidden_size=hidden_size,
            max_loops=loop_cfg.max_loops,
            window=loop_cfg.loop_res_window,
            bottleneck=loop_cfg.bridge_bottleneck,
            norm_eps=norm_eps,
        )
    if loop_cfg.bridge_type == "ungated":
        return UngatedLoopBridge(
            hidden_size=hidden_size,
            max_loops=loop_cfg.max_loops,
            norm_eps=norm_eps,
        )
    raise ValueError(f"Unknown bridge_type: {loop_cfg.bridge_type}")


# ---------------------------------------------------------------------------
# Optional Per-Pass LoRA (active ONLY on loop_step >= 1 so T=1 is 100% untouched)
# ---------------------------------------------------------------------------

class PerPassLoRALinear(nn.Module):
    """Wraps a frozen nn.Linear with low-rank (A, B) adapters controlled by `lora_mode`.

    - `per_pass` (default): separate (A_t, B_t) for pass t >= 1; T=1 is bit-exact base.
    - `shared_loop`: one shared (A, B) reused across all pass t >= 1; T=1 is bit-exact base.
    - `all_passes`: one shared (A, B) active on pass t = 0 as well (T=1 standard LoRA control).
    """

    def __init__(
        self,
        base_linear: nn.Linear,
        num_extra_passes: int,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.0,
        lora_mode: str = "per_pass",
    ) -> None:
        super().__init__()
        self.base = base_linear
        self.rank = rank
        self.scaling = alpha / float(rank)
        self.lora_mode = lora_mode
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.active_pass: int = 0

        in_f = base_linear.in_features
        out_f = base_linear.out_features
        dtype = base_linear.weight.dtype
        device = base_linear.weight.device

        n_adapters = 1 if lora_mode in ("shared_loop", "all_passes") else max(1, num_extra_passes)
        self.lora_A = nn.ParameterList()
        self.lora_B = nn.ParameterList()
        for _ in range(n_adapters):
            a = nn.Parameter(torch.empty(rank, in_f, device=device, dtype=dtype))
            b = nn.Parameter(torch.zeros(out_f, rank, device=device, dtype=dtype))
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            self.lora_A.append(a)
            self.lora_B.append(b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.lora_mode == "all_passes":
            idx = 0
        elif self.active_pass <= 0:
            return out
        elif self.lora_mode == "shared_loop":
            idx = 0
        else:
            idx = min(self.active_pass - 1, len(self.lora_A) - 1)
        a = self.lora_A[idx].to(dtype=x.dtype)
        b = self.lora_B[idx].to(dtype=x.dtype)
        lora_out = F.linear(F.linear(self.dropout(x), a), b) * self.scaling
        return out + lora_out


class PerPassLoRAManager(nn.Module):
    """Attaches and switches `PerPassLoRALinear` modules across looped decoder layers."""

    def __init__(self, layers: nn.ModuleList, loop_cfg: LoopConfig) -> None:
        super().__init__()
        self.wrapped: List[PerPassLoRALinear] = []
        if not loop_cfg.use_lora:
            return

        num_extra = 1 if loop_cfg.lora_mode in ("shared_loop", "all_passes") else max(1, loop_cfg.max_loops - 1)
        targets = set(loop_cfg.lora_targets)
        for layer_idx in range(loop_cfg.loop_start, loop_cfg.loop_end):
            layer = layers[layer_idx]
            for parent_name, parent_mod in list(layer.named_modules()):
                for child_name, child_mod in list(parent_mod.named_children()):
                    if child_name in targets and isinstance(child_mod, nn.Linear):
                        wrapper = PerPassLoRALinear(
                            base_linear=child_mod,
                            num_extra_passes=num_extra,
                            rank=loop_cfg.lora_rank,
                            alpha=loop_cfg.lora_alpha,
                            dropout=loop_cfg.lora_dropout,
                            lora_mode=loop_cfg.lora_mode,
                        )
                        setattr(parent_mod, child_name, wrapper)
                        self.wrapped.append(wrapper)

    def set_pass(self, loop_step: int) -> None:
        for w in self.wrapped:
            w.active_pass = loop_step

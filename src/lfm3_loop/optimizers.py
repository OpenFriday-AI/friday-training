"""Pluggable optimizers (AdamW, Grokfast-EMA, Muon) and cosine warmup scheduler.

All three optimizers share an identical config interface so A/B ablations on
identical seeds, data slices, batch schedules, and token budgets are apples-to-apples.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Tuple

import torch
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR


def _split_decay_params(
    named_params: Iterable[Tuple[str, torch.nn.Parameter]],
    weight_decay: float,
) -> List[Dict]:
    decay, no_decay = [], []
    for name, p in named_params:
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "bias" in name or "norm" in name or "step_embed" in name or "residual_scale" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    groups: List[Dict] = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


class GrokfastAdamW(Optimizer):
    """AdamW with Grokfast-EMA slow-gradient amplification (Lee et al., 2024).

    Maintains an exponential moving average `ema_g` of each parameter's gradient
    and updates with `g_filtered = g + lamb * ema_g` before stepping AdamW.
    """

    def __init__(
        self,
        params,
        lr: float = 3e-4,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        grokfast_alpha: float = 0.98,
        grokfast_lamb: float = 2.0,
    ) -> None:
        self.base_opt = AdamW(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        self.param_groups = self.base_opt.param_groups
        self.state = self.base_opt.state
        self.defaults = self.base_opt.defaults
        self.alpha = float(grokfast_alpha)
        self.lamb = float(grokfast_lamb)
        self._ema: Dict[int, torch.Tensor] = {}

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.base_opt.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.base_opt.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                pid = id(p)
                if pid not in self._ema:
                    self._ema[pid] = g.detach().clone()
                else:
                    self._ema[pid].mul_(self.alpha).add_(g.detach(), alpha=1.0 - self.alpha)
                p.grad = g + self.lamb * self._ema[pid]
        return self.base_opt.step(closure=closure)

    def state_dict(self) -> Dict:
        ema_by_pos: Dict[Tuple[int, int], torch.Tensor] = {}
        for g_idx, group in enumerate(self.base_opt.param_groups):
            for p_idx, p in enumerate(group["params"]):
                if id(p) in self._ema:
                    ema_by_pos[(g_idx, p_idx)] = self._ema[id(p)].detach().cpu()
        return {
            "base_opt": self.base_opt.state_dict(),
            "alpha": self.alpha,
            "lamb": self.lamb,
            "ema": ema_by_pos,
        }

    def load_state_dict(self, state_dict: Dict) -> None:
        self.base_opt.load_state_dict(state_dict["base_opt"])
        self.alpha = float(state_dict.get("alpha", self.alpha))
        self.lamb = float(state_dict.get("lamb", self.lamb))
        self._ema.clear()
        saved_ema = state_dict.get("ema") or {}
        for (g_idx, p_idx), t in saved_ema.items():
            if g_idx < len(self.base_opt.param_groups):
                params = self.base_opt.param_groups[g_idx]["params"]
                if p_idx < len(params):
                    p = params[p_idx]
                    if tuple(t.shape) == tuple(p.shape):
                        self._ema[id(p)] = t.to(device=p.device, dtype=p.dtype)


def _newton_schulz_5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """5-step quintic Newton-Schulz iteration for orthogonalizing 2D momentum updates (Muon)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16() if G.is_cuda else G.float()
    transposed = False
    if X.shape[0] > X.shape[1]:
        X = X.T
        transposed = True
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(dtype=G.dtype)


class MuonWithAuxAdamW(Optimizer):
    """Hybrid Muon optimizer: Newton-Schulz orthogonalized momentum for 2D matrices, AdamW for 1D/scalars."""

    def __init__(
        self,
        named_params: Iterable[Tuple[str, torch.nn.Parameter]],
        lr: float = 2e-3,
        aux_lr: float = 3e-4,
        momentum: float = 0.95,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
        betas: Tuple[float, float] = (0.9, 0.95),
    ) -> None:
        muon_params, aux_params = [], []
        for name, p in named_params:
            if not p.requires_grad:
                continue
            if p.ndim == 2 and min(p.shape) >= 2 and "step_embed" not in name:
                muon_params.append(p)
            else:
                aux_params.append(p)

        self.muon_params = muon_params
        self.momentum = float(momentum)
        self.ns_steps = int(ns_steps)
        self.weight_decay = float(weight_decay)

        groups: List[Dict] = []
        if muon_params:
            groups.append({"params": muon_params, "lr": lr, "is_muon": True, "weight_decay": weight_decay})
        if aux_params:
            groups.append({"params": aux_params, "lr": aux_lr, "is_muon": False, "weight_decay": 0.0})

        self.aux_opt = AdamW(aux_params, lr=aux_lr, betas=betas, weight_decay=0.0) if aux_params else None
        super().__init__(groups, defaults={"lr": lr})

    def zero_grad(self, set_to_none: bool = True) -> None:
        super().zero_grad(set_to_none=set_to_none)
        if self.aux_opt is not None:
            self.aux_opt.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            if not group.get("is_muon", False):
                # Sync scheduler-updated lr to aux_opt
                if self.aux_opt is not None:
                    for ag in self.aux_opt.param_groups:
                        ag["lr"] = group["lr"]
                continue
            lr = group["lr"]
            wd = group.get("weight_decay", 0.0)
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                st = self.state[p]
                if "momentum_buffer" not in st:
                    st["momentum_buffer"] = torch.zeros_like(g)
                buf = st["momentum_buffer"]
                buf.mul_(self.momentum).add_(g)
                # Nesterov lookahead + Newton-Schulz orthogonalization
                u = g + self.momentum * buf
                orth = _newton_schulz_5(u, steps=self.ns_steps)
                # RMS-matching scale factor
                scale = max(1.0, p.shape[0] / max(1.0, float(p.shape[1]))) ** 0.5
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth, alpha=-lr * scale)

        if self.aux_opt is not None:
            self.aux_opt.step()
        return loss

    def state_dict(self) -> Dict:
        return {
            "muon": super().state_dict(),
            "aux_opt": self.aux_opt.state_dict() if self.aux_opt is not None else None,
            "momentum": self.momentum,
            "ns_steps": self.ns_steps,
            "weight_decay": self.weight_decay,
        }

    def load_state_dict(self, state_dict: Dict) -> None:
        if "muon" in state_dict:
            super().load_state_dict(state_dict["muon"])
        else:
            super().load_state_dict(state_dict)
        if self.aux_opt is not None and state_dict.get("aux_opt") is not None:
            self.aux_opt.load_state_dict(state_dict["aux_opt"])
        self.momentum = float(state_dict.get("momentum", self.momentum))
        self.ns_steps = int(state_dict.get("ns_steps", self.ns_steps))
        self.weight_decay = float(state_dict.get("weight_decay", self.weight_decay))


def build_optimizer(
    model: torch.nn.Module,
    name: str = "adamw",
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    betas: Tuple[float, float] = (0.9, 0.95),
    grokfast_alpha: float = 0.98,
    grokfast_lamb: float = 2.0,
    muon_aux_lr: Optional[float] = None,
) -> Optimizer:
    """Factory for pluggable AdamW / Grokfast / Muon optimizers over trainable parameters."""
    opt_name = name.strip().lower()
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    if not named:
        raise ValueError("No trainable parameters found when building optimizer.")

    if opt_name == "adamw":
        groups = _split_decay_params(named, weight_decay=weight_decay)
        return AdamW(groups, lr=lr, betas=betas)

    if opt_name == "grokfast":
        groups = _split_decay_params(named, weight_decay=weight_decay)
        return GrokfastAdamW(
            groups,
            lr=lr,
            betas=betas,
            weight_decay=weight_decay,
            grokfast_alpha=grokfast_alpha,
            grokfast_lamb=grokfast_lamb,
        )

    if opt_name == "muon":
        return MuonWithAuxAdamW(
            named_params=named,
            lr=lr,
            aux_lr=muon_aux_lr if muon_aux_lr is not None else lr * 0.2,
            weight_decay=weight_decay,
            betas=betas,
        )

    raise ValueError(f"Unsupported optimizer '{name}'. Expected one of: adamw, grokfast, muon.")


def build_cosine_scheduler(
    optimizer: Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.1,
) -> LambdaLR:
    """Linear warmup followed by cosine decay to `min_lr_ratio * lr`."""
    total_steps = max(1, int(total_steps))
    warmup_steps = max(0, min(int(warmup_steps), total_steps))

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, _lr_lambda)

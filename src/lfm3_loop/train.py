#!/usr/bin/env python3
"""Single-GPU Cloud Training Engine for LFM3-Omni-2B Recurrent-Depth Loop Adapters (RunPod-ready).

Features:
  - YAML-driven reproducible experiments (`configs/train_*.yaml`) with fixed seeds
    and dataset SHA-256 provenance logging.
  - BF16 mixed precision + non-reentrant gradient checkpointing on frozen base layers
    so 4k-8k multimodal batches at T=3 fit comfortably on 40-80 GB GPUs.
  - Multi-depth training (`train_depths: [2, 3]`) + held-out multi-depth validation
    reporting `NLL(T=1)`, `NLL(T=2)`, `NLL(T=3)`, and `ΔNLL(T=1 -> T)` for
    same-weights depth-scaling verification and best-checkpoint selection.
  - Pluggable optimizers (`adamw`, `grokfast`, `muon`) + live recurrence telemetry
    (`gate_mean`, `gate_open_frac`, `depth_attn_entropy`, `pass_rel_delta`).
  - Atomic checkpointing & seamless `--resume` for RunPod spot/on-demand pods.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import yaml
from torch.utils.data import DataLoader
from transformers import AutoModelForMultimodalLM, AutoProcessor, AutoTokenizer

from .config import LoopConfig
from .dataset import BucketBatchSampler, Lfm3MultimodalCollator, Lfm3ParquetDataset
from .modeling_loop import (
    Lfm3LoopedModelWrapper,
    attach_loop_adapter,
    get_adapter_state_dict,
    save_loop_adapter,
    snapshot_frozen_hashes,
    verify_frozen_hashes,
)
from .optimizers import build_cosine_scheduler, build_optimizer


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _move_batch(batch: Dict[str, Any], device: torch.device, dtype: torch.dtype) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            if v.is_floating_point():
                out[k] = v.to(device=device, dtype=dtype, non_blocking=True)
            else:
                out[k] = v.to(device=device, non_blocking=True)
        else:
            out[k] = v
    return out


@torch.no_grad()
def evaluate_multi_depth(
    model: torch.nn.Module,
    wrapper: Lfm3LoopedModelWrapper,
    val_loader: DataLoader,
    depths: List[int],
    device: torch.device,
    dtype: torch.dtype,
    max_val_batches: Optional[int] = None,
) -> Dict[str, float]:
    """Compute held-out validation NLL at T=1, T=2, T=3 on the exact same checkpoint."""
    was_training = model.training
    model.eval()
    prev_loops = wrapper.num_loops

    nll_by_t: Dict[int, float] = {}
    for t in depths:
        wrapper.set_num_loops(t)
        total_loss = 0.0
        total_tokens = 0
        for b_idx, raw_batch in enumerate(val_loader):
            if max_val_batches is not None and b_idx >= max_val_batches:
                break
            batch = _move_batch(raw_batch, device, dtype)
            n_sup = int((batch["labels"] != -100).sum().item())
            if n_sup == 0:
                continue
            with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
                out = model(**batch, use_cache=False)
            loss_val = float(out.loss.detach().float().item())
            if math.isfinite(loss_val):
                total_loss += loss_val * n_sup
                total_tokens += n_sup
        nll_by_t[t] = (total_loss / max(1, total_tokens)) if total_tokens > 0 else float("nan")

    wrapper.set_num_loops(prev_loops)
    if was_training:
        model.train()

    metrics: Dict[str, float] = {}
    for t, val in nll_by_t.items():
        metrics[f"val/nll_t{t}"] = round(val, 5)
    if 1 in nll_by_t:
        for t, val in nll_by_t.items():
            if t > 1:
                metrics[f"val/delta_nll_t1_to_t{t}"] = round(val - nll_by_t[1], 5)
    # Selection objective: average NLL over looped depths (T > 1), fallback to T=1
    loop_vals = [v for t, v in nll_by_t.items() if t > 1 and math.isfinite(v)]
    metrics["val/select_nll"] = round(sum(loop_vals) / len(loop_vals), 5) if loop_vals else nll_by_t.get(1, float("inf"))
    return metrics


def _save_atomic_checkpoint(
    ckpt_dir: Path,
    wrapper: Lfm3LoopedModelWrapper,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    step: int,
    epoch: int,
    best_val_nll: float,
    *,
    batch_offset: int = 0,
    depth_rng_state: Any = None,
    full_model: Optional[torch.nn.Module] = None,
) -> None:
    tmp_dir = ckpt_dir.parent / f".tmp_{ckpt_dir.name}_{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    save_loop_adapter(wrapper, tmp_dir)
    if full_model is not None and not wrapper.loop_cfg.freeze_base:
        trainable_base = {
            k: v.detach().cpu()
            for k, v in full_model.named_parameters()
            if v.requires_grad and "loop_bridge." not in k and "lora_" not in k
        }
        if trainable_base:
            torch.save(trainable_base, tmp_dir / "full_lm_weights.pt")
    rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    torch.save(
        {
            "step": step,
            "epoch": epoch,
            "batch_offset": int(batch_offset),
            "best_val_nll": best_val_nll,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng_cpu": torch.get_rng_state(),
            "rng_cuda": rng_cuda,
            "rng_python": random.getstate(),
            "depth_rng": depth_rng_state,
        },
        tmp_dir / "trainer_state.pt",
    )
    backup_dir = ckpt_dir.parent / f".old_{ckpt_dir.name}_{os.getpid()}"
    if ckpt_dir.exists():
        ckpt_dir.rename(backup_dir)
    tmp_dir.rename(ckpt_dir)
    if backup_dir.exists():
        shutil.rmtree(backup_dir, ignore_errors=True)


def _load_checkpoint(
    ckpt_dir: Path,
    wrapper: Lfm3LoopedModelWrapper,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    *,
    full_model: Optional[torch.nn.Module] = None,
) -> Dict[str, Any]:
    st_path = ckpt_dir / "loop_adapter.safetensors"
    pt_path = ckpt_dir / "loop_adapter.pt"
    if st_path.is_file():
        from safetensors.torch import load_file
        state = load_file(str(st_path))
    else:
        state = torch.load(pt_path, map_location="cpu", weights_only=True)

    bridge_state = {k[len("loop_bridge."):]: v for k, v in state.items() if k.startswith("loop_bridge.")}
    wrapper.loop_bridge.load_state_dict(bridge_state, strict=True)
    for idx, lora_mod in enumerate(wrapper.lora_manager.wrapped):
        for p_idx, p in enumerate(lora_mod.lora_A):
            p.data.copy_(state[f"lora.{idx}.A.{p_idx}"].to(device=p.device, dtype=p.dtype))
        for p_idx, p in enumerate(lora_mod.lora_B):
            p.data.copy_(state[f"lora.{idx}.B.{p_idx}"].to(device=p.device, dtype=p.dtype))

    full_w_path = ckpt_dir / "full_lm_weights.pt"
    if full_model is not None and not wrapper.loop_cfg.freeze_base and full_w_path.is_file():
        full_state = torch.load(full_w_path, map_location="cpu", weights_only=True)
        param_map = dict(full_model.named_parameters())
        for k, tensor in full_state.items():
            if k in param_map:
                param_map[k].data.copy_(tensor.to(device=param_map[k].device, dtype=param_map[k].dtype))

    tr_state = torch.load(ckpt_dir / "trainer_state.pt", map_location="cpu", weights_only=False)
    optimizer.load_state_dict(tr_state["optimizer"])
    scheduler.load_state_dict(tr_state["scheduler"])
    if "rng_cpu" in tr_state and tr_state["rng_cpu"] is not None:
        torch.set_rng_state(tr_state["rng_cpu"])
    if "rng_cuda" in tr_state and tr_state["rng_cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(tr_state["rng_cuda"])
    if "rng_python" in tr_state and tr_state["rng_python"] is not None:
        random.setstate(tr_state["rng_python"])
    return tr_state


def run_training(cfg: Dict[str, Any], resume: bool = False) -> Path:
    base_dir = Path(cfg.get("base_dir", ".")).resolve()
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    out_dir = Path(cfg["output_dir"])
    if not out_dir.is_absolute():
        out_dir = base_dir / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Record config + dataset provenance hashes
    prov: Dict[str, Any] = {"config": cfg}
    rep_path = base_dir / "data/processed_v1/dataset_report.json"
    train_shards = (cfg.get("data") or {}).get("train_shards") or []
    if train_shards:
        first_shard = Path(train_shards[0])
        if not first_shard.is_absolute():
            first_shard = base_dir / first_shard
        candidate = first_shard.parents[1] / "dataset_report.json"
        if candidate.is_file():
            rep_path = candidate
    if rep_path.is_file():
        prov["dataset_shards"] = json.loads(rep_path.read_text(encoding="utf-8")).get("shards", {})
    (out_dir / "run_provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype_name = str(cfg.get("dtype", "bfloat16" if device.type == "cuda" else "float32")).lower()
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype_name]

    model_path = Path(cfg.get("model_path", "models/LFM3-Omni-2B"))
    if not model_path.is_absolute():
        model_path = base_dir / model_path

    print(f"[Train] Loading {model_path} on {device} ({dtype}) ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    text_only = bool(cfg.get("text_only", False))
    processor = None if text_only else AutoProcessor.from_pretrained(str(model_path), trust_remote_code=True)
    # Disable HF Hub kernelization: transformers>=5.x otherwise attempts to load
    # `kernels-community/mamba-ssm` (`causal_conv1d_fn`) on `model.train()`, which
    # fails signature validation against LFM3's width-7 conv implementation.
    os.environ.setdefault("USE_HUB_KERNELS", "0")
    model = AutoModelForMultimodalLM.from_pretrained(
        str(model_path),
        trust_remote_code=True,
        dtype=dtype,
        use_kernels=False,
    ).to(device)

    # Attach recurrent-depth loop adapter (freezes all base + vision + audio weights)
    loop_cfg = LoopConfig.from_dict(cfg["loop"])
    wrapper = attach_loop_adapter(model, loop_cfg)

    if cfg.get("gradient_checkpointing", True) and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    total_p = sum(p.numel() for p in model.parameters())
    train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[Train] Bridge={loop_cfg.bridge_type} | Span=L{loop_cfg.loop_start}-L{loop_cfg.loop_end-1} | "
        f"LoRA={loop_cfg.use_lora} | Trainable={train_p:,} / {total_p:,} ({train_p*2/1024/1024:.2f} MB BF16)",
        flush=True,
    )

    # Build length-bucketed train & val DataLoaders
    data_cfg = cfg["data"]
    train_shards = [base_dir / p for p in data_cfg["train_shards"]]
    val_shards = [base_dir / p for p in data_cfg["val_shards"]]

    train_ds = Lfm3ParquetDataset(
        train_shards,
        base_dir=base_dir,
        max_samples=data_cfg.get("max_train_samples"),
        text_only=text_only,
        seed=seed,
    )
    val_ds = Lfm3ParquetDataset(
        val_shards,
        base_dir=base_dir,
        max_samples=data_cfg.get("max_val_samples", 256),
        text_only=text_only,
        seed=seed,
    )

    bucket_bs = data_cfg.get("bucket_batch_sizes", {"le_1k": 4, "1k_2k": 2, "2k_4k": 1, "4k_8k": 1})
    train_sampler = BucketBatchSampler(train_ds, bucket_batch_sizes=bucket_bs, shuffle=True, seed=seed)
    val_sampler = BucketBatchSampler(val_ds, bucket_batch_sizes={"le_1k": 2, "1k_2k": 1, "2k_4k": 1, "4k_8k": 1}, shuffle=False, seed=seed)

    collator = Lfm3MultimodalCollator(
        tokenizer=tokenizer,
        processor=processor,
        base_dir=base_dir,
        max_length=int(data_cfg.get("max_length", 8192)),
    )
    num_workers = int(data_cfg.get("num_workers", 2 if device.type == "cuda" else 0))
    loader_kwargs: Dict[str, Any] = {
        "batch_sampler": train_sampler,
        "collate_fn": collator,
        "num_workers": num_workers,
        "pin_memory": (device.type == "cuda"),
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = int(data_cfg.get("prefetch_factor", 2))
    train_loader = DataLoader(train_ds, **loader_kwargs)
    val_loader = DataLoader(val_ds, batch_sampler=val_sampler, collate_fn=collator, num_workers=0)

    # Optimizer & Cosine Scheduler
    tr_cfg = cfg["training"]
    grad_accum = max(1, int(tr_cfg.get("grad_accum_steps", 8)))
    epochs = int(tr_cfg.get("epochs", 1))
    max_steps_cfg = tr_cfg.get("max_steps")
    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    total_steps = int(max_steps_cfg) if max_steps_cfg else (epochs * steps_per_epoch)

    opt_cfg = cfg["optimizer"]
    raw_betas = opt_cfg.get("betas")
    opt_betas = (float(raw_betas[0]), float(raw_betas[1])) if raw_betas and len(raw_betas) == 2 else (0.9, 0.95)
    optimizer = build_optimizer(
        model,
        name=opt_cfg.get("name", "adamw"),
        lr=float(opt_cfg.get("lr", 3e-4)),
        weight_decay=float(opt_cfg.get("weight_decay", 0.01)),
        betas=opt_betas,
        grokfast_alpha=float(opt_cfg.get("grokfast_alpha", 0.98)),
        grokfast_lamb=float(opt_cfg.get("grokfast_lamb", 2.0)),
        muon_aux_lr=opt_cfg.get("muon_aux_lr"),
    )
    scheduler = build_cosine_scheduler(
        optimizer,
        warmup_steps=int(tr_cfg.get("warmup_steps", max(10, int(0.05 * total_steps)))),
        total_steps=total_steps,
        min_lr_ratio=float(tr_cfg.get("min_lr_ratio", 0.1)),
    )

    global_step = 0
    start_epoch = 0
    resume_batch_offset = 0
    best_val_nll = float("inf")
    latest_ckpt = out_dir / "latest_ckpt"
    best_dir = out_dir / "best_adapter"
    depth_rng = random.Random(seed + 1337)

    # Snapshot frozen tower/base hashes before step 0 for hard immutability verification
    frozen_hashes = snapshot_frozen_hashes(model)

    if resume and latest_ckpt.is_dir():
        st = _load_checkpoint(latest_ckpt, wrapper, optimizer, scheduler, full_model=model)
        global_step = int(st.get("step", 0))
        start_epoch = int(st.get("epoch", 0))
        resume_batch_offset = int(st.get("batch_offset", 0))
        best_val_nll = float(st.get("best_val_nll", float("inf")))
        if st.get("depth_rng") is not None:
            depth_rng.setstate(st["depth_rng"])
        print(
            f"[Train] Resumed from {latest_ckpt} at step={global_step}, epoch={start_epoch}, "
            f"batch_offset={resume_batch_offset}, best_val_nll={best_val_nll:.5f}",
            flush=True,
        )

    train_depths: List[int] = [int(x) for x in tr_cfg.get("train_depths", [2, 3])]
    eval_depths: List[int] = [int(x) for x in tr_cfg.get("eval_depths", [1, 2, 3])]
    log_every = max(1, int(tr_cfg.get("log_every", 10)))
    eval_every = int(tr_cfg.get("eval_every", 250))
    save_every = int(tr_cfg.get("save_every", 250))
    max_grad_norm = float(tr_cfg.get("max_grad_norm", 1.0))
    max_val_batches = tr_cfg.get("max_val_batches")
    abort_on_gate_collapse = bool(tr_cfg.get("abort_on_gate_collapse", False))
    gate_collapse_threshold = float(tr_cfg.get("gate_collapse_threshold", 0.05))
    gate_collapse_patience = max(1, int(tr_cfg.get("gate_collapse_patience", 5)))
    gate_collapse_min_step = int(tr_cfg.get("gate_collapse_min_step", 250))
    gate_collapse_streak = 0

    metrics_path = out_dir / "metrics.jsonl"

    model.train()
    optimizer.zero_grad(set_to_none=True)
    accum_loss = 0.0
    accum_tokens = 0
    micro_in_step = 0
    t_step = time.perf_counter()

    def _finish_optimizer_step(cur_epoch: int, cur_batch_idx: int, depth_t: int) -> None:
        nonlocal global_step, best_val_nll, accum_loss, accum_tokens, micro_in_step, t_step, gate_collapse_streak
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                max_grad_norm,
            ).item()
        )
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        global_step += 1

        avg_loss = accum_loss / float(max(1, micro_in_step))
        dt = max(1e-6, time.perf_counter() - t_step)
        tok_s = accum_tokens / dt

        if global_step % log_every == 0 or global_step == 1:
            rec: Dict[str, Any] = {
                "step": global_step,
                "epoch": cur_epoch,
                "train/loss": round(avg_loss, 5),
                "train/grad_norm": round(grad_norm, 4),
                "train/lr": optimizer.param_groups[0]["lr"],
                "train/tok_per_sec": round(tok_s, 1),
                "train/last_depth": depth_t,
            }
            if len(optimizer.param_groups) > 1:
                rec["train/aux_lr"] = optimizer.param_groups[1]["lr"]
            if wrapper.last_telemetry is not None:
                rec.update(wrapper.last_telemetry.to_flat_dict())
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(
                f"[step {global_step:05d}/{total_steps}] loss={avg_loss:.4f} | gnorm={grad_norm:.3f} | "
                f"lr={rec['train/lr']:.2e} | T={depth_t} | {tok_s:.0f} tok/s",
                flush=True,
            )

            # Optional gate-collapse kill-switch (prevents wasting L40S hours on no-op gates)
            if (
                abort_on_gate_collapse
                and global_step >= gate_collapse_min_step
                and wrapper.last_telemetry is not None
                and wrapper.last_telemetry.gate_means
            ):
                min_gate = min(wrapper.last_telemetry.gate_means)
                if min_gate < gate_collapse_threshold:
                    gate_collapse_streak += 1
                    print(
                        f"[WARN] Gate collapse check {gate_collapse_streak}/{gate_collapse_patience}: "
                        f"min_gate={min_gate:.4f} < {gate_collapse_threshold} at step {global_step} (T={depth_t})",
                        flush=True,
                    )
                    if gate_collapse_streak >= gate_collapse_patience:
                        abort_rec = {
                            "step": global_step,
                            "event": "gate_collapse_abort",
                            "min_gate": round(min_gate, 6),
                            "threshold": gate_collapse_threshold,
                            "streak": gate_collapse_streak,
                            "depth": depth_t,
                        }
                        with metrics_path.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(abort_rec) + "\n")
                        _save_atomic_checkpoint(
                            latest_ckpt,
                            wrapper,
                            optimizer,
                            scheduler,
                            global_step,
                            cur_epoch,
                            best_val_nll,
                            batch_offset=cur_batch_idx + 1,
                            depth_rng_state=depth_rng.getstate(),
                            full_model=model,
                        )
                        raise RuntimeError(
                            f"Aborting run due to persistent gate collapse: min_gate={min_gate:.4f} "
                            f"< {gate_collapse_threshold} for {gate_collapse_streak} logged steps."
                        )
                else:
                    gate_collapse_streak = 0

        accum_loss = 0.0
        accum_tokens = 0
        micro_in_step = 0
        t_step = time.perf_counter()

        if eval_every > 0 and (global_step % eval_every == 0 or global_step == total_steps):
            val_m = evaluate_multi_depth(
                model, wrapper, val_loader, eval_depths, device, dtype, max_val_batches=max_val_batches
            )
            val_m["step"] = global_step
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(val_m) + "\n")
            print(f"[eval step {global_step:05d}] {json.dumps(val_m)}", flush=True)
            sel = val_m["val/select_nll"]
            if math.isfinite(sel) and sel < best_val_nll:
                best_val_nll = sel
                _save_best_checkpoint()
                print(f"   -> New best adapter saved to {best_dir} (select_nll={best_val_nll:.5f})", flush=True)

        if save_every > 0 and (global_step % save_every == 0 or global_step == total_steps):
            _save_atomic_checkpoint(
                latest_ckpt,
                wrapper,
                optimizer,
                scheduler,
                global_step,
                cur_epoch,
                best_val_nll,
                batch_offset=cur_batch_idx + 1,
                depth_rng_state=depth_rng.getstate(),
                full_model=model,
            )

    def _save_best_checkpoint() -> None:
        save_loop_adapter(wrapper, best_dir)
        if not wrapper.loop_cfg.freeze_base:
            trainable_base = {
                k: v.detach().cpu()
                for k, v in model.named_parameters()
                if v.requires_grad and "loop_bridge." not in k and "lora_" not in k
            }
            if trainable_base:
                torch.save(trainable_base, best_dir / "full_lm_weights.pt")

    last_depth_t = train_depths[0]
    last_epoch = start_epoch
    last_resume_offset = resume_batch_offset
    for epoch in range(start_epoch, epochs):
        last_epoch = epoch
        train_sampler.set_epoch(epoch)
        skip_until = resume_batch_offset if epoch == start_epoch else 0
        last_b_idx = -1
        for b_idx, raw_batch in enumerate(train_loader):
            if b_idx < skip_until:
                continue
            if global_step >= total_steps:
                break
            last_b_idx = b_idx
            last_resume_offset = b_idx + 1

            batch = _move_batch(raw_batch, device, dtype)
            n_sup = int((batch["labels"] != -100).sum().item())
            if n_sup == 0:
                continue

            depth_t = depth_rng.choice(train_depths)
            last_depth_t = depth_t
            wrapper.set_num_loops(depth_t)

            with torch.amp.autocast(device_type=device.type, dtype=dtype, enabled=(device.type == "cuda")):
                out = model(**batch, use_cache=False)
                loss = out.loss / float(grad_accum)

            loss.backward()
            accum_loss += float(out.loss.detach().float().item())
            accum_tokens += int(batch["attention_mask"].sum().item())
            micro_in_step += 1

            if micro_in_step < grad_accum:
                continue

            _finish_optimizer_step(epoch, b_idx, depth_t)

        # Flush partial tail accumulation cleanly at epoch boundary so grads never leak
        if micro_in_step > 0 and global_step < total_steps:
            scale = float(grad_accum) / float(micro_in_step)
            for p in model.parameters():
                if p.requires_grad and p.grad is not None:
                    p.grad.mul_(scale)
            _finish_optimizer_step(epoch, max(0, last_b_idx), last_depth_t)

        if global_step >= total_steps:
            break

    # Verify frozen audio/vision/base tensors remained bit-for-bit identical
    verify_frozen_hashes(model, frozen_hashes)

    # Final save if not already saved (includes full_lm_weights.pt for Stage 2 Full SFT)
    if not best_dir.exists():
        _save_best_checkpoint()
    finished_all_epochs = global_step < total_steps or (last_epoch + 1 >= epochs and last_resume_offset >= len(train_loader))
    _save_atomic_checkpoint(
        latest_ckpt,
        wrapper,
        optimizer,
        scheduler,
        global_step,
        epochs if finished_all_epochs else last_epoch,
        best_val_nll,
        batch_offset=0 if finished_all_epochs else last_resume_offset,
        depth_rng_state=depth_rng.getstate(),
        full_model=model,
    )
    print(f"[Train] Done! Best adapter -> {best_dir} (best_val_nll={best_val_nll:.5f})", flush=True)
    return best_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Train LFM3-Omni-2B Recurrent-Depth Loop Adapter.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML training config.")
    parser.add_argument("--resume", action="store_true", help="Resume from latest_ckpt if present.")
    parser.add_argument("--base-dir", type=Path, default=None, help="Override cfg['base_dir'] (e.g. /dev/shm staging dir).")
    parser.add_argument("--model-path", type=Path, default=None, help="Override cfg['model_path'].")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override cfg['output_dir'].")
    parser.add_argument("--num-workers", type=int, default=None, help="Override cfg['data']['num_workers'].")
    parser.add_argument("--max-steps", type=int, default=None, help="Override cfg['training']['max_steps'].")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.base_dir is not None:
        cfg["base_dir"] = str(args.base_dir)
    if args.model_path is not None:
        cfg["model_path"] = str(args.model_path)
    if args.output_dir is not None:
        cfg["output_dir"] = str(args.output_dir)
    if args.num_workers is not None:
        cfg.setdefault("data", {})["num_workers"] = int(args.num_workers)
    if args.max_steps is not None and args.max_steps > 0:
        cfg.setdefault("training", {})["max_steps"] = int(args.max_steps)

    run_training(cfg, resume=args.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

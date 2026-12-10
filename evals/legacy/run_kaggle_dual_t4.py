#!/usr/bin/env python3
"""
One-command Dual-T4 Kaggle (or multi-GPU) benchmark orchestrator for LFM3-Omni-2B.

Handles Kaggle filesystem quirks automatically:
  - /kaggle/input/* is READ-ONLY: --bench-dir symlinks data/benchmarks, and
    --resume-from copies prior .jsonl checkpoints into writable /kaggle/working/runs/<run-name>
  - /kaggle/working is READ-WRITE (20 GB persisted notebook output): default --output-dir on Kaggle
  - /tmp is ephemeral scratch: HF_HOME=/tmp/hf_cache so model downloads don't eat /kaggle/working quota

Spawns one independent model replica per GPU (data-parallel, zero PCIe sync overhead):
  GPU 0 -> http://127.0.0.1:8090
  GPU 1 -> http://127.0.0.1:8091

Usage (Kaggle Dual T4 notebook):
  !python evals/run_kaggle_dual_t4.py \
      --model-path LiquidAI/LFM3-Omni-2B \
      --loop-adapter /kaggle/input/my-loop-ckpt \
      --loop-steps 3 \
      --bench-dir /kaggle/input/friday-benchmarks/benchmarks \
      --compare-to /kaggle/input/friday-benchmarks/baseline_bf16_summary.json \
      --run-name loop_m3_T3 \
      --limit 200
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def is_kaggle() -> bool:
    return Path("/kaggle/working").exists()


def detect_gpu_count() -> int:
    try:
        import torch

        return int(torch.cuda.device_count())
    except Exception:
        return 0


def wait_for_health(url: str, proc: subprocess.Popen[bytes], timeout_sec: int = 300) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_sec:
        if proc.poll() is not None:
            raise RuntimeError(f"Server for {url} exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=3) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2.0)
    raise TimeoutError(f"Timed out waiting for {url}/health after {timeout_sec}s")


def link_bench_dir(bench_dir: str) -> None:
    src = Path(bench_dir).resolve()
    if not src.exists():
        raise FileNotFoundError(f"--bench-dir does not exist: {src}")
    dst = Path.cwd() / "data/benchmarks"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        if dst.resolve() == src:
            return
        dst.unlink()
    elif dst.exists():
        print(f"[ORCH] Using existing {dst} (ignoring --bench-dir {src})")
        return
    dst.symlink_to(src)
    print(f"[ORCH] Symlinked {dst} -> {src}")


def seed_resume_dir(resume_from: str, run_dir: Path) -> None:
    src = Path(resume_from)
    if not src.exists():
        raise FileNotFoundError(f"--resume-from does not exist: {src}")
    run_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for f in src.iterdir():
        if f.is_file() and (f.suffix == ".jsonl" or f.name == "summary.json"):
            dst = run_dir / f.name
            if not dst.exists():
                shutil.copy2(f, dst)
                copied += 1
    print(f"[ORCH] Copied {copied} checkpoint file(s) from {src} -> {run_dir}")


def main() -> int:
    default_out = "/kaggle/working/runs" if is_kaggle() else "runs"
    parser = argparse.ArgumentParser(description="Kaggle Dual-T4 data-parallel benchmark orchestrator")
    parser.add_argument("--model-path", type=str, default="LiquidAI/LFM3-Omni-2B")
    parser.add_argument("--loop-adapter", type=str, default="")
    parser.add_argument("--loop-steps", type=int, default=1)
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "fp16", "bf16", "fp32"])
    parser.add_argument("--run-name", type=str, default="kaggle_eval")
    parser.add_argument("--output-dir", type=str, default=default_out, help="Writable output root (auto: /kaggle/working/runs on Kaggle)")
    parser.add_argument("--bench-dir", type=str, default="", help="Read-only benchmark dir (e.g. /kaggle/input/friday-benchmarks/benchmarks)")
    parser.add_argument("--resume-from", type=str, default="", help="Optional read-only prior run dir to copy checkpoints from before resuming")
    parser.add_argument("--only", type=str, default="")
    parser.add_argument("--limit", type=int, default=0, help="0 = full 100%%, >0 = stratified cap per benchmark")
    parser.add_argument("--base-port", type=int, default=8090)
    parser.add_argument("--gpus", type=int, default=0, help="0 = auto-detect all visible GPUs")
    parser.add_argument("--compare-to", type=str, default="runs/baseline_bf16/summary.json")
    args = parser.parse_args()

    # Keep HuggingFace model downloads in /tmp on Kaggle so /kaggle/working (20 GB output cap) stays clean
    if is_kaggle() and "HF_HOME" not in os.environ:
        os.environ["HF_HOME"] = "/tmp/hf_cache"
        print("[ORCH] Kaggle detected -> HF_HOME=/tmp/hf_cache, output_dir=" + args.output_dir)

    if args.bench_dir:
        link_bench_dir(args.bench_dir)

    run_dir = Path(args.output_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.resume_from:
        seed_resume_dir(args.resume_from, run_dir)

    n_gpus = args.gpus if args.gpus > 0 else max(1, detect_gpu_count())
    print(f"[ORCH] Launching {n_gpus} independent LFM3 server replica(s) | T={args.loop_steps} | dtype={args.dtype}")

    procs: list[subprocess.Popen[bytes]] = []
    urls: list[str] = []
    try:
        for gpu_idx in range(n_gpus):
            port = args.base_port + gpu_idx
            url = f"http://127.0.0.1:{port}"
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
            cmd = [
                sys.executable,
                "evals/serve_lfm3_loop.py",
                "--model-path",
                args.model_path,
                "--loop-steps",
                str(args.loop_steps),
                "--dtype",
                args.dtype,
                "--port",
                str(port),
            ]
            if args.loop_adapter:
                cmd += ["--loop-adapter", args.loop_adapter]
            log_path = run_dir / f"server_gpu{gpu_idx}.log"
            log_f = log_path.open("wb")
            p = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
            procs.append(p)
            urls.append(url)
            print(f"[ORCH] Started GPU {gpu_idx} -> {url} (pid={p.pid}, log={log_path})")

        for url, p in zip(urls, procs):
            print(f"[ORCH] Waiting for {url}/health ...")
            wait_for_health(url, p)
            print(f"[ORCH] {url} is healthy!")

        bench_cmd = [
            sys.executable,
            "evals/run_benchmarks.py",
            "--base-url",
            ",".join(urls),
            "--run-name",
            args.run_name,
            "--output-dir",
            args.output_dir,
            "--limit",
            str(args.limit),
            "--workers",
            str(n_gpus),
        ]
        if args.only:
            bench_cmd += ["--only", args.only]
        if args.compare_to and Path(args.compare_to).exists():
            bench_cmd += ["--compare-to", args.compare_to]

        print(f"[ORCH] Running: {' '.join(bench_cmd)}")
        rc = subprocess.call(bench_cmd)
        print(f"[ORCH] Saved outputs in {run_dir}")
        return int(rc)
    finally:
        print("[ORCH] Shutting down GPU servers ...")
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
High-throughput OpenAI-compatible HTTP & in-process batched inference engine for LFM3-Omni-2B
(and Milestone 2/3 recurrent-depth looped checkpoints).

Key optimizations:
  - Vectorized batched generation with active-row compaction (`lfm3_loop.fast_generate`)
  - Eval-mode telemetry gating (zero per-token CUDA sync stalls at T >= 2)
  - Left-padded multimodal batching (text, variable-resolution images, variable-length audio)
  - Automatic CUDA OOM backoff (halves micro-batch cleanly on OOM)
  - Dynamic HTTP micro-batcher (`MicroBatcher`) coalescing concurrent requests by modality
  - In-memory depth switching (`engine.set_loop_steps(T)`) for single-load T=1/2/3 sweeps

Usage:
  CUDA_VISIBLE_DEVICES=0 python evals/serve_lfm3_loop.py \
      --model-path LiquidAI/LFM3-Omni-2B --port 8090 --loop-steps 2 \
      --max-batch-size 64 --vision-batch-size 24
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import io
import json
import os
import queue
import sys
import threading
import time
import wave
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForMultimodalLM, AutoProcessor

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from lfm3_loop.fast_generate import (  # noqa: E402
    _get_backbone_and_lm,
    check_lfm3_triton_conv_available,
    configure_fast_cuda_backend,
    fast_batched_generate,
    run_with_oom_backoff,
)


def select_dtype(dtype_arg: str) -> torch.dtype:
    if dtype_arg == "fp16":
        return torch.float16
    if dtype_arg == "bf16":
        return torch.bfloat16
    if dtype_arg == "fp32":
        return torch.float32
    # auto: T4 (sm_75) lacks native bf16 Tensor Cores -> use fp16; Ampere/Ada/Hopper -> bf16
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(0)
        return torch.bfloat16 if major >= 8 else torch.float16
    return torch.float32


def decode_data_url_image(url: str) -> Image.Image:
    if url.startswith("data:"):
        _, b64 = url.split(",", 1)
        raw = base64.b64decode(b64)
        return Image.open(io.BytesIO(raw)).convert("RGB")
    return Image.open(url).convert("RGB")


def split_thinking(text: str) -> tuple[str, str]:
    """Split optional <think>...</think> reasoning from final assistant content."""
    if not text:
        return "", ""
    if "</think>" in text:
        reasoning, content = text.rsplit("</think>", 1)
        reasoning = reasoning.replace("<think>", "").strip()
        return reasoning, content.strip()
    return "", text


def decode_wav_bytes(raw: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(raw), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if sw == 2:
        arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        arr = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    if nch > 1:
        arr = arr.reshape(-1, nch).mean(axis=1)
    return arr, sr


def decode_wav_b64(b64: str) -> tuple[np.ndarray, int]:
    return decode_wav_bytes(base64.b64decode(b64))


def convert_openai_messages(
    messages: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[Image.Image], list[tuple[np.ndarray, int]]]:
    """Convert OpenAI chat messages into HF processor conversation + extracted images/audio."""
    hf_msgs: list[dict[str, Any]] = []
    images: list[Image.Image] = []
    audios: list[tuple[np.ndarray, int]] = []

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if isinstance(content, str):
            hf_msgs.append({"role": role, "content": [{"type": "text", "text": content}]})
            continue
        parts: list[dict[str, Any]] = []
        for item in content or []:
            itype = item.get("type")
            if itype == "text":
                parts.append({"type": "text", "text": item.get("text", "")})
            elif itype == "image_url":
                url = (item.get("image_url") or {}).get("url", "")
                if url:
                    images.append(decode_data_url_image(url))
                    parts.append({"type": "image"})
            elif itype == "image":
                # Direct in-process PIL image (no JPEG/base64 round-trip)
                img = item.get("image")
                if img is not None:
                    images.append(img)
                parts.append({"type": "image"})
            elif itype == "input_audio":
                aud = item.get("input_audio") or {}
                if aud.get("data"):
                    audios.append(decode_wav_b64(aud["data"]))
                    parts.append({"type": "audio"})
            elif itype == "audio":
                # Direct in-process (np.ndarray, sampling_rate)
                arr = item.get("audio")
                sr = int(item.get("sampling_rate") or 16000)
                if arr is not None:
                    audios.append((arr, sr))
                parts.append({"type": "audio"})
        hf_msgs.append({"role": role, "content": parts})
    return hf_msgs, images, audios


def attach_loop_adapter(model: Any, adapter_path: str, loop_steps: int) -> tuple[Any, Any]:
    """Loads a Milestone 2/3 recurrent-depth loop adapter and configures recurrent depth T."""
    if not adapter_path:
        if loop_steps != 1:
            print(
                f"[WARN] --loop-steps={loop_steps} requested without --loop-adapter; running base T=1.",
                file=sys.stderr,
            )
        return model, None

    from lfm3_loop.modeling_loop import load_loop_adapter

    wrapper = load_loop_adapter(model, Path(adapter_path))
    wrapper.set_num_loops(int(loop_steps))
    print(
        f"[ENGINE] Loaded loop adapter from {adapter_path} | "
        f"bridge={wrapper.loop_cfg.bridge_type} | T={wrapper.num_loops}"
    )
    return model, wrapper


@dataclass
class PreparedRequest:
    """CPU-preprocessed request ready to be batched on GPU."""

    prompt_text: str
    images: list[Image.Image]
    audios: list[tuple[np.ndarray, int]]
    modality: str  # "text" | "image" | "audio"
    max_tokens: int
    temperature: float


class LFM3Engine:
    """High-throughput batched inference engine for LFM3-Omni-2B (+ Looped Adapters)."""

    def __init__(
        self,
        model_path: str,
        dtype: torch.dtype,
        adapter_path: str = "",
        loop_steps: int = 1,
        model_id: str = "lfm3-omni-2b",
        attn_implementation: str = "sdpa",
        compile_model: bool = False,
    ) -> None:
        self.model_id = model_id
        self.adapter_path = adapter_path
        self.loop_steps = int(loop_steps)
        self.lock = threading.Lock()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        configure_fast_cuda_backend()

        print(
            f"[ENGINE] Loading {model_path} on {self.device} ({dtype}) | "
            f"loop_steps={self.loop_steps} | attn={attn_implementation} | compile={compile_model} ..."
        )
        t0 = time.time()
        os.environ.setdefault("USE_HUB_KERNELS", "0")
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        # Left-padding is required for batched autoregressive generation
        self.processor.tokenizer.padding_side = "left"
        if self.processor.tokenizer.pad_token_id is None:
            self.processor.tokenizer.pad_token_id = self.processor.tokenizer.eos_token_id

        load_kwargs: dict[str, Any] = {
            "dtype": dtype,
            "trust_remote_code": True,
            "use_kernels": False,
        }
        if attn_implementation:
            load_kwargs["attn_implementation"] = attn_implementation
        try:
            self.model = AutoModelForMultimodalLM.from_pretrained(model_path, **load_kwargs).to(self.device)
        except TypeError:
            load_kwargs.pop("attn_implementation", None)
            self.model = AutoModelForMultimodalLM.from_pretrained(model_path, **load_kwargs).to(self.device)

        self.model, self.wrapper = attach_loop_adapter(self.model, adapter_path, self.loop_steps)
        self.model.eval()

        triton_conv = check_lfm3_triton_conv_available(self.model)
        if compile_model and self.device == "cuda":
            try:
                _, decode_lm, _ = _get_backbone_and_lm(self.model)
                compiled = torch.compile(decode_lm, dynamic=True)
                if hasattr(self.model, "model") and hasattr(self.model.model, "language_model"):
                    self.model.model.language_model = compiled
                elif hasattr(self.model, "model"):
                    self.model.model = compiled
                print("[ENGINE] torch.compile(dynamic=True) enabled on language_model.")
            except Exception as exc:
                print(f"[WARN] torch.compile failed ({exc}); falling back to eager.", file=sys.stderr)

        print(f"[ENGINE] Ready in {time.time() - t0:.1f}s | triton_conv7={triton_conv}")

    def set_loop_steps(self, loop_steps: int) -> None:
        """Switch recurrent depth T in-memory without reloading model weights."""
        t = int(loop_steps)
        with self.lock:
            self.loop_steps = t
            if self.wrapper is not None:
                self.wrapper.set_num_loops(t)
                print(f"[ENGINE] Switched recurrent depth -> T={t} (in-memory)")
            elif t != 1:
                print(
                    f"[WARN] set_loop_steps({t}) called without loop adapter; running base T=1.",
                    file=sys.stderr,
                )

    def prepare_request(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> PreparedRequest:
        """CPU-only preprocessing (safe to run concurrently across worker threads)."""
        hf_msgs, images, audios = convert_openai_messages(messages)
        template_kwargs: dict[str, Any] = {"add_generation_prompt": True, "tokenize": False}
        if tools:
            template_kwargs["tools"] = tools
        prompt_text = self.processor.apply_chat_template(hf_msgs, **template_kwargs)
        if audios:
            modality = "audio"
        elif images:
            modality = "image"
        else:
            modality = "text"
        return PreparedRequest(
            prompt_text=prompt_text,
            images=images,
            audios=audios,
            modality=modality,
            max_tokens=max(1, int(max_tokens)),
            temperature=float(temperature),
        )

    def _run_gpu_batch(self, batch: Sequence[PreparedRequest]) -> list[dict[str, Any]]:
        """Execute one homogeneous-modality batch on GPU with left-padding and compaction."""
        t0 = time.time()
        texts = [req.prompt_text for req in batch]
        proc_kwargs: dict[str, Any] = {
            "text": texts,
            "padding": True,
            "return_tensors": "pt",
        }
        all_images = [img for req in batch for img in req.images]
        all_audios = [a for req in batch for a in req.audios]
        if all_images:
            proc_kwargs["images"] = all_images
        if all_audios:
            proc_kwargs["audio"] = [a[0] for a in all_audios]
            proc_kwargs["sampling_rate"] = all_audios[0][1]

        inputs = self.processor(**proc_kwargs)
        inputs = {k: v.to(self.device, non_blocking=True) if hasattr(v, "to") else v for k, v in inputs.items()}

        row_max_tokens = [req.max_tokens for req in batch]
        # Batch shares temperature (MicroBatcher & direct runner group by temperature)
        temperature = batch[0].temperature

        results = fast_batched_generate(
            self.model,
            inputs,
            max_new_tokens=row_max_tokens,
            temperature=temperature,
        )
        decoded = self.processor.tokenizer.batch_decode(
            [r.token_ids for r in results], skip_special_tokens=True
        )
        elapsed = time.time() - t0
        per_item_lat = round(elapsed / max(1, len(batch)), 3)

        out: list[dict[str, Any]] = []
        for r, text in zip(results, decoded):
            reasoning, content = split_thinking(text)
            out.append(
                {
                    "content": content,
                    "reasoning": reasoning,
                    "tool_calls": [],
                    "finish_reason": r.finish_reason,
                    "truncated": r.finish_reason == "length",
                    "prompt_tokens": r.prompt_tokens,
                    "completion_tokens": r.completion_tokens,
                    "latency_sec": per_item_lat,
                }
            )
        return out

    def generate_batch_prepared(self, batch: Sequence[PreparedRequest]) -> list[dict[str, Any]]:
        """Thread-safe GPU execution with automatic CUDA OOM backoff."""
        if not batch:
            return []
        with self.lock:
            return run_with_oom_backoff(batch, self._run_gpu_batch)

    def format_openai_response(self, res: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": f"chatcmpl-{int(time.time() * 1000)}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": res["content"]},
                    "finish_reason": res["finish_reason"],
                }
            ],
            "usage": {
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
            },
        }

    def generate(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Single-request OpenAI completion (used when micro-batcher is bypassed)."""
        req = self.prepare_request(
            messages=payload.get("messages") or [],
            tools=payload.get("tools") or None,
            max_tokens=int(payload.get("max_tokens") or 1024),
            temperature=float(payload.get("temperature") or 0.0),
        )
        res = self.generate_batch_prepared([req])[0]
        return self.format_openai_response(res)


class MicroBatcher:
    """Dynamic HTTP request coalescer grouping concurrent requests by (modality, temperature)."""

    def __init__(
        self,
        engine: LFM3Engine,
        max_batch_size: int = 64,
        vision_batch_size: int = 24,
        audio_batch_size: int = 16,
        batch_wait_ms: float = 25.0,
    ) -> None:
        self.engine = engine
        self.limits = {
            "text": max(1, int(max_batch_size)),
            "image": max(1, int(vision_batch_size)),
            "audio": max(1, int(audio_batch_size)),
        }
        self.batch_wait_sec = max(0.001, float(batch_wait_ms) / 1000.0)
        self._queue: queue.Queue[tuple[PreparedRequest, concurrent.futures.Future] | None] = queue.Queue()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="lfm3-microbatcher", daemon=True)
        self._thread.start()

    def submit(self, payload: dict[str, Any]) -> dict[str, Any]:
        # Preprocess on the HTTP handler thread so CPU image/audio decode runs in parallel
        req = self.engine.prepare_request(
            messages=payload.get("messages") or [],
            tools=payload.get("tools") or None,
            max_tokens=int(payload.get("max_tokens") or 1024),
            temperature=float(payload.get("temperature") or 0.0),
        )
        fut: concurrent.futures.Future = concurrent.futures.Future()
        self._queue.put((req, fut))
        res = fut.result()
        return self.engine.format_openai_response(res)

    def stop(self) -> None:
        self._stop.set()
        self._queue.put(None)
        self._thread.join(timeout=5.0)

    def _loop(self) -> None:
        pending: list[tuple[PreparedRequest, concurrent.futures.Future]] = []
        while not self._stop.is_set():
            if not pending:
                item = self._queue.get()
                if item is None:
                    break
                pending.append(item)

            # Coalesce additional arriving requests up to the modality limit or wait deadline
            first_req = pending[0][0]
            key = (first_req.modality, round(first_req.temperature, 4))
            limit = self.limits.get(first_req.modality, 16)
            deadline = time.monotonic() + self.batch_wait_sec

            batch: list[tuple[PreparedRequest, concurrent.futures.Future]] = []
            deferred: list[tuple[PreparedRequest, concurrent.futures.Future]] = []
            for p_item in pending:
                p_key = (p_item[0].modality, round(p_item[0].temperature, 4))
                if p_key == key and len(batch) < limit:
                    batch.append(p_item)
                else:
                    deferred.append(p_item)
            pending = deferred

            while len(batch) < limit:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                try:
                    nxt = self._queue.get(timeout=rem)
                except queue.Empty:
                    break
                if nxt is None:
                    self._stop.set()
                    break
                n_key = (nxt[0].modality, round(nxt[0].temperature, 4))
                if n_key == key:
                    batch.append(nxt)
                else:
                    pending.append(nxt)

            try:
                results = self.engine.generate_batch_prepared([b[0] for b in batch])
                for (_, fut), res in zip(batch, results):
                    if not fut.done():
                        fut.set_result(res)
            except Exception as exc:
                for _, fut in batch:
                    if not fut.done():
                        fut.set_exception(exc)


def make_handler(engine: LFM3Engine, batcher: MicroBatcher | None = None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/health":
                self._send_json(200, {"status": "ok", "model": engine.model_id, "loop_steps": engine.loop_steps})
            elif self.path.rstrip("/") in ("/v1/models", "/models"):
                self._send_json(200, {"object": "list", "data": [{"id": engine.model_id, "object": "model"}]})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if self.path.rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": "not found"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
                resp = batcher.submit(payload) if batcher is not None else engine.generate(payload)
                self._send_json(200, resp)
            except Exception as exc:
                self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description="High-throughput OpenAI-compatible server for LFM3-Omni-2B")
    parser.add_argument("--model-path", type=str, default="LiquidAI/LFM3-Omni-2B")
    parser.add_argument("--loop-adapter", type=str, default="", help="Optional Milestone 2/3 loop adapter checkpoint")
    parser.add_argument("--loop-steps", type=int, default=1, help="Recurrent depth T (1, 2, or 3)")
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "fp16", "bf16", "fp32"])
    parser.add_argument("--attn-implementation", type=str, default="sdpa", help="Attention backend (sdpa, eager, flash_attention_2)")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile(dynamic=True) on language_model")
    parser.add_argument("--max-batch-size", type=int, default=64, help="Max micro-batch size for text requests")
    parser.add_argument("--vision-batch-size", type=int, default=24, help="Max micro-batch size for image requests")
    parser.add_argument("--audio-batch-size", type=int, default=16, help="Max micro-batch size for audio requests")
    parser.add_argument("--batch-wait-ms", type=float, default=25.0, help="Coalescing window in ms for micro-batching")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--model-id", type=str, default="lfm3-omni-2b")
    args = parser.parse_args()

    engine = LFM3Engine(
        model_path=args.model_path,
        dtype=select_dtype(args.dtype),
        adapter_path=args.loop_adapter,
        loop_steps=args.loop_steps,
        model_id=args.model_id,
        attn_implementation=args.attn_implementation,
        compile_model=args.compile,
    )
    batcher = MicroBatcher(
        engine=engine,
        max_batch_size=args.max_batch_size,
        vision_batch_size=args.vision_batch_size,
        audio_batch_size=args.audio_batch_size,
        batch_wait_ms=args.batch_wait_ms,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine, batcher))
    print(
        f"[SERVER] Listening on http://{args.host}:{args.port} | "
        f"batch(text={args.max_batch_size}, vision={args.vision_batch_size}, audio={args.audio_batch_size})"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        batcher.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
Resumable, OpenAI-API-compatible BF16 Benchmark Runner for LFM3-Omni-2B.

Evaluates all 15 downloaded Tier 1 + Tier 2 public benchmarks against a running
llama-server (or any OpenAI-compatible server, including future looped PyTorch servers),
saving per-sample JSONL checkpoints so long local runs can pause and resume with zero loss.

Usage:
  python evals/run_benchmarks.py --base-url http://127.0.0.1:8089 --run-name baseline_bf16
  python evals/run_benchmarks.py --only gsm8k,humaneval_plus --limit 20
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import io
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image


class FatalAPIError(RuntimeError):
    """Raised on non-recoverable API errors (401/402/403/404) so the run stops cleanly without polluting checkpoints."""


# =========================================================================
# HTTP Client for OpenAI-compatible /v1/chat/completions (stdlib only)
# =========================================================================

class EndpointPool:
    """Thread-safe round-robin pool over one or more comma-separated OpenAI-compatible base URLs."""

    def __init__(self, base_urls: list[str]) -> None:
        self.urls = [u.strip().rstrip("/") for u in base_urls if u.strip()]
        if not self.urls:
            raise ValueError("At least one base URL is required")
        self._lock = threading.Lock()
        self._idx = 0

    def next_url(self) -> str:
        if len(self.urls) == 1:
            return self.urls[0]
        with self._lock:
            u = self.urls[self._idx % len(self.urls)]
            self._idx += 1
            return u


def chat_completions_url(base_url: str) -> str:
    b = base_url.rstrip("/")
    return f"{b}/chat/completions" if b.endswith("/v1") else f"{b}/v1/chat/completions"


def models_url(base_url: str) -> str:
    b = base_url.rstrip("/")
    return f"{b}/models" if b.endswith("/v1") else f"{b}/v1/models"


def chat_complete(
    base_url: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    timeout: int = 180,
    model: str = "lfm3-omni-2b",
    api_key: str = "",
    max_retries: int = 5,
) -> dict[str, Any]:
    url = chat_completions_url(base_url)
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if tools:
        payload["tools"] = tools

    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            latency = time.time() - t0
            break
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            if exc.code in (401, 402, 403, 404):
                raise FatalAPIError(f"HTTP {exc.code}: {err_body}") from exc
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    wait = float(retry_after) if retry_after else min(30.0, (1.5 ** attempt) + random.uniform(0.2, 1.0))
                except ValueError:
                    wait = min(30.0, (1.5 ** attempt) + random.uniform(0.2, 1.0))
                time.sleep(wait)
                last_exc = exc
                continue
            raise RuntimeError(f"HTTP {exc.code}: {err_body}") from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            if attempt < max_retries:
                time.sleep(min(20.0, (1.5 ** attempt) + random.uniform(0.2, 1.0)))
                last_exc = exc
                continue
            raise
    else:
        raise last_exc or RuntimeError("Max retries exceeded")

    choice = body["choices"][0]
    msg = choice.get("message", {})
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    tool_calls = msg.get("tool_calls") or []
    finish_reason = choice.get("finish_reason") or "stop"
    usage = body.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    comp_tokens = int(usage.get("completion_tokens") or 0)
    return {
        "content": content,
        "reasoning": reasoning,
        "tool_calls": tool_calls,
        "finish_reason": finish_reason,
        "truncated": finish_reason == "length",
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "latency_sec": round(latency, 3),
    }


def load_pil_image(img_path: Path, max_side: int = 1280) -> tuple[Image.Image, int, int]:
    """Load RGB PIL image directly (zero JPEG/base64 overhead) and optionally downscale very large screenshots."""
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        orig_w, orig_h = im.size
        if max(orig_w, orig_h) > max_side:
            scale = max_side / max(orig_w, orig_h)
            im = im.resize((max(32, int(orig_w * scale)), max(32, int(orig_h * scale))), Image.Resampling.LANCZOS)
        else:
            im = im.copy()
    return im, orig_w, orig_h


def encode_image_b64(img_path: Path, max_side: int = 1280) -> tuple[str, int, int]:
    """Load RGB image, optionally downscale very large screenshots to keep VRAM safe, return (data_url, orig_w, orig_h)."""
    im, orig_w, orig_h = load_pil_image(img_path, max_side=max_side)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=90)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}", orig_w, orig_h


def _resample_audio_1d(arr: Any, orig_sr: int, target_sr: int) -> Any:
    """Resample 1D float32 audio array from orig_sr to target_sr without ffmpeg."""
    if orig_sr == target_sr or len(arr) == 0:
        return arr
    import numpy as np

    try:
        from scipy.signal import resample_poly

        g = math.gcd(int(orig_sr), int(target_sr))
        return resample_poly(arr, int(target_sr) // g, int(orig_sr) // g).astype(np.float32, copy=False)
    except Exception:
        new_len = max(1, int(round(len(arr) * (float(target_sr) / float(orig_sr)))))
        old_idx = np.linspace(0.0, 1.0, num=len(arr), endpoint=False)
        new_idx = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
        return np.interp(new_idx, old_idx, arr).astype(np.float32)


def _encode_pcm16_wav_bytes(arr: Any, sr: int) -> bytes:
    """Encode 1D float32 waveform in [-1, 1] to mono PCM16 WAV bytes."""
    import numpy as np
    import wave

    pcm = np.clip(arr, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def load_audio_array(audio_path: Path, target_sr: int = 16000) -> tuple[Any, int]:
    """Load an audio file as mono float32 array at target_sr.

    Prefers in-process decoding (`soundfile` for FLAC/OGG/WAV, stdlib `wave` for WAV)
    so compute nodes without `ffmpeg` on PATH work out of the box. Falls back to
    `ffmpeg` only when in-process decoders are unavailable or fail.
    """
    import numpy as np

    decode_errors: list[str] = []
    if audio_path.suffix.lower() == ".wav":
        try:
            from serve_lfm3_loop import decode_wav_bytes

            arr, sr = decode_wav_bytes(audio_path.read_bytes())
            return _resample_audio_1d(arr, sr, target_sr), target_sr
        except Exception as exc:
            decode_errors.append(f"wave: {exc}")

    try:
        import soundfile as sf

        data, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
        if getattr(data, "ndim", 1) > 1:
            data = data.mean(axis=1)
        arr = np.asarray(data, dtype=np.float32)
        return _resample_audio_1d(arr, int(sr), target_sr), target_sr
    except Exception as exc:
        decode_errors.append(f"soundfile: {exc}")

    try:
        proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(audio_path), "-ar", str(target_sr), "-ac", "1", "-f", "wav", "pipe:1"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
            timeout=30,
        )
        import wave

        with wave.open(io.BytesIO(proc.stdout), "rb") as wf:
            sr = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
        arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        return arr, int(sr)
    except Exception as exc:
        decode_errors.append(f"ffmpeg: {exc}")
        raise RuntimeError(f"Failed to decode audio '{audio_path}': {'; '.join(decode_errors)}") from exc


def load_wav_bytes(audio_path: Path) -> bytes:
    """Read or transcode an audio file to 16 kHz mono WAV bytes."""
    if audio_path.suffix.lower() == ".wav":
        return audio_path.read_bytes()
    arr, sr = load_audio_array(audio_path, target_sr=16000)
    return _encode_pcm16_wav_bytes(arr, sr)


# =========================================================================
# Parsing & Scoring Utilities
# =========================================================================

BOXED_RE = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
XML_TC_RE = re.compile(r"<tool_call>\s*<function=([^>\s]+)>\s*(.*?)\s*</function>\s*</tool_call>", re.DOTALL)
XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)
BBOX4_RE = re.compile(r"[\(\[]\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*[\)\]]")
COORD2_RE = re.compile(r"[\(\[]\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*[\)\]]")
XY_PARAM_RE = re.compile(r'["\']?x["\']?\s*[:=]\s*(\d+(?:\.\d+)?).*?["\']?y["\']?\s*[:=]\s*(\d+(?:\.\d+)?)', re.DOTALL)


def extract_gsm8k_number(text: str) -> str | None:
    if not text:
        return None
    m = BOXED_RE.findall(text)
    if m:
        nums = NUM_RE.findall(m[-1])
        if nums:
            return nums[-1].replace(",", "")
    if "####" in text:
        tail = text.split("####")[-1]
        nums = NUM_RE.findall(tail)
        if nums:
            return nums[0].replace(",", "")
    nums = NUM_RE.findall(text)
    return nums[-1].replace(",", "") if nums else None


def normalize_math_ans(s: str) -> str:
    s = s.strip().replace("$", "").replace(",", "").replace(" ", "")
    for tok in ("\\left", "\\right", "\\,", "\\!", "\\;", "\\:"):
        s = s.replace(tok, "")
    if s.startswith("\\text{") and s.endswith("}"):
        s = s[6:-1]
    return s.lower()


def extract_math_boxed(text: str) -> str:
    m = BOXED_RE.findall(text or "")
    if m:
        return normalize_math_ans(m[-1])
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    return normalize_math_ans(lines[-1]) if lines else ""


def strip_thinking(text: str) -> str:
    """Strip any preceding <think>...</think> (or stray </think>) prefix."""
    if not text:
        return ""
    if "</think>" in text:
        return text.rsplit("</think>", 1)[-1].strip()
    return text


def extract_mc_letter(text: str, valid_letters: str = "ABCDEFGHIJ") -> str:
    """Extract final multiple-choice option letter without matching English 'a' or 'I'."""
    cleaned = strip_thinking(text or "")
    if not cleaned:
        return ""
    valid_esc = re.escape(valid_letters)
    # 1. Strong explicit final-answer patterns (last match wins)
    explicit_patterns = (
        rf"(?:final\s+)?answer\s*(?:is|:)\s*(?:\*\*|\(|\[)?([{valid_esc}])(?:\*\*|\)|\]|\.|\b)",
        rf"\\boxed\{{\s*([{valid_esc}])\s*\}}",
        rf"(?:correct\s+)?option\s+(?:is\s+)?(?:\*\*|\(|\[)?([{valid_esc}])(?:\*\*|\)|\]|\.|\b)",
    )
    for pat in explicit_patterns:
        matches = re.findall(pat, cleaned, re.IGNORECASE)
        if matches:
            return matches[-1].upper()
    # 2. Standalone uppercase letter on its own line (bottom-up)
    for ln in reversed(cleaned.splitlines()):
        stripped = ln.strip(" \t.*():[]")
        if len(stripped) == 1 and stripped in valid_letters:
            return stripped
    # 3. Last case-sensitive standalone uppercase option letter
    matches = re.findall(rf"(?<![A-Za-z0-9])([{valid_esc}])(?![A-Za-z0-9])", cleaned)
    if matches:
        return matches[-1]
    return ""


def score_bbh_answer(content: str, target: str) -> tuple[bool, str, str]:
    """Score BBH response after stripping thinking prefix and avoiding substring false positives."""
    gt = str(target).strip().lower()
    cleaned = strip_thinking(content or "")
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    last_raw = lines[-1] if lines else ""
    last = re.sub(
        r"^\s*(?:\*\*|\*)?(?:final\s+answer|the\s+answer\s+is|answer)\s*[:\-]?\s*",
        "",
        last_raw,
        flags=re.IGNORECASE,
    )
    last = last.strip(" \t.*`")
    last_low = last.lower()
    if not gt:
        return False, last_low, gt
    if last_low == gt:
        return True, last_low, gt
    # Word-boundary match so "no" never matches inside "not" / "another" / "known"
    ok = bool(re.search(rf"(?<![a-z0-9]){re.escape(gt)}(?![a-z0-9])", last_low))
    return ok, last_low, gt


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = curr
    return prev[-1]


def compute_anls(pred: str, targets: list[str], threshold: float = 0.5) -> float:
    p = " ".join((pred or "").lower().split())
    best = 0.0
    for t in targets:
        gt = " ".join(str(t).lower().split())
        if not gt and not p:
            return 1.0
        denom = max(len(p), len(gt), 1)
        sim = 1.0 - levenshtein(p, gt) / denom
        if sim >= threshold and sim > best:
            best = sim
    return best


def compute_wer(pred: str, ref: str) -> float:
    p_words = re.sub(r"[^a-z0-9\s]", "", (pred or "").lower()).split()
    r_words = re.sub(r"[^a-z0-9\s]", "", (ref or "").lower()).split()
    if not r_words:
        return 0.0 if not p_words else 1.0
    # Word-level Levenshtein
    prev = list(range(len(r_words) + 1))
    for i, pw in enumerate(p_words, 1):
        curr = [i] + [0] * len(r_words)
        for j, rw in enumerate(r_words, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (pw != rw))
        prev = curr
    return min(1.0, prev[-1] / len(r_words))


def parse_xml_or_openai_tool_calls(resp: dict[str, Any]) -> list[dict[str, Any]]:
    tcs = []
    for tc in resp.get("tool_calls") or []:
        fn = tc.get("function") or tc
        name = fn.get("name", "")
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        if name:
            tcs.append({"name": name, "arguments": args if isinstance(args, dict) else {}})
    if tcs:
        return tcs
    text = resp.get("content") or ""
    for fn_name, body in XML_TC_RE.findall(text):
        args: dict[str, Any] = {}
        for pname, pval in XML_PARAM_RE.findall(body):
            v = pval.strip()
            try:
                args[pname] = json.loads(v)
            except Exception:
                args[pname] = v
        tcs.append({"name": fn_name.strip(), "arguments": args})
    return tcs


def _parse_coord_numbers(val: Any) -> list[float]:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return [float(val)]
    return [float(m) for m in re.findall(r"-?\d+(?:\.\d+)?", str(val or ""))]


def parse_xy_coord(resp: dict[str, Any]) -> tuple[float, float] | None:
    for tc in parse_xml_or_openai_tool_calls(resp):
        args = tc.get("arguments") or {}
        if "x" in args and "y" in args:
            try:
                return float(args["x"]), float(args["y"])
            except Exception:
                pass
        # Recover malformed grounding tool-call args where model stuffed "x, y" or
        # a 4-number bbox "x1, y1, x2, y2]" into <parameter=x>.
        if "x" in args:
            x_nums = _parse_coord_numbers(args.get("x"))
            if len(x_nums) >= 4:
                x1, y1, x2, y2 = x_nums[:4]
                return (x1 + x2) / 2.0, (y1 + y2) / 2.0
            if len(x_nums) >= 2:
                return x_nums[0], x_nums[1]
            if len(x_nums) == 1 and "y" in args:
                y_nums = _parse_coord_numbers(args.get("y"))
                if y_nums:
                    return x_nums[0], y_nums[0]
    text = strip_thinking(resp.get("content") or "")
    m = XY_PARAM_RE.search(text)
    if m:
        return float(m.group(1)), float(m.group(2))
    # 4-number bounding box: [x1, y1, x2, y2] or (x1, y1, x2, y2) -> click box center
    b4 = BBOX4_RE.findall(text)
    if b4:
        x1, y1, x2, y2 = (float(v) for v in b4[-1])
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0
    # 2-number coordinate: (x, y) or [x, y] (including JSON point_2d)
    coords = COORD2_RE.findall(text)
    if coords:
        return float(coords[-1][0]), float(coords[-1][1])
    return None


def eval_python_code(code_script: str, timeout: int = 5) -> bool:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code_script)
        tmp_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [sys.executable, str(tmp_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
        )
        return proc.returncode == 0
    except Exception:
        return False
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass


def check_ifeval_instruction(resp: str, inst_id: str, kw: dict[str, Any]) -> bool:
    """Deterministic verifier for core Google IFEval constraints."""
    text = resp or ""
    words = text.split()
    if inst_id == "punctuation:no_comma":
        return "," not in text
    if inst_id == "change_case:english_lowercase":
        return text == text.lower()
    if inst_id == "change_case:english_capital":
        return text == text.upper()
    if inst_id == "length_constraints:number_words":
        n = int(kw.get("num_words") or 0)
        rel = kw.get("relation", "at least")
        return len(words) >= n if rel == "at least" else len(words) < n
    if inst_id == "length_constraints:number_sentences":
        sents = [s for s in re.split(r"[.!?]+", text) if s.strip()]
        n = int(kw.get("num_sentences") or 0)
        rel = kw.get("relation", "at least")
        return len(sents) >= n if rel == "at least" else len(sents) < n
    if inst_id == "length_constraints:number_paragraphs":
        paras = [p for p in re.split(r"\n\s*\n|\*\*\*", text) if p.strip()]
        n = int(kw.get("num_paragraphs") or 0)
        return len(paras) == n
    if inst_id == "keywords:existence":
        return all(str(k).lower() in text.lower() for k in (kw.get("keywords") or []))
    if inst_id == "keywords:forbidden_words":
        return all(str(k).lower() not in text.lower() for k in (kw.get("forbidden_words") or []))
    if inst_id == "keywords:frequency":
        k = str(kw.get("keyword") or "").lower()
        cnt = text.lower().count(k) if k else 0
        freq = int(kw.get("frequency") or 1)
        rel = kw.get("relation", "at least")
        return cnt >= freq if rel == "at least" else cnt < freq
    if inst_id == "detectable_format:json_format":
        m = CODE_BLOCK_RE.search(text)
        cand = m.group(1).strip() if m else text.strip()
        try:
            json.loads(cand)
            return True
        except Exception:
            return False
    if inst_id == "detectable_format:number_bullet_lists":
        bullets = re.findall(r"(?m)^\s*[\*\-]\s+", text)
        return len(bullets) == int(kw.get("num_bullets") or 0)
    if inst_id == "detectable_format:title":
        return bool(re.search(r"<<.+?>>", text))
    if inst_id == "startend:end_checker":
        ep = str(kw.get("end_phrase") or "").strip().lower()
        return text.strip().lower().endswith(ep)
    if inst_id == "startend:quotation":
        s = text.strip()
        return s.startswith('"') and s.endswith('"')
    # Fallback for rarer constraints: check non-empty valid response
    return len(text.strip()) > 0


# =========================================================================
# Resumable Checkpoint Helper
# =========================================================================

def load_done_ids(out_jsonl: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if out_jsonl.exists():
        for line in out_jsonl.open(encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("error"):
                    continue
                done[str(rec["id"])] = rec
            except Exception:
                continue
    return done


def count_unresolved_errors(out_jsonl: Path, done_ids: dict[str, dict[str, Any]]) -> int:
    """Count sample IDs in out_jsonl that have error records and no succeeding record."""
    if not out_jsonl.exists():
        return 0
    err_ids: set[str] = set()
    for line in out_jsonl.open(encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if rec.get("error"):
            rid = str(rec.get("id", ""))
            if rid not in done_ids:
                err_ids.add(rid)
    return len(err_ids)


def summarize_records(name: str, metric_name: str, records: list[dict[str, Any]], errors: int = 0) -> dict[str, Any]:
    if not records:
        return {
            "name": name,
            "metric": metric_name,
            "n": 0,
            "errors": int(errors),
            "score": 0.0,
            "median_tokens": 0.0,
            "truncation_rate": 0.0,
            "avg_latency_sec": 0.0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
        }
    scores = [float(r.get("score", 0.0)) for r in records]
    toks = [int(r.get("completion_tokens", 0)) for r in records]
    ptoks = [int(r.get("prompt_tokens", 0)) for r in records]
    lats = [float(r.get("latency_sec", 0.0)) for r in records]
    truncs = sum(1 for r in records if r.get("truncated"))
    return {
        "name": name,
        "metric": metric_name,
        "n": len(records),
        "errors": int(errors),
        "score": round(sum(scores) / len(scores), 4),
        "median_tokens": round(statistics.median(toks), 1) if toks else 0.0,
        "truncation_rate": round(truncs / len(records), 4),
        "avg_latency_sec": round(sum(lats) / len(lats), 3),
        "total_prompt_tokens": sum(ptoks),
        "total_completion_tokens": sum(toks),
    }


def run_benchmark_loop(
    name: str,
    metric_name: str,
    items: list[tuple[str, Any]],
    eval_fn: Any,
    run_dir: Path,
    limit: int,
    workers: int = 1,
) -> dict[str, Any]:
    if limit > 0 and len(items) > limit:
        # Deterministic evenly-spaced sampling so multi-split benchmarks stay stratified
        indices = [int(i * len(items) / limit) for i in range(limit)]
        items = [items[i] for i in indices]
    out_jsonl = run_dir / f"{name}.jsonl"
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done = load_done_ids(out_jsonl)
    todo = [(iid, item) for iid, item in items if iid not in done]

    print(f"\n[EVAL] {name}: total={len(items)} | already_done={len(done)} | remaining={len(todo)} | workers={workers}")
    t0 = time.time()
    fatal_err: FatalAPIError | None = None
    stop_event = threading.Event()
    write_lock = threading.Lock()
    completed = 0

    def _run_one(pair: tuple[str, Any]) -> tuple[str, dict[str, Any] | None]:
        iid, item = pair
        if stop_event.is_set():
            return iid, None
        try:
            return iid, eval_fn(iid, item)
        except FatalAPIError:
            stop_event.set()
            raise
        except Exception as exc:
            return iid, {
                "id": iid,
                "score": 0.0,
                "correct": False,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "truncated": False,
                "latency_sec": 0.0,
                "error": f"{type(exc).__name__}: {exc}",
            }

    if todo:
        with out_jsonl.open("a", encoding="utf-8") as fout:
            if workers <= 1:
                for pair in todo:
                    try:
                        iid, rec = _run_one(pair)
                    except FatalAPIError as exc:
                        fatal_err = exc
                        break
                    if rec is None:
                        continue
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    if not rec.get("error"):
                        done[iid] = rec
                    completed += 1
                    if completed % 25 == 0 or completed == len(todo):
                        elapsed = time.time() - t0
                        rate = completed / max(elapsed, 1e-3)
                        eta_s = (len(todo) - completed) / max(rate, 1e-6)
                        cur = summarize_records(name, metric_name, list(done.values()))
                        print(
                            f"    ... {name}: {len(done)}/{len(items)} "
                            f"| {metric_name}={cur['score']:.4f} | med_tok={cur['median_tokens']} "
                            f"| in/out={cur['total_prompt_tokens']}/{cur['total_completion_tokens']} "
                            f"| {rate:.2f} it/s | eta={eta_s:.0f}s ({elapsed:.1f}s)"
                        )
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
                    future_map = {ex.submit(_run_one, pair): pair[0] for pair in todo}
                    for fut in concurrent.futures.as_completed(future_map):
                        try:
                            iid, rec = fut.result()
                        except FatalAPIError as exc:
                            fatal_err = exc
                            stop_event.set()
                            for f in future_map:
                                f.cancel()
                            break
                        if rec is None:
                            continue
                        with write_lock:
                            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            fout.flush()
                            if not rec.get("error"):
                                done[iid] = rec
                            completed += 1
                            if completed % 25 == 0 or completed == len(todo):
                                elapsed = time.time() - t0
                                rate = completed / max(elapsed, 1e-3)
                                eta_s = (len(todo) - completed) / max(rate, 1e-6)
                                cur = summarize_records(name, metric_name, list(done.values()))
                                print(
                                    f"    ... {name}: {len(done)}/{len(items)} "
                                    f"| {metric_name}={cur['score']:.4f} | med_tok={cur['median_tokens']} "
                                    f"| in/out={cur['total_prompt_tokens']}/{cur['total_completion_tokens']} "
                                    f"| {rate:.2f} it/s | eta={eta_s:.0f}s ({elapsed:.1f}s)"
                                )

    if fatal_err is not None:
        print(f"[FATAL] Stopping cleanly on API error during {name}: {fatal_err}", file=sys.stderr)
        raise fatal_err

    err_count = count_unresolved_errors(out_jsonl, done)
    summary = summarize_records(name, metric_name, list(done.values()), errors=err_count)
    err_tag = f" | ERRORS={err_count}" if err_count else ""
    print(
        f"[DONE] {name}: n={summary['n']} | {metric_name}={summary['score']:.4f}{err_tag} "
        f"| avg_lat={summary['avg_latency_sec']}s | in/out={summary['total_prompt_tokens']}/{summary['total_completion_tokens']}"
    )
    if err_count:
        print(
            f"[WARN] {name} had {err_count} unresolved sample error(s) — score is NOT valid until resolved (see {out_jsonl}).",
            file=sys.stderr,
        )
    return summary


def run_benchmark_batched(
    name: str,
    metric_name: str,
    modality: str,
    items: list[tuple[str, Any]],
    prompt_fn: Any,
    score_fn: Any,
    sort_key_fn: Any,
    engine: Any,
    run_dir: Path,
    limit: int,
    batch_size: int = 64,
    prefetch_workers: int = 8,
) -> dict[str, Any]:
    """High-throughput direct in-process batched benchmark runner.

    - Sorts pending samples by approximate prompt/image size for minimal left-padding waste.
    - Prefetches & preprocesses batch `k+1` on CPU threads while GPU decodes batch `k`.
    - Scores completed batch items in parallel on CPU (including Python code eval subprocesses).
    - Preserves identical resumable per-sample JSONL checkpointing & summary metrics.
    """
    if limit > 0 and len(items) > limit:
        indices = [int(i * len(items) / limit) for i in range(limit)]
        items = [items[i] for i in indices]

    out_jsonl = run_dir / f"{name}.jsonl"
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done = load_done_ids(out_jsonl)
    todo = [(iid, item) for iid, item in items if iid not in done]

    print(
        f"\n[EVAL-BATCH] {name} ({modality}): total={len(items)} | already_done={len(done)} "
        f"| remaining={len(todo)} | batch_size={batch_size} | prefetch={prefetch_workers}"
    )
    t0 = time.time()

    if todo:
        # Sort by approximate length so every micro-batch has tightly matched prompt lengths
        if sort_key_fn is not None:
            try:
                todo.sort(key=lambda pair: sort_key_fn(pair[0], pair[1]))
            except Exception:
                pass

        chunks = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]

        def _prep_one(pair: tuple[str, Any]) -> tuple[str, Any, Any, str | None]:
            iid, row = pair
            try:
                msgs, tools, max_tokens = prompt_fn(iid, row)
                prepared = engine.prepare_request(
                    messages=msgs,
                    tools=tools,
                    max_tokens=max_tokens,
                    temperature=0.0,
                )
                return iid, row, prepared, None
            except Exception as exc:
                return iid, row, None, f"{type(exc).__name__}: {exc}"

        def _prep_chunk(
            chunk: list[tuple[str, Any]], pool: concurrent.futures.ThreadPoolExecutor
        ) -> list[tuple[str, Any, Any, str | None]]:
            if len(chunk) == 1 or prefetch_workers <= 1:
                return [_prep_one(p) for p in chunk]
            return list(pool.map(_prep_one, chunk))

        def _score_one(args_tuple: tuple[str, Any, dict[str, Any]]) -> tuple[str, dict[str, Any]]:
            iid, row, res = args_tuple
            try:
                return iid, score_fn(iid, row, res)
            except Exception as exc:
                return iid, {
                    "id": iid,
                    "score": 0.0,
                    "correct": False,
                    "prompt_tokens": int(res.get("prompt_tokens") or 0),
                    "completion_tokens": int(res.get("completion_tokens") or 0),
                    "truncated": bool(res.get("truncated")),
                    "latency_sec": float(res.get("latency_sec") or 0.0),
                    "error": f"{type(exc).__name__}: {exc}",
                }

        completed = 0
        with (
            out_jsonl.open("a", encoding="utf-8") as fout,
            concurrent.futures.ThreadPoolExecutor(max_workers=max(1, prefetch_workers)) as cpu_pool,
            concurrent.futures.ThreadPoolExecutor(max_workers=1) as prefetch_exec,
        ):
            # Kick off prefetch of chunk 0
            next_fut = prefetch_exec.submit(_prep_chunk, chunks[0], cpu_pool)
            for c_idx in range(len(chunks)):
                prepped = next_fut.result()
                # Immediately start prefetching chunk c_idx + 1 while GPU runs chunk c_idx
                if c_idx + 1 < len(chunks):
                    next_fut = prefetch_exec.submit(_prep_chunk, chunks[c_idx + 1], cpu_pool)

                valid_items = [(iid, row, req) for iid, row, req, err in prepped if err is None and req is not None]
                error_items = [(iid, err) for iid, _, _, err in prepped if err is not None]

                records_to_write: list[tuple[str, dict[str, Any]]] = []
                for iid, err in error_items:
                    records_to_write.append(
                        (
                            iid,
                            {
                                "id": iid,
                                "score": 0.0,
                                "correct": False,
                                "prompt_tokens": 0,
                                "completion_tokens": 0,
                                "truncated": False,
                                "latency_sec": 0.0,
                                "error": err,
                            },
                        )
                    )

                if valid_items:
                    responses = engine.generate_batch_prepared([x[2] for x in valid_items])
                    score_inputs = [
                        (iid, row, res) for (iid, row, _), res in zip(valid_items, responses)
                    ]
                    if len(score_inputs) > 1 and prefetch_workers > 1:
                        scored = list(cpu_pool.map(_score_one, score_inputs))
                    else:
                        scored = [_score_one(s) for s in score_inputs]
                    records_to_write.extend(scored)

                for iid, rec in records_to_write:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if not rec.get("error"):
                        done[iid] = rec
                    completed += 1
                fout.flush()

                elapsed = time.time() - t0
                rate = completed / max(elapsed, 1e-3)
                eta_s = (len(todo) - completed) / max(rate, 1e-6)
                cur = summarize_records(name, metric_name, list(done.values()))
                tok_s = cur["total_completion_tokens"] / max(elapsed, 1e-3)
                print(
                    f"    ... {name}: {len(done)}/{len(items)} "
                    f"| {metric_name}={cur['score']:.4f} | med_tok={cur['median_tokens']} "
                    f"| in/out={cur['total_prompt_tokens']}/{cur['total_completion_tokens']} "
                    f"| {rate:.2f} it/s ({tok_s:.0f} tok/s) | eta={eta_s:.0f}s ({elapsed:.1f}s)"
                )

    err_count = count_unresolved_errors(out_jsonl, done)
    summary = summarize_records(name, metric_name, list(done.values()), errors=err_count)
    err_tag = f" | ERRORS={err_count}" if err_count else ""
    print(
        f"[DONE] {name}: n={summary['n']} | {metric_name}={summary['score']:.4f}{err_tag} "
        f"| avg_lat={summary['avg_latency_sec']}s | in/out={summary['total_prompt_tokens']}/{summary['total_completion_tokens']}"
    )
    if err_count:
        print(
            f"[WARN] {name} had {err_count} unresolved sample error(s) — score is NOT valid until resolved (see {out_jsonl}).",
            file=sys.stderr,
        )
    return summary


# =========================================================================
# Benchmark Definitions (All 15 Public Benchmarks)
# =========================================================================

def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.open(encoding="utf-8") if ln.strip()]


def build_benchmark_specs(
    base_dir: Path,
    bench_root: Path,
    base_url: str = "",
    api_key: str = "",
    direct_mode: bool = False,
) -> dict[str, tuple[str, str, Any, Any, Any, Any]]:
    """Returns dict[name -> (metric_name, modality, loader_fn, prompt_fn, score_fn, sort_key_fn)].

    When `direct_mode=True`, images are loaded directly as PIL Images and audio as numpy arrays
    (eliminating JPEG/base64/HTTP overhead).
    """

    def resolve_media_path(rel: str) -> Path:
        p = Path(rel)
        if p.is_absolute():
            return p
        cand = bench_root.parent.parent / p
        if cand.exists():
            return cand
        return base_dir / p

    def make_image_part(img_path: Path) -> dict[str, Any]:
        if direct_mode:
            im, _, _ = load_pil_image(img_path)
            return {"type": "image", "image": im}
        b64, _, _ = encode_image_b64(img_path)
        return {"type": "image_url", "image_url": {"url": b64}}

    def make_audio_part(audio_path: Path) -> dict[str, Any]:
        if direct_mode:
            arr, sr = load_audio_array(audio_path, target_sr=16000)
            return {"type": "audio", "audio": arr, "sampling_rate": sr}
        wav_bytes = load_wav_bytes(audio_path)
        b64 = base64.b64encode(wav_bytes).decode("ascii")
        return {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}}

    # --- Prompt builders + Scorers ---
    def prompt_gsm8k(iid: str, row: dict[str, Any]):
        msgs = [
            {"role": "system", "content": "Solve the math problem step by step and put your final numerical answer inside \\boxed{}."},
            {"role": "user", "content": row["question"]},
        ]
        return msgs, None, 1024

    def score_gsm8k(iid: str, row: dict[str, Any], res: dict[str, Any]) -> dict[str, Any]:
        pred = extract_gsm8k_number(res["content"])
        gt = extract_gsm8k_number(row["answer"])
        ok = pred is not None and gt is not None and abs(float(pred) - float(gt)) < 1e-4
        return {"id": iid, "score": 1.0 if ok else 0.0, "correct": ok, "pred": pred, "gt": gt, **res}

    def prompt_math500(iid: str, row: dict[str, Any]):
        msgs = [
            {"role": "system", "content": "Solve the math problem step by step and put your final answer inside \\boxed{}."},
            {"role": "user", "content": row["problem"]},
        ]
        return msgs, None, 1024

    def score_math500(iid: str, row: dict[str, Any], res: dict[str, Any]) -> dict[str, Any]:
        pred = extract_math_boxed(res["content"])
        gt = normalize_math_ans(str(row["answer"]))
        ok = pred == gt and pred != ""
        return {"id": iid, "score": 1.0 if ok else 0.0, "correct": ok, "pred": pred, "gt": gt, **res}

    def prompt_humaneval(iid: str, row: dict[str, Any]):
        msgs = [
            {"role": "system", "content": "Complete the Python function accurately. Output only the Python code inside a ```python block."},
            {"role": "user", "content": row["prompt"]},
        ]
        return msgs, None, 1024

    def score_humaneval(iid: str, row: dict[str, Any], res: dict[str, Any]) -> dict[str, Any]:
        m = CODE_BLOCK_RE.search(res["content"])
        code = m.group(1) if m else res["content"]
        if f"def {row['entry_point']}" in code:
            script = f"{code}\n\n{row['test']}\n\ncheck({row['entry_point']})\n"
        else:
            script = f"{row['prompt']}\n{code}\n\n{row['test']}\n\ncheck({row['entry_point']})\n"
        ok = eval_python_code(script)
        return {"id": iid, "score": 1.0 if ok else 0.0, "correct": ok, **res}

    def prompt_mbpp(iid: str, row: dict[str, Any]):
        tests = "\n".join(row.get("test_list") or [])
        msgs = [
            {"role": "system", "content": "Write clean Python code to solve the task. Output the solution inside a ```python block."},
            {"role": "user", "content": f"{row['prompt']}\n\nExample assertions:\n{tests}"},
        ]
        return msgs, None, 1024

    def score_mbpp(iid: str, row: dict[str, Any], res: dict[str, Any]) -> dict[str, Any]:
        tests = "\n".join(row.get("test_list") or [])
        m = CODE_BLOCK_RE.search(res["content"])
        code = m.group(1) if m else res["content"]
        imports = "\n".join(row.get("test_imports") or [])
        script = f"{imports}\n{code}\n\n{tests}\n"
        ok = eval_python_code(script)
        return {"id": iid, "score": 1.0 if ok else 0.0, "correct": ok, **res}

    def prompt_ifeval(iid: str, row: dict[str, Any]):
        return [{"role": "user", "content": row["prompt"]}], None, 1024

    def score_ifeval(iid: str, row: dict[str, Any], res: dict[str, Any]) -> dict[str, Any]:
        insts = row.get("instruction_id_list") or []
        kws = row.get("kwargs") or [{} for _ in insts]
        passed = [check_ifeval_instruction(res["content"], inst, kw or {}) for inst, kw in zip(insts, kws)]
        ok = all(passed) if passed else True
        return {"id": iid, "score": 1.0 if ok else 0.0, "correct": ok, "inst_pass_rate": sum(passed) / max(1, len(passed)), **res}

    def prompt_mmlu_pro(iid: str, row: dict[str, Any]):
        opts = row["options"]
        letters = "ABCDEFGHIJ"[: len(opts)]
        opt_str = "\n".join(f"{L}. {o}" for L, o in zip(letters, opts))
        msgs = [
            {"role": "system", "content": "Answer the multiple-choice question. End your response with 'Answer: <LETTER>'."},
            {"role": "user", "content": f"{row['question']}\n\n{opt_str}"},
        ]
        return msgs, None, 512

    def score_mmlu_pro(iid: str, row: dict[str, Any], res: dict[str, Any]) -> dict[str, Any]:
        letters = "ABCDEFGHIJ"[: len(row["options"])]
        pred = extract_mc_letter(res["content"], letters)
        gt = str(row["answer"]).strip().upper()
        ok = pred == gt
        return {"id": iid, "score": 1.0 if ok else 0.0, "correct": ok, "pred": pred, "gt": gt, **res}

    def prompt_bbh(iid: str, row: dict[str, Any]):
        msgs = [
            {"role": "system", "content": "Think step by step and give the exact final answer on the last line."},
            {"role": "user", "content": row["input"]},
        ]
        return msgs, None, 512

    def score_bbh(iid: str, row: dict[str, Any], res: dict[str, Any]) -> dict[str, Any]:
        ok, pred, gt = score_bbh_answer(res["content"], row["target"])
        return {"id": iid, "score": 1.0 if ok else 0.0, "correct": ok, "pred": pred, "gt": gt, **res}

    def sanitize_schema(obj: Any) -> Any:
        type_map = {
            "dict": "object",
            "float": "number",
            "int": "integer",
            "bool": "boolean",
            "list": "array",
            "tuple": "array",
            "any": "string",
        }
        if isinstance(obj, dict):
            out = {}
            for k, v in obj.items():
                if k == "type" and isinstance(v, str):
                    out[k] = type_map.get(v.lower(), v)
                else:
                    out[k] = sanitize_schema(v)
            return out
        if isinstance(obj, list):
            return [sanitize_schema(x) for x in obj]
        return obj

    def prompt_bfcl(iid: str, row: dict[str, Any]):
        fn_defs = [sanitize_schema(fn) for fn in (row.get("function") or [])]
        tools = [{"type": "function", "function": fn} for fn in fn_defs]
        q_turns = row.get("question") or [[]]
        first_turn = q_turns[0] if isinstance(q_turns[0], list) else q_turns
        sys_text = "Use the provided tools when appropriate. If no tool applies, answer directly without calling a tool."
        if not direct_mode and fn_defs and (api_key or base_url.startswith("https://")):
            tools_xml = "\n".join(json.dumps(fn, ensure_ascii=False) for fn in fn_defs)
            sys_text += (
                "\n\n<tools>\n"
                + tools_xml
                + "\n</tools>\n\n"
                "To call a tool, respond using:\n"
                "<tool_call>\n<function=FUNCTION_NAME>\n<parameter=PARAM_NAME>\nVALUE\n</parameter>\n</function>\n</tool_call>"
            )
        msgs = [{"role": "system", "content": sys_text}] + first_turn
        return msgs, (tools or None), 512

    def score_bfcl(iid: str, row: dict[str, Any], res: dict[str, Any]) -> dict[str, Any]:
        split_tag = row["_split"]
        tcs = parse_xml_or_openai_tool_calls(res)
        if "irrelevance" in split_tag:
            ok = len(tcs) == 0
        else:
            gt_list = row.get("_ground_truth") or []
            if gt_list and isinstance(gt_list, list):
                gt_names = set()
                for g in gt_list:
                    if isinstance(g, dict):
                        gt_names.update(g.keys())
                pred_names = {tc["name"] for tc in tcs}
                ok = bool(pred_names) and (gt_names.issubset(pred_names) if gt_names else True)
            else:
                ok = len(tcs) > 0
        return {"id": iid, "score": 1.0 if ok else 0.0, "correct": ok, "split": split_tag, "pred_tcs": [t["name"] for t in tcs], **res}

    def prompt_ocrbench(iid: str, row: dict[str, Any]):
        msgs = [
            {
                "role": "user",
                "content": [
                    make_image_part(resolve_media_path(row["image"])),
                    {"type": "text", "text": f"{row['question']}\nAnswer concisely with the exact text."},
                ],
            }
        ]
        return msgs, None, 256

    def score_ocrbench(iid: str, row: dict[str, Any], res: dict[str, Any]) -> dict[str, Any]:
        pred = res["content"].strip().lower()
        answers = row["answer"] if isinstance(row["answer"], list) else [row["answer"]]
        ok = any(str(a).strip().lower() in pred for a in answers if str(a).strip())
        return {"id": iid, "score": 1.0 if ok else 0.0, "correct": ok, "pred": pred[:120], **res}

    def prompt_mmstar(iid: str, row: dict[str, Any]):
        msgs = [
            {
                "role": "user",
                "content": [
                    make_image_part(resolve_media_path(row["image"])),
                    {"type": "text", "text": f"{row['question']}\nRespond with the option letter (A, B, C, or D)."},
                ],
            }
        ]
        return msgs, None, 256

    def score_mmstar(iid: str, row: dict[str, Any], res: dict[str, Any]) -> dict[str, Any]:
        pred = extract_mc_letter(res["content"], "ABCD")
        gt = str(row["answer"]).strip().upper()
        ok = pred == gt
        return {"id": iid, "score": 1.0 if ok else 0.0, "correct": ok, "pred": pred, "gt": gt, **res}

    def prompt_docvqa(iid: str, row: dict[str, Any]):
        msgs = [
            {
                "role": "user",
                "content": [
                    make_image_part(resolve_media_path(row["image"])),
                    {"type": "text", "text": f"{row['question']}\nAnswer concisely using the exact text from the document."},
                ],
            }
        ]
        return msgs, None, 128

    def score_docvqa(iid: str, row: dict[str, Any], res: dict[str, Any]) -> dict[str, Any]:
        anls = compute_anls(res["content"], row.get("answers") or [])
        return {"id": iid, "score": round(anls, 4), "correct": anls >= 0.5, "pred": res["content"][:120], **res}

    gui_click_tool = [
        {
            "type": "function",
            "function": {
                "name": "click",
                "description": "Click on a UI element at normalized (x, y) coordinates in [0, 1000].",
                "parameters": {
                    "type": "object",
                    "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
                    "required": ["x", "y"],
                },
            },
        }
    ]

    def prompt_gui_click(iid: str, row: dict[str, Any]):
        msgs = [
            {"role": "system", "content": "You are a GUI grounding agent. Call click(x, y) with normalized coordinates in [0, 1000] pointing to the requested UI element."},
            {
                "role": "user",
                "content": [
                    make_image_part(Path(row["abs_image"])),
                    {"type": "text", "text": row["instruction"]},
                ],
            },
        ]
        return msgs, gui_click_tool, 256

    def score_gui_click(iid: str, row: dict[str, Any], res: dict[str, Any]) -> dict[str, Any]:
        xy = parse_xy_coord(res)
        x1, y1, x2, y2 = row["norm_bbox"]  # normalized [0..1]
        ok = False
        if xy is not None:
            px, py = xy
            nx = px / 1000.0 if px > 1.0 else px
            ny = py / 1000.0 if py > 1.0 else py
            ok = (x1 <= nx <= x2) and (y1 <= ny <= y2)
        return {"id": iid, "score": 1.0 if ok else 0.0, "correct": ok, "pred_xy": xy, "bbox": row["norm_bbox"], **res}

    def prompt_librispeech(iid: str, row: dict[str, Any]):
        audio_path = resolve_media_path(row["audio"]["audio_path"])
        msgs = [
            {
                "role": "user",
                "content": [
                    make_audio_part(audio_path),
                    {"type": "text", "text": "Transcribe the speech exactly."},
                ],
            }
        ]
        return msgs, None, 256

    def score_librispeech(iid: str, row: dict[str, Any], res: dict[str, Any]) -> dict[str, Any]:
        wer = compute_wer(res["content"], row["text"])
        return {"id": iid, "score": round(1.0 - wer, 4), "wer": round(wer, 4), "correct": wer < 0.2, "pred": res["content"][:160], **res}

    # --- Loaders (with cached image dimensions to avoid redundant PIL opens) ---
    def load_bfcl() -> list[tuple[str, Any]]:
        d = bench_root / "tier1/bfcl_v3"
        items = []
        for fn in [
            "BFCL_v3_live_simple.json",
            "BFCL_v3_live_multiple.json",
            "BFCL_v3_live_irrelevance.json",
            "BFCL_v3_multi_turn_base.json",
            "BFCL_v3_multi_turn_miss_func.json",
            "BFCL_v3_multi_turn_miss_param.json",
        ]:
            p = d / fn
            if not p.exists():
                continue
            gt_map = {}
            gt_p = d / "possible_answer" / fn
            if gt_p.exists():
                for g in load_jsonl(gt_p):
                    gt_map[g["id"]] = g.get("ground_truth")
            for r in load_jsonl(p):
                r["_split"] = fn
                r["_ground_truth"] = gt_map.get(r["id"])
                items.append((str(r["id"]), r))
        return items

    def load_bbh(max_samples: int = 500) -> list[tuple[str, Any]]:
        rows = load_jsonl(bench_root / "tier2/bbh/samples.jsonl")
        rng = random.Random(42)
        per_task = max(1, math.ceil(max_samples / max(1, len(rows))))
        items: list[tuple[str, Any]] = []
        for task_idx, row in enumerate(rows):
            examples = list(enumerate(row.get("examples") or []))
            if len(examples) > per_task:
                examples = rng.sample(examples, per_task)
                examples.sort(key=lambda x: x[0])
            for ex_idx, ex in examples:
                items.append((f"bbh_{task_idx:02d}_{ex_idx:03d}", ex))
        return items[:max_samples]

    def load_osworld_g() -> list[tuple[str, Any]]:
        items = []
        for row in load_jsonl(bench_root / "tier2/osworld_g/samples.jsonl"):
            w, h = row["image_size"]
            x, y, bw, bh = row["box_coordinates"]
            row["abs_image"] = str(resolve_media_path(row["image"]))
            row["norm_bbox"] = [x / w, y / h, (x + bw) / w, (y + bh) / h]
            row["_img_area"] = w * h
            items.append((str(row["id"]), row))
        return items

    def load_screenspot_pro() -> list[tuple[str, Any]]:
        root = bench_root / "tier1/screenspot_pro"
        size_cache: dict[Path, tuple[int, int]] = {}
        items = []
        for af in sorted((root / "annotations").glob("*.json")):
            for row in json.loads(af.read_text(encoding="utf-8")):
                img_p = root / "images" / row["img_filename"]
                if not img_p.exists():
                    continue
                if img_p not in size_cache:
                    with Image.open(img_p) as im:
                        size_cache[img_p] = im.size
                w, h = size_cache[img_p]
                x1, y1, x2, y2 = row["bbox"]
                row["abs_image"] = str(img_p)
                row["norm_bbox"] = [x1 / w, y1 / h, x2 / w, y2 / h]
                row["_img_area"] = w * h
                items.append((str(row.get("id") or f"{af.stem}_{len(items)}"), row))
        return items

    def load_screenspot_v2() -> list[tuple[str, Any]]:
        root = bench_root / "tier1/screenspot_v2"
        img_dir = root / "extracted_images"
        zpath = root / "screenspotv2_image.zip"
        if zpath.exists() and not img_dir.exists():
            if not os.access(root, os.W_OK):
                img_dir = Path(tempfile.gettempdir()) / "screenspot_v2_images"
            if not img_dir.exists():
                print(f"    -> extracting screenspotv2_image.zip to {img_dir} ...")
                img_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(zpath, "r") as zf:
                    zf.extractall(img_dir)
        img_index = {p.name: p for p in img_dir.rglob("*") if p.is_file()}
        size_cache: dict[Path, tuple[int, int]] = {}
        items = []
        for jf in ["screenspot_desktop_v2.json", "screenspot_web_v2.json", "screenspot_mobile_v2.json"]:
            p = root / jf
            if not p.exists():
                continue
            for idx, row in enumerate(json.loads(p.read_text(encoding="utf-8"))):
                img_p = img_index.get(Path(row["img_filename"]).name)
                if not img_p:
                    continue
                if img_p not in size_cache:
                    with Image.open(img_p) as im:
                        size_cache[img_p] = im.size
                w, h = size_cache[img_p]
                x, y, bw, bh = row["bbox"]
                row["abs_image"] = str(img_p)
                row["norm_bbox"] = [x / w, y / h, (x + bw) / w, (y + bh) / h]
                row["_img_area"] = w * h
                items.append((f"{jf}_{idx}", row))
        return items

    # Sort keys for length-bucketed micro-batching (minimal left-padding waste)
    return {
        "humaneval_plus": ("pass@1", "text", lambda: [(r["task_id"], r) for r in load_jsonl(bench_root / "tier1/humaneval_plus/samples.jsonl")], prompt_humaneval, score_humaneval, lambda _, r: len(r.get("prompt") or "")),
        "mbpp_plus": ("pass@1", "text", lambda: [(str(r["task_id"]), r) for r in load_jsonl(bench_root / "tier2/mbpp_plus/samples.jsonl")], prompt_mbpp, score_mbpp, lambda _, r: len(r.get("prompt") or "")),
        "ifeval": ("prompt_strict_acc", "text", lambda: [(str(r["key"]), r) for r in load_jsonl(bench_root / "tier1/ifeval/samples.jsonl")], prompt_ifeval, score_ifeval, lambda _, r: len(r.get("prompt") or "")),
        "mmlu_pro": ("acc", "text", lambda: [(str(r["question_id"]), r) for r in load_jsonl(bench_root / "tier2/mmlu_pro/samples.jsonl")], prompt_mmlu_pro, score_mmlu_pro, lambda _, r: len(r.get("question") or "") + sum(len(str(o)) for o in (r.get("options") or []))),
        "math500": ("exact_match", "text", lambda: [(str(r["unique_id"]), r) for r in load_jsonl(bench_root / "tier2/math500/samples.jsonl")], prompt_math500, score_math500, lambda _, r: len(r.get("problem") or "")),
        "gsm8k": ("exact_match", "text", lambda: [(f"gsm8k_{i}", r) for i, r in enumerate(load_jsonl(bench_root / "tier1/gsm8k/samples.jsonl"))], prompt_gsm8k, score_gsm8k, lambda _, r: len(r.get("question") or "")),
        "bfcl_v3": ("tool_acc", "text", load_bfcl, prompt_bfcl, score_bfcl, lambda _, r: len(json.dumps(r.get("function") or [])) + len(str(r.get("question") or ""))),
        "bbh": ("exact_match", "text", load_bbh, prompt_bbh, score_bbh, lambda _, r: len(r.get("input") or "")),
        "ocrbench": ("acc", "image", lambda: [(f"ocr_{i}", r) for i, r in enumerate(load_jsonl(bench_root / "tier1/ocrbench/samples.jsonl"))], prompt_ocrbench, score_ocrbench, lambda _, r: len(r.get("question") or "")),
        "docvqa": ("anls", "image", lambda: [(str(r["questionId"]), r) for r in load_jsonl(bench_root / "tier2/docvqa/samples.jsonl")], prompt_docvqa, score_docvqa, lambda _, r: len(r.get("question") or "")),
        "osworld_g": ("click_acc", "image", load_osworld_g, prompt_gui_click, score_gui_click, lambda _, r: (r.get("_img_area", 0), len(r.get("instruction") or ""))),
        "screenspot_v2": ("click_acc", "image", load_screenspot_v2, prompt_gui_click, score_gui_click, lambda _, r: (r.get("_img_area", 0), len(r.get("instruction") or ""))),
        "screenspot_pro": ("click_acc", "image", load_screenspot_pro, prompt_gui_click, score_gui_click, lambda _, r: (r.get("_img_area", 0), len(r.get("instruction") or ""))),
        "mmstar": ("acc", "image", lambda: [(str(r["index"]), r) for r in load_jsonl(bench_root / "tier2/mmstar/samples.jsonl")], prompt_mmstar, score_mmstar, lambda _, r: len(r.get("question") or "")),
        "librispeech_clean": ("1-wer", "audio", lambda: [(f"ls_{i}", r) for i, r in enumerate(load_jsonl(bench_root / "tier2/librispeech_clean/samples.jsonl"))], prompt_librispeech, score_librispeech, lambda _, r: len(r.get("text") or "")),
    }


def build_benchmarks(
    base_dir: Path,
    bench_root: Path,
    base_url: str,
    model: str = "lfm3-omni-2b",
    api_key: str = "",
    _chat_fn: Any = chat_complete,
    endpoint_pool: EndpointPool | None = None,
) -> dict[str, tuple[str, Any, Any]]:
    """Returns dict[name -> (metric_name, loader_fn, eval_fn)] for HTTP/API execution."""

    pool = endpoint_pool or EndpointPool(base_url.split(","))
    specs = build_benchmark_specs(base_dir, bench_root, base_url=base_url, api_key=api_key, direct_mode=False)

    def _make_eval_fn(prompt_fn: Any, score_fn: Any):
        def _eval(iid: str, row: dict[str, Any]) -> dict[str, Any]:
            msgs, tools, max_tokens = prompt_fn(iid, row)
            res = _chat_fn(
                pool.next_url(),
                msgs,
                tools=tools,
                max_tokens=max_tokens,
                temperature=0.0,
                timeout=180,
                model=model,
                api_key=api_key,
            )
            return score_fn(iid, row, res)

        return _eval

    return {
        name: (metric_name, loader_fn, _make_eval_fn(prompt_fn, score_fn))
        for name, (metric_name, _modality, loader_fn, prompt_fn, score_fn, _sort_fn) in specs.items()
    }


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _print_scoreboard(all_summaries: dict[str, Any], baseline: dict[str, Any], summary_path: Path, title: str = "Final Scoreboard") -> None:
    print(f"\n=== {title} ===")
    total_in = 0
    total_out = 0
    for bname, s in all_summaries.items():
        total_in += int(s.get("total_prompt_tokens") or 0)
        total_out += int(s.get("total_completion_tokens") or 0)
        delta_str = ""
        if bname in baseline:
            diff = float(s["score"]) - float(baseline[bname]["score"])
            delta_str = f" | delta={diff:+.4f}"
        errs = int(s.get("errors") or 0)
        err_str = f" | ERRORS={errs}" if errs else ""
        print(
            f"  {bname:20s} | n={s['n']:5d} | {s['metric']:18s}={s['score']:.4f}{delta_str} "
            f"| med_tok={s['median_tokens']:6.1f} | trunc={s['truncation_rate']:.3f}{err_str}"
        )
    if total_in or total_out:
        print(f"Total tokens tracked: prompt={total_in:,} | completion={total_out:,}")
    print(f"Saved to {summary_path}")


def main() -> int:
    load_dotenv(Path.cwd() / ".env")
    parser = argparse.ArgumentParser(description="Resumable BF16 benchmark suite for LFM3-Omni-2B")
    # HTTP / API mode arguments
    parser.add_argument("--base-url", type=str, default="http://127.0.0.1:8089", help="Single URL or comma-separated URLs for multi-GPU round-robin")
    parser.add_argument("--model", type=str, default="lfm3-omni-2b", help="Model ID for OpenAI-compatible API")
    parser.add_argument("--api-key", type=str, default="", help="Bearer API key (or set LIQUID_KEY / LIQUID_API_KEY / OPENAI_API_KEY)")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent request threads for HTTP/API mode")
    parser.add_argument("--skip-health", action="store_true", help="Skip initial /health or /models check")
    # Direct in-process batched mode arguments (fastest single-node GPU execution)
    parser.add_argument("--direct-model", type=str, default="", help="Local model path for direct in-process batched GPU execution (no HTTP/base64 overhead)")
    parser.add_argument("--loop-adapter", type=str, default="", help="Optional Milestone 2/3 loop adapter checkpoint (direct mode)")
    parser.add_argument("--loop-steps", type=int, default=1, help="Recurrent depth T for direct mode (ignored if --loop-steps-list is set)")
    parser.add_argument("--loop-steps-list", type=str, default="", help="Comma-separated depths to sweep sequentially with a single model load (e.g. '1,2,3')")
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "fp16", "bf16", "fp32"], help="Model dtype for direct mode")
    parser.add_argument("--attn-implementation", type=str, default="sdpa", help="Attention backend for direct mode (sdpa, eager, flash_attention_2)")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile(dynamic=True) on language_model in direct mode")
    parser.add_argument("--batch-size", type=int, default=64, help="Text micro-batch size in direct mode (auto-halves on OOM)")
    parser.add_argument("--vision-batch-size", type=int, default=24, help="Vision micro-batch size in direct mode (auto-halves on OOM)")
    parser.add_argument("--audio-batch-size", type=int, default=16, help="Audio micro-batch size in direct mode (auto-halves on OOM)")
    parser.add_argument("--prefetch-workers", type=int, default=8, help="CPU threads for async batch prefetching and code scoring in direct mode")
    # Common arguments
    parser.add_argument("--run-name", type=str, default="baseline_bf16")
    parser.add_argument("--output-dir", type=str, default="runs", help="Root directory for run outputs (e.g. /kaggle/working/runs)")
    parser.add_argument("--only", type=str, default="", help="Comma-separated benchmark names")
    parser.add_argument("--limit", type=int, default=0, help="0 = full 100%%, >0 = stratified cap per benchmark")
    parser.add_argument("--compare-to", type=str, default="", help="Optional baseline summary.json path to print delta scoreboard")
    parser.add_argument("--bench-root", type=str, default="", help="Override path to data/benchmarks directory")
    args = parser.parse_args()

    base_dir = Path.cwd()
    bench_root = Path(args.bench_root) if args.bench_root else (base_dir / "data/benchmarks")
    baseline: dict[str, Any] = {}
    if args.compare_to and Path(args.compare_to).exists():
        baseline = json.loads(Path(args.compare_to).read_text(encoding="utf-8"))

    # =========================================================================
    # Direct In-Process Batched Mode (with optional single-load T=1,2,3 sweep)
    # =========================================================================
    if args.direct_model:
        evals_dir = Path(__file__).resolve().parent
        if str(evals_dir) not in sys.path:
            sys.path.insert(0, str(evals_dir))
        from serve_lfm3_loop import LFM3Engine, select_dtype

        if args.loop_steps_list.strip():
            depths = [int(x.strip()) for x in args.loop_steps_list.split(",") if x.strip()]
        else:
            depths = [int(args.loop_steps)]
        if not depths:
            raise ValueError("At least one depth must be specified")

        specs = build_benchmark_specs(base_dir, bench_root, direct_mode=True)
        only_list = [x.strip() for x in args.only.split(",") if x.strip()]
        selected = [b for b in (only_list if only_list else list(specs.keys())) if b in specs]
        for b in only_list:
            if b not in specs:
                print(f"[WARN] Unknown benchmark '{b}', skipping")

        # Load model ONCE and sweep all requested depths sequentially in-memory
        engine = LFM3Engine(
            model_path=args.direct_model,
            dtype=select_dtype(args.dtype),
            adapter_path=args.loop_adapter,
            loop_steps=depths[0],
            model_id=args.run_name,
            attn_implementation=args.attn_implementation,
            compile_model=args.compile,
        )

        # Cache loaded benchmark metadata across depths so multi-depth sweeps don't re-scan disk
        loaded_items: dict[str, list[tuple[str, Any]]] = {}
        modality_bs = {
            "text": max(1, int(args.batch_size)),
            "image": max(1, int(args.vision_batch_size)),
            "audio": max(1, int(args.audio_batch_size)),
        }

        sweep_t0 = time.time()
        for d_idx, depth in enumerate(depths):
            if d_idx > 0:
                engine.set_loop_steps(depth)
            depth_run_name = (
                args.run_name
                if (len(depths) == 1 and args.run_name.endswith(f"_t{depth}")) or len(depths) == 1
                else f"{args.run_name}_t{depth}"
            )
            run_dir = Path(args.output_dir) / depth_run_name
            run_dir.mkdir(parents=True, exist_ok=True)
            summary_path = run_dir / "summary.json"
            all_summaries: dict[str, Any] = {}
            if summary_path.exists():
                all_summaries = json.loads(summary_path.read_text(encoding="utf-8"))

            print(
                f"\n==================== DIRECT BATCHED EVAL: {depth_run_name} (T={depth}) "
                f"| bs(text={modality_bs['text']}, vision={modality_bs['image']}, audio={modality_bs['audio']}) ===================="
            )
            depth_t0 = time.time()
            for bname in selected:
                metric_name, modality, loader_fn, prompt_fn, score_fn, sort_key_fn = specs[bname]
                if bname not in loaded_items:
                    loaded_items[bname] = loader_fn()
                summary = run_benchmark_batched(
                    name=bname,
                    metric_name=metric_name,
                    modality=modality,
                    items=loaded_items[bname],
                    prompt_fn=prompt_fn,
                    score_fn=score_fn,
                    sort_key_fn=sort_key_fn,
                    engine=engine,
                    run_dir=run_dir,
                    limit=args.limit,
                    batch_size=modality_bs.get(modality, args.batch_size),
                    prefetch_workers=args.prefetch_workers,
                )
                all_summaries[bname] = summary
                summary_path.write_text(json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8")

            _print_scoreboard(
                all_summaries,
                baseline,
                summary_path,
                title=f"Scoreboard: {depth_run_name} (T={depth}, {(time.time() - depth_t0) / 60.0:.1f} min)",
            )

        if len(depths) > 1:
            print(f"\n[SWEEP COMPLETE] Depths {depths} finished in {(time.time() - sweep_t0) / 60.0:.1f} min total!")
        return 0

    # =========================================================================
    # Standard HTTP / OpenAI-API Mode
    # =========================================================================
    api_key = (
        args.api_key
        or os.environ.get("LIQUID_KEY")
        or os.environ.get("LIQUID_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or ""
    )
    pool = EndpointPool(args.base_url.split(","))
    run_dir = Path(args.output_dir) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    summary_path = run_dir / "summary.json"

    # Verify server / API health before starting
    if not args.skip_health:
        for url in pool.urls:
            if api_key or url.startswith("https://"):
                try:
                    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
                    req = urllib.request.Request(models_url(url), headers=headers, method="GET")
                    with urllib.request.urlopen(req, timeout=10) as r:
                        body = json.loads(r.read().decode("utf-8"))
                    avail = [m.get("id") for m in (body.get("data") or []) if isinstance(m, dict)]
                    print(f"[API] Connected to {url} | model={args.model} | available={avail[:10]}")
                except Exception as exc:
                    print(f"[WARN] /models check failed for {url} ({exc}); proceeding anyway (use --skip-health to silence).", file=sys.stderr)
            else:
                try:
                    with urllib.request.urlopen(f"{url}/health", timeout=5) as r:
                        if r.status != 200:
                            raise RuntimeError(f"Health returned HTTP {r.status}")
                    print(f"[LOCAL] Healthy endpoint: {url}")
                except Exception as exc:
                    print(f"[ERROR] Server at {url} is not healthy: {exc}", file=sys.stderr)
                    return 1

    benchmarks = build_benchmarks(base_dir, bench_root, args.base_url, model=args.model, api_key=api_key, endpoint_pool=pool)
    only_list = [x.strip() for x in args.only.split(",") if x.strip()]
    selected = only_list if only_list else list(benchmarks.keys())

    all_summaries = {}
    if summary_path.exists():
        all_summaries = json.loads(summary_path.read_text(encoding="utf-8"))

    for bname in selected:
        if bname not in benchmarks:
            print(f"[WARN] Unknown benchmark '{bname}', skipping")
            continue
        metric_name, loader_fn, eval_fn = benchmarks[bname]
        items = loader_fn()
        try:
            summary = run_benchmark_loop(bname, metric_name, items, eval_fn, run_dir, args.limit, workers=args.workers)
        except FatalAPIError:
            # Save partial progress before exiting
            done = load_done_ids(run_dir / f"{bname}.jsonl")
            if done:
                all_summaries[bname] = summarize_records(bname, metric_name, list(done.values()))
                summary_path.write_text(json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8")
            return 2
        all_summaries[bname] = summary
        summary_path.write_text(json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8")

    _print_scoreboard(all_summaries, baseline, summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

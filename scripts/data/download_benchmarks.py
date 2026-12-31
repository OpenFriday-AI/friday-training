#!/usr/bin/env python3
"""
Download & prepare all BF16 Tier 1 + Tier 2 benchmarks for lfm3-loop-train,
copy OpenFriday daily task benchmarks, and run a Rust contamination audit against
data/processed_v1/train/*.parquet.

Usage:
  python scripts/download_benchmarks.py
  python scripts/download_benchmarks.py --only gsm8k,bfcl_v3
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import rust_dataprep
import yaml
from datasets import Audio, get_dataset_config_names, get_dataset_split_names, load_dataset
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image


def save_wav(array: Any, sampling_rate: int, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(array, dtype=np.float32)
    arr = np.clip(arr, -1.0, 1.0)
    pcm16 = (arr * 32767.0).astype(np.int16)
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sampling_rate))
        wf.writeframes(pcm16.tobytes())


def serialize_value(
    obj: Any,
    media_dir: Path,
    rel_root: Path,
    sample_idx: int,
    counter: list[int],
) -> Any:
    if isinstance(obj, Image.Image):
        media_dir.mkdir(parents=True, exist_ok=True)
        cid = counter[0]
        counter[0] += 1
        out_path = media_dir / f"{sample_idx:05d}_{cid:02d}.png"
        obj.convert("RGB").save(out_path, format="PNG", optimize=True)
        return str(out_path.relative_to(rel_root))

    if isinstance(obj, dict):
        # HF Audio dict: {"array": np.ndarray, "sampling_rate": int, ...}
        if "array" in obj and "sampling_rate" in obj:
            cid = counter[0]
            counter[0] += 1
            out_path = media_dir / f"{sample_idx:05d}_{cid:02d}.wav"
            save_wav(obj["array"], int(obj["sampling_rate"]), out_path)
            return {
                "audio_path": str(out_path.relative_to(rel_root)),
                "sampling_rate": int(obj["sampling_rate"]),
            }
        # HF raw bytes dict (Image or Audio(decode=False))
        if "bytes" in obj and isinstance(obj.get("bytes"), (bytes, bytearray)):
            raw_path = str(obj.get("path") or "")
            if raw_path.lower().endswith((".flac", ".wav", ".mp3", ".ogg")):
                media_dir.mkdir(parents=True, exist_ok=True)
                cid = counter[0]
                counter[0] += 1
                ext = Path(raw_path).suffix.lower() or ".flac"
                out_path = media_dir / f"{sample_idx:05d}_{cid:02d}{ext}"
                out_path.write_bytes(obj["bytes"])
                return {"audio_path": str(out_path.relative_to(rel_root)), "orig_path": raw_path}
            try:
                pil_img = Image.open(io.BytesIO(obj["bytes"]))
                return serialize_value(pil_img, media_dir, rel_root, sample_idx, counter)
            except Exception:
                return {"path": obj.get("path"), "bytes_len": len(obj["bytes"])}
        return {
            str(k): serialize_value(v, media_dir, rel_root, sample_idx, counter)
            for k, v in obj.items()
        }

    if isinstance(obj, (list, tuple)):
        return [serialize_value(v, media_dir, rel_root, sample_idx, counter) for v in obj]

    if isinstance(obj, np.ndarray):
        return obj.tolist()

    if isinstance(obj, (bytes, bytearray)):
        return f"<bytes:{len(obj)}>"

    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj

    return str(obj)


def fetch_stream_benchmark(
    entry: dict[str, Any],
    base_dir: Path,
    out_dir: Path,
    force: bool,
) -> dict[str, Any]:
    name = entry["name"]
    repo_id = entry["repo_id"]
    config_name = entry.get("config_name")
    split = entry.get("split", "test")
    max_samples = int(entry["max_samples"])

    out_jsonl = out_dir / "samples.jsonl"
    meta_path = out_dir / "metadata.json"
    media_dir = out_dir / "media"

    if not force and meta_path.exists() and out_jsonl.exists():
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        if existing.get("status") == "ok" and existing.get("num_samples", 0) > 0:
            print(f"[SKIP] {name} ({repo_id}) — already prepped ({existing['num_samples']} rows)")
            return existing

    print(f"\n[BENCH] {name} <- {repo_id} (config={config_name}, split={split}, max={max_samples})")
    t0 = time.time()
    result: dict[str, Any] = {
        "name": name,
        "tier": entry["tier"],
        "area": entry["area"],
        "modality": entry["modality"],
        "repo_id": repo_id,
        "status": "error",
    }

    try:
        load_kwargs: dict[str, Any] = {"path": repo_id, "split": split, "streaming": True}
        if config_name is not None:
            load_kwargs["name"] = config_name

        try:
            ds = load_dataset(**load_kwargs)
        except Exception:
            # Auto-resolve config & split fallback
            rc = config_name
            try:
                cfgs = get_dataset_config_names(repo_id)
                if cfgs and (rc is None or rc not in cfgs):
                    rc = cfgs[0]
            except Exception:
                pass
            rs = split
            try:
                splits = get_dataset_split_names(repo_id, config_name=rc)
                if splits and rs not in splits:
                    rs = splits[0]
            except Exception:
                pass
            load_kwargs = {"path": repo_id, "split": rs, "streaming": True}
            if rc is not None:
                load_kwargs["name"] = rc
            ds = load_dataset(**load_kwargs)
            config_name, split = rc, rs

        if entry.get("modality") == "audio_text":
            try:
                ds = ds.cast_column("audio", Audio(decode=False))
            except Exception:
                pass

        out_dir.mkdir(parents=True, exist_ok=True)
        count = 0
        media_count = 0
        cols: list[str] = []
        with out_jsonl.open("w", encoding="utf-8") as fout:
            for idx, row in enumerate(ds):
                if count >= max_samples:
                    break
                counter = [0]
                clean = serialize_value(row, media_dir, base_dir, idx, counter)
                media_count += counter[0]
                if not cols and isinstance(clean, dict):
                    cols = list(clean.keys())
                fout.write(json.dumps(clean, ensure_ascii=False) + "\n")
                count += 1
                if count % 500 == 0:
                    print(f"    ... {name}: {count}/{max_samples} ({time.time() - t0:.1f}s)")

        result.update(
            {
                "status": "ok",
                "config_name": config_name,
                "split": split,
                "num_samples": count,
                "num_media": media_count,
                "cols": cols,
                "elapsed_sec": round(time.time() - t0, 2),
                "output_file": str(out_jsonl.relative_to(base_dir)),
            }
        )
        meta_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[OK]    {name}: {count} rows, {media_count} media files in {result['elapsed_sec']}s")
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["elapsed_sec"] = round(time.time() - t0, 2)
        if entry.get("modality") == "audio_text":
            try:
                ds = ds.cast_column("audio", Audio(decode=False))
            except Exception:
                pass

        out_dir.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[FAIL]  {name} ({repo_id}): {result['error']}")

    return result


def fetch_bfcl(entry: dict[str, Any], base_dir: Path, out_dir: Path, force: bool) -> dict[str, Any]:
    name = entry["name"]
    repo_id = entry["repo_id"]
    files = entry["files"]
    meta_path = out_dir / "metadata.json"

    if not force and meta_path.exists():
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        if existing.get("status") == "ok":
            print(f"[SKIP] {name} ({repo_id}) — already downloaded")
            return existing

    print(f"\n[BFCL]  {name} <- {repo_id} ({len(files)} files)")
    t0 = time.time()
    result: dict[str, Any] = {
        "name": name,
        "tier": entry["tier"],
        "area": entry["area"],
        "modality": "text",
        "repo_id": repo_id,
        "status": "error",
        "files": [],
    }
    try:
        if entry.get("modality") == "audio_text":
            try:
                ds = ds.cast_column("audio", Audio(decode=False))
            except Exception:
                pass

        out_dir.mkdir(parents=True, exist_ok=True)
        total_rows = 0
        downloaded = []
        for f in files:
            try:
                local_p = Path(
                    hf_hub_download(
                        repo_id=repo_id,
                        filename=f,
                        repo_type="dataset",
                        local_dir=str(out_dir),
                    )
                )
                n_lines = sum(1 for _ in local_p.open(encoding="utf-8"))
                if not f.startswith("possible_answer/"):
                    total_rows += n_lines
                downloaded.append({"file": f, "rows": n_lines})
            except Exception as e:
                print(f"    [warn] skipped {f}: {e}")
        result.update(
            {
                "status": "ok" if downloaded else "error",
                "num_samples": total_rows,
                "files": downloaded,
                "elapsed_sec": round(time.time() - t0, 2),
            }
        )
        meta_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[OK]    {name}: {len(downloaded)} files ({total_rows} eval tasks) in {result['elapsed_sec']}s")
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        meta_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[FAIL]  {name}: {result['error']}")
    return result


def fetch_screenspot_pro(entry: dict[str, Any], base_dir: Path, out_dir: Path, force: bool) -> dict[str, Any]:
    """ScreenSpot-Pro is a raw-file HF repo (annotations/*.json + images/*)."""
    name = entry["name"]
    repo_id = entry["repo_id"]
    meta_path = out_dir / "metadata.json"

    if not force and meta_path.exists():
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        if existing.get("status") == "ok":
            print(f"[SKIP] {name} ({repo_id}) — already downloaded")
            return existing

    print(f"\n[SNAP]  {name} <- {repo_id} (downloading annotations + images)")
    t0 = time.time()
    result: dict[str, Any] = {
        "name": name,
        "tier": entry["tier"],
        "area": entry["area"],
        "modality": "image_text",
        "repo_id": repo_id,
        "status": "error",
    }
    try:
        if entry.get("modality") == "audio_text":
            try:
                ds = ds.cast_column("audio", Audio(decode=False))
            except Exception:
                pass

        out_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(out_dir),
            max_workers=6,
        )
        ann_files = sorted(out_dir.rglob("*.json"))
        total_rows = 0
        for af in ann_files:
            if af.name == "metadata.json":
                continue
            try:
                data = json.loads(af.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    total_rows += len(data)
            except Exception:
                pass
        img_count = sum(1 for _ in out_dir.rglob("*.png")) + sum(1 for _ in out_dir.rglob("*.jpg"))
        result.update(
            {
                "status": "ok",
                "num_samples": total_rows,
                "num_media": img_count,
                "elapsed_sec": round(time.time() - t0, 2),
            }
        )
        meta_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[OK]    {name}: {total_rows} annotations, {img_count} images in {result['elapsed_sec']}s")
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        meta_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[FAIL]  {name}: {result['error']}")
    return result


def run_contamination_audit(bench_root: Path, train_dir: Path) -> dict[str, Any]:
    """Check if any downloaded benchmark prompts overlap with data/processed/train/*.parquet."""
    train_shards = sorted(train_dir.glob("*.parquet"))
    if not train_shards:
        return {"skipped": True, "reason": "No processed train shards found"}

    eval_prompts: list[str] = []
    for jf in bench_root.rglob("samples.jsonl"):
        for line in jf.open(encoding="utf-8"):
            try:
                row = json.loads(line)
            except Exception:
                continue
            for k in ("question", "prompt", "problem", "instruction", "input", "text"):
                v = row.get(k)
                if isinstance(v, str) and len(v.strip()) >= 25:
                    eval_prompts.append(v.strip())
                    break

    # Also add OpenFriday daily-task prompts
    for jf in (bench_root / "openfriday").glob("*.json"):
        data = json.loads(jf.read_text(encoding="utf-8"))
        items = data if isinstance(data, list) else data.get("tasks", [])
        for it in items:
            if isinstance(it, dict):
                for k in ("prompt", "goal", "instruction", "query", "description", "task"):
                    if isinstance(it.get(k), str) and len(it[k].strip()) >= 15:
                        eval_prompts.append(it[k].strip())

    print(f"\n[AUDIT] Checking {len(eval_prompts)} benchmark prompts against processed train shards ...")
    audit: dict[str, Any] = {"num_eval_prompts": len(eval_prompts), "shards": {}}
    total_hits = 0
    for shard in train_shards:
        tbl = pq.read_table(shard, columns=["rendered_text"])
        texts = tbl["rendered_text"].to_pylist()
        hits = rust_dataprep.find_contaminated_indices(texts, eval_prompts, 12)
        audit["shards"][shard.name] = {"rows": len(texts), "contaminated_hits": len(hits)}
        total_hits += len(hits)
    audit["total_contaminated_hits"] = total_hits
    print(f"[AUDIT] Total 12-gram overlap hits across all train shards: {total_hits}")
    return audit


def main() -> int:
    parser = argparse.ArgumentParser(description="Download & prep BF16 benchmarks for lfm3-loop-train")
    parser.add_argument("--manifest", type=Path, default=Path("configs/benchmark_manifest.yaml"))
    parser.add_argument("--only", type=str, default="")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-audit", action="store_true")
    args = parser.parse_args()

    base_dir = Path.cwd()
    manifest = yaml.safe_load(args.manifest.read_text(encoding="utf-8"))
    bench_root = base_dir / manifest.get("output_dir", "data/benchmarks")
    only_set = {x.strip() for x in args.only.split(",") if x.strip()}

    # 1. Copy OpenFriday daily task benchmarks
    of_copied = []
    for jf in manifest.get("openfriday_files", []):
        src = (base_dir / jf["src"]).resolve()
        dst = bench_root / jf["dst"]
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            of_copied.append(str(dst.relative_to(base_dir)))
    print(f"[OPENFRIDAY] Copied {len(of_copied)} OpenFriday benchmark files: {of_copied}")

    # 2. Download public benchmarks
    entries = manifest["benchmarks"]
    if only_set:
        entries = [e for e in entries if e["name"] in only_set]

    results = []
    for entry in entries:
        out_dir = bench_root / entry["tier"] / entry["name"]
        mode = entry.get("mode", "hf_stream")
        if mode == "hf_bfcl":
            res = fetch_bfcl(entry, base_dir, out_dir, args.force)
        elif mode == "hf_files_or_stream":
            res = fetch_screenspot_pro(entry, base_dir, out_dir, args.force)
        else:
            res = fetch_stream_benchmark(entry, base_dir, out_dir, args.force)
        results.append(res)

    audit = {}
    if not args.skip_audit and not only_set:
        audit = run_contamination_audit(bench_root, base_dir / "data/processed_v1/train")

    report = {
        "openfriday_benchmarks": of_copied,
        "benchmarks": results,
        "contamination_audit": audit,
    }
    report_path = bench_root / "benchmark_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    ok = [r for r in results if r["status"] == "ok"]
    failed = [r for r in results if r["status"] != "ok"]
    print(f"\n=== Benchmark Prep Summary: {len(ok)}/{len(results)} succeeded, {len(failed)} failed ===")
    for f in failed:
        print(f"  FAILED: {f['name']} ({f['repo_id']}) -> {f.get('error')}")
    print(f"Report written to {report_path}")
    return 0 if not failed else 2


if __name__ == "__main__":
    import os
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)

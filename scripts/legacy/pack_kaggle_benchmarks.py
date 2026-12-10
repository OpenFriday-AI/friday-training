#!/usr/bin/env python3
"""
Package data/benchmarks/ + runs/baseline_bf16/summary.json into a clean Kaggle Dataset
staging directory (skipping the duplicate 1.3 GB screenspotv2_image.zip) ready for:
  kaggle datasets create -p <staging-dir> --dir-mode tar

Usage:
  .venv/bin/python scripts/pack_kaggle_benchmarks.py --kaggle-user <YOUR_KAGGLE_USERNAME>
"""

from __future__ import annotations

import argparse
import json
import shutil
import tarfile
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage Friday benchmarks (~5.7 GB) for Kaggle Dataset upload")
    parser.add_argument("--kaggle-user", type=str, required=True, help="Your Kaggle username (from kaggle.com/<username>)")
    parser.add_argument("--slug", type=str, default="friday-lfm3-benchmarks", help="Kaggle dataset slug")
    parser.add_argument("--out-dir", type=str, default="/tmp/kaggle_friday_benchmarks", help="Local staging directory")
    args = parser.parse_args()

    repo = Path.cwd()
    bench_src = repo / "data/benchmarks"
    baseline_src = repo / "runs/baseline_bf16/summary.json"
    if not bench_src.exists():
        raise FileNotFoundError(f"Benchmarks not found at {bench_src}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Write Kaggle dataset-metadata.json (private by default)
    meta = {
        "title": "Friday LFM3 Benchmarks",
        "id": f"{args.kaggle_user}/{args.slug}",
        "licenses": [{"name": "other"}],
    }
    (out_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    # 2. Copy BF16 baseline summary for automatic delta scoreboards on Kaggle
    if baseline_src.exists():
        shutil.copy2(baseline_src, out_dir / "baseline_bf16_summary.json")

    # 3. Create benchmarks.tar excluding the duplicate 1.3 GB screenspotv2_image.zip
    #    Kaggle automatically extracts top-level .tar archives into /kaggle/input/<slug>/
    tar_path = out_dir / "benchmarks.tar"
    print(f"[PACK] Building {tar_path} (skipping duplicate screenspotv2_image.zip) ...")
    file_count = 0
    with tarfile.open(tar_path, "w") as tf:
        for p in sorted(bench_src.rglob("*")):
            if p.name == "screenspotv2_image.zip":
                print(f"[PACK] Skipping duplicate archive: {p}")
                continue
            arcname = Path("benchmarks") / p.relative_to(bench_src)
            tf.add(p, arcname=str(arcname), recursive=False)
            if p.is_file():
                file_count += 1
    size_gb = tar_path.stat().st_size / (1024**3)
    print(f"[PACK] Done! {file_count:,} files -> {tar_path} ({size_gb:.2f} GB)")
    print("\nNext steps:")
    print("  1. Ensure ~/.kaggle/kaggle.json exists (Kaggle Settings -> API -> Create New Token, chmod 600 ~/.kaggle/kaggle.json)")
    print(f"  2. Run: kaggle datasets create -p {out_dir}")
    print(f"  3. On Kaggle, attach dataset '{args.kaggle_user}/{args.slug}' -> mounted at /kaggle/input/{args.slug}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

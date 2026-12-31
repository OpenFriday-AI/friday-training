#!/usr/bin/env python3
"""Pack ONLY the exact images referenced by `data/processed_v1/**/*.parquet` into an uncompressed tar.

Creates `data/bundles/images.tar` (preserving relative paths like
`data/raw/computer_use_gui/...`) for fast Kabré `/dev/shm` staging and Modal upload,
instead of syncing the full 6.7 GB raw archives.
"""

from __future__ import annotations

import argparse
import json
import tarfile
import time
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ROOT / "data" / "processed_v1"
DEFAULT_OUT = ROOT / "data" / "bundles" / "images.tar"


def main() -> int:
    parser = argparse.ArgumentParser(description="Pack referenced multimodal images for Kabré/Modal sync.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    t0 = time.time()
    imgs = set()
    shards = sorted(args.data_dir.rglob("*.parquet"))
    if not shards:
        print(f"[ERROR] No parquet shards found in {args.data_dir}")
        return 1
    for p in shards:
        tbl = pq.read_table(p, columns=["images_json"])
        for j in tbl["images_json"].to_pylist():
            if j:
                for im in json.loads(j):
                    imgs.add(im)

    sorted_imgs = sorted(imgs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    missing = 0
    written = 0

    with tarfile.open(args.out, "w") as tf:
        for rel in sorted_imgs:
            fp = ROOT / rel
            if not fp.is_file():
                missing += 1
                continue
            tf.add(fp, arcname=rel)
            written += 1

    mb = args.out.stat().st_size / (1024 * 1024)
    print(
        f"Packed {written:,} unique images ({mb:.1f} MB) -> {args.out} "
        f"in {time.time() - t0:.1f}s (missing={missing})"
    )
    if missing:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

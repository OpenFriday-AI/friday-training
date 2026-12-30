"""Length-bucketed multimodal Parquet Dataset & Collator for LFM3-Omni-2B.

Reads the clean shards produced by `scripts/prepare_dataset.py`:
  - `data/processed/train/bucket_le_1k.parquet`
  - `data/processed/train/bucket_1k_2k.parquet`
  - `data/processed/train/bucket_2k_4k.parquet`
  - `data/processed/train/bucket_4k_8k.parquet`
  - `data/processed/val/val.parquet`

Features:
  - Assistant-only loss masking (non-assistant tokens set to `-100`).
  - Homogeneous length-bucket batching via `BucketBatchSampler` (zero cross-sample
    `ShortConv` bleed, minimal padding waste).
  - Clean multimodal (`image_text`) + pure `text` support via LFM3-Omni processor/tokenizer.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler


def build_assistant_only_labels(
    input_ids: List[int],
    asst_start_ids: List[int],
    im_end_id: int,
    tool_resp_start_id: Optional[int] = 125025,
    tool_resp_end_id: Optional[int] = 125026,
) -> List[int]:
    """Mask all non-assistant tokens to -100, supervising only assistant turns + <|im_end|>.

    Tracks `<tool_response>...</tool_response>` nesting depth so spoofed
    `<|im_start|>assistant\\n` sequences embedded inside untrusted tool outputs
    are never unmasked into training labels.
    """
    n = len(input_ids)
    labels = [-100] * n
    m = len(asst_start_ids)
    if m == 0:
        raise ValueError("Missing assistant token prefix would supervise non-assistant turns")

    tool_depth = 0
    i = 0
    while i < n:
        tok = input_ids[i]
        if tool_resp_start_id is not None and tok == tool_resp_start_id:
            tool_depth += 1
            i += 1
            continue
        if tool_resp_end_id is not None and tok == tool_resp_end_id and tool_depth > 0:
            tool_depth -= 1
            i += 1
            continue

        if tool_depth == 0 and i <= n - m and input_ids[i : i + m] == asst_start_ids:
            j = i + m
            while j < n:
                labels[j] = input_ids[j]
                if input_ids[j] == im_end_id:
                    j += 1
                    break
                j += 1
            i = j
        else:
            i += 1
    return labels


class Lfm3ParquetDataset(Dataset):
    """Loads one or more length-bucketed LFM3 Parquet shards into memory-light Python records."""

    def __init__(
        self,
        parquet_paths: Sequence[Path | str],
        base_dir: Path | str,
        max_samples: Optional[int] = None,
        text_only: bool = False,
        seed: int = 42,
    ) -> None:
        self.base_dir = Path(base_dir)
        self.records: List[Dict[str, Any]] = []
        self.buckets: Dict[str, List[int]] = {}

        for p in parquet_paths:
            path = Path(p)
            if not path.is_file():
                raise FileNotFoundError(f"Training/validation shard not found: {path}")
            tbl = pq.read_table(
                path,
                columns=[
                    "id",
                    "modality",
                    "length_bucket",
                    "token_count",
                    "images_json",
                    "rendered_text",
                ],
            )
            ids = tbl["id"].to_pylist()
            mods = tbl["modality"].to_pylist()
            bks = tbl["length_bucket"].to_pylist()
            toks = tbl["token_count"].to_pylist()
            imgs = tbl["images_json"].to_pylist()
            txts = tbl["rendered_text"].to_pylist()

            for rid, mod, bk, tc, im_j, txt in zip(ids, mods, bks, toks, imgs, txts):
                if text_only and mod != "text":
                    continue
                idx = len(self.records)
                self.records.append({
                    "id": rid,
                    "modality": mod,
                    "length_bucket": bk,
                    "token_count": int(tc),
                    "images": json.loads(im_j) if im_j else [],
                    "rendered_text": txt,
                })
                self.buckets.setdefault(bk, []).append(idx)

        if max_samples is not None and len(self.records) > max_samples:
            rng = random.Random(seed)
            chosen = set(rng.sample(range(len(self.records)), max_samples))
            new_records: List[Dict[str, Any]] = []
            new_buckets: Dict[str, List[int]] = {}
            for old_i, rec in enumerate(self.records):
                if old_i in chosen:
                    ni = len(new_records)
                    new_records.append(rec)
                    new_buckets.setdefault(rec["length_bucket"], []).append(ni)
            self.records = new_records
            self.buckets = new_buckets

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.records[idx]


class BucketBatchSampler(Sampler[List[int]]):
    """Yields batches where every sample comes from the same length bucket (and modality).

    Prevents padding waste across `le_1k` vs `4k_8k` shards and supports per-bucket
    batch sizes (e.g., batch_size=4 for `le_1k`, batch_size=1 for `4k_8k`).
    """

    def __init__(
        self,
        dataset: Lfm3ParquetDataset,
        bucket_batch_sizes: Dict[str, int],
        shuffle: bool = True,
        seed: int = 42,
        drop_last: bool = False,
    ) -> None:
        self.dataset = dataset
        self.bucket_batch_sizes = bucket_batch_sizes
        self.shuffle = shuffle
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0

        # Group by (length_bucket, modality) so vision & text batches stay clean
        self.groups: Dict[Tuple[str, str], List[int]] = {}
        for idx, rec in enumerate(dataset.records):
            key = (rec["length_bucket"], rec["modality"])
            self.groups.setdefault(key, []).append(idx)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _build_batches(self) -> List[List[int]]:
        rng = random.Random(self.seed + self.epoch)
        all_batches: List[List[int]] = []
        for (bk, _mod), indices in self.groups.items():
            idxs = list(indices)
            if self.shuffle:
                rng.shuffle(idxs)
            bs = max(1, int(self.bucket_batch_sizes.get(bk, 1)))
            for i in range(0, len(idxs), bs):
                chunk = idxs[i : i + bs]
                if self.drop_last and len(chunk) < bs:
                    continue
                all_batches.append(chunk)
        if self.shuffle:
            rng.shuffle(all_batches)
        return all_batches

    def __iter__(self) -> Iterator[List[int]]:
        return iter(self._build_batches())

    def __len__(self) -> int:
        return len(self._build_batches())


class Lfm3MultimodalCollator:
    """Tokenizes rendered LFM3 ChatML strings + optional images with assistant-only loss masking."""

    def __init__(
        self,
        tokenizer: Any,
        processor: Optional[Any] = None,
        base_dir: Path | str = ".",
        max_length: int = 8192,
    ) -> None:
        self.tokenizer = tokenizer
        self.processor = processor
        self.base_dir = Path(base_dir)
        self.max_length = int(max_length)
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        self.asst_start_ids = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
        im_end = tokenizer.encode("<|im_end|>", add_special_tokens=False)
        self.im_end_id = im_end[0] if im_end else (tokenizer.eos_token_id or 0)
        # Derive <tool_response>/</tool_response> IDs from tokenizer (no hardcoded collisions).
        tr_s = tokenizer.encode("<tool_response>", add_special_tokens=False)
        tr_e = tokenizer.encode("</tool_response>", add_special_tokens=False)
        self.tool_resp_start_id = tr_s[0] if len(tr_s) == 1 else None
        self.tool_resp_end_id = tr_e[0] if len(tr_e) == 1 else None

    def _resolve_images(self, rel_paths: List[str]) -> List[Image.Image]:
        imgs: List[Image.Image] = []
        for rp in rel_paths:
            p = Path(rp)
            if not p.is_absolute():
                p = self.base_dir / p
            with Image.open(p) as im:
                imgs.append(im.convert("RGB"))
        return imgs

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        has_images = any(bool(item.get("images")) for item in batch)

        if has_images and self.processor is not None:
            texts = [item["rendered_text"] for item in batch]
            all_imgs: List[Image.Image] = []
            for item in batch:
                all_imgs.extend(self._resolve_images(item.get("images") or []))
            proc_out = self.processor(
                text=texts,
                images=all_imgs if all_imgs else None,
                return_tensors="pt",
                padding=True,
                truncation=False,
            )
            if proc_out["input_ids"].shape[1] > self.max_length:
                raise ValueError(
                    f"Multimodal batch sequence length {proc_out['input_ids'].shape[1]} exceeds "
                    f"max_length={self.max_length}; refusing to truncate past image placeholders."
                )
            input_ids = proc_out["input_ids"]
            attention_mask = proc_out["attention_mask"]
            labels = torch.full_like(input_ids, -100)
            for b_idx in range(input_ids.shape[0]):
                ids_list = input_ids[b_idx].tolist()
                lbl = build_assistant_only_labels(
                    ids_list,
                    self.asst_start_ids,
                    self.im_end_id,
                    tool_resp_start_id=self.tool_resp_start_id,
                    tool_resp_end_id=self.tool_resp_end_id,
                )
                labels[b_idx] = torch.tensor(lbl, dtype=torch.long)
            labels[attention_mask == 0] = -100
            out = dict(proc_out)
            out["labels"] = labels
            return out

        # Fast pure-text path
        encoded_ids: List[List[int]] = []
        encoded_labels: List[List[int]] = []
        for item in batch:
            ids = self.tokenizer.encode(
                item["rendered_text"],
                add_special_tokens=False,
                truncation=True,
                max_length=self.max_length,
            )
            lbl = build_assistant_only_labels(
                ids,
                self.asst_start_ids,
                self.im_end_id,
                tool_resp_start_id=self.tool_resp_start_id,
                tool_resp_end_id=self.tool_resp_end_id,
            )
            encoded_ids.append(ids)
            encoded_labels.append(lbl)

        max_len = max(len(x) for x in encoded_ids)
        bs = len(batch)
        input_ids = torch.full((bs, max_len), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
        labels = torch.full((bs, max_len), -100, dtype=torch.long)

        for i, (ids, lbl) in enumerate(zip(encoded_ids, encoded_labels)):
            L = len(ids)
            input_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
            attention_mask[i, :L] = 1
            labels[i, :L] = torch.tensor(lbl, dtype=torch.long)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

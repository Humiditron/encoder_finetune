"""Streaming Parquet GEC dataset, first-subword alignment, and dynamic collator."""

from __future__ import annotations

__all__ = [
    "EncodedExample",
    "GECDataCollator",
    "ParquetGECDataset",
    "align_subword_labels",
    "count_shard_rows",
]

import random
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pyarrow.parquet as pq

from gec_engine.train import IGNORE_INDEX

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path


@dataclass(frozen=True, slots=True)
class EncodedExample:
    """Single tokenized sentence with first-subword aligned tag & detect labels."""

    input_ids: list[int]
    attention_mask: list[int]
    tag_labels: list[int]
    detect_labels: list[int]


def count_shard_rows(shard_paths: list[Path]) -> int:
    """Return exact total row count across Parquet shards using file metadata."""
    return sum(pq.ParquetFile(p).metadata.num_rows for p in shard_paths)


def align_subword_labels(
    tokenizer: Any,
    source_tokens: list[str],
    *,
    tag_ids: list[int],
    detect_ids: list[int],
    max_seq_len: int = 128,
) -> EncodedExample:
    """Tokenize word list and align labels to each word's first subword only.

    Word index 0 is ``$START`` (mapped to ``[CLS]`` / position 0 in ModernBERT
    so sentence-initial ``$APPEND_*`` tags attach cleanly to the leading special
    token). Continuation subwords and trailing special tokens receive
    ``IGNORE_INDEX`` (-100).

    Args:
        tokenizer: Hugging Face fast tokenizer (Ettin-68M / ModernBERT).
        source_tokens: Word list beginning with ``$START``.
        tag_ids: Word-level edit tag IDs parallel to ``source_tokens``.
        detect_ids: Word-level binary detect IDs parallel to ``source_tokens``.
        max_seq_len: Hard subword sequence length clamp (default 128).

    Returns:
        ``EncodedExample`` ready for dynamic batch padding.
    """
    # Strip synthetic $START before word-level tokenization; map index 0 to [CLS].
    words = source_tokens[1:]
    encoded = tokenizer(
        words,
        is_split_into_words=True,
        truncation=True,
        max_length=max_seq_len,
    )
    input_ids: list[int] = list(encoded["input_ids"])
    attention_mask: list[int] = list(encoded["attention_mask"])
    word_ids = encoded.word_ids()

    aligned_tags = [IGNORE_INDEX] * len(input_ids)
    aligned_detect = [IGNORE_INDEX] * len(input_ids)

    # Position 0 is [CLS] -> carries $START label (tag_ids[0], detect_ids[0]).
    if input_ids and tag_ids:
        aligned_tags[0] = int(tag_ids[0])
        aligned_detect[0] = int(detect_ids[0])

    seen_words: set[int] = set()
    for pos, wid in enumerate(word_ids):
        if wid is None or wid in seen_words:
            continue
        seen_words.add(wid)
        label_idx = wid + 1  # Offset by 1 for $START.
        if label_idx < len(tag_ids):
            aligned_tags[pos] = int(tag_ids[label_idx])
            aligned_detect[pos] = int(detect_ids[label_idx])

    return EncodedExample(
        input_ids=input_ids,
        attention_mask=attention_mask,
        tag_labels=aligned_tags,
        detect_labels=aligned_detect,
    )


@dataclass(frozen=True, slots=True)
class DatasetOptions:
    """Streaming and shuffling configuration for ``ParquetGECDataset``."""

    max_seq_len: int = 128
    shuffle: bool = True
    seed: int = 42
    shuffle_buffer_size: int = 4096


class ParquetGECDataset:
    """Memory-bounded streaming ``IterableDataset`` over zstd Parquet shards."""

    def __init__(
        self,
        shard_paths: list[Path],
        tokenizer: Any,
        *,
        options: DatasetOptions | None = None,
    ) -> None:
        """Initialize streaming Parquet dataset.

        Args:
            shard_paths: Ordered list of encoded Parquet shard files.
            tokenizer: Hugging Face fast tokenizer with ``<PROTECTED>`` registered.
            options: Optional ``DatasetOptions`` controlling sequence cap and shuffling.
        """
        opts = options or DatasetOptions()
        self._shard_paths = list(shard_paths)
        self._tokenizer = tokenizer
        self._max_seq_len = opts.max_seq_len
        self._shuffle = opts.shuffle
        self._seed = opts.seed
        self._shuffle_buffer_size = opts.shuffle_buffer_size
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        """Advance epoch counter for deterministic per-epoch shard shuffling."""
        self._epoch = epoch

    def _worker_shards(self) -> tuple[list[Path], random.Random]:
        """Partition shards cleanly across PyTorch DataLoader workers."""
        import torch.utils.data

        shards = list(self._shard_paths)
        rng = random.Random(self._seed + self._epoch)
        if self._shuffle:
            rng.shuffle(shards)

        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            shards = shards[worker_info.id :: worker_info.num_workers]
            rng = random.Random(self._seed + (self._epoch * 97) + worker_info.id)
        return shards, rng

    def _iter_raw_rows(self, shards: list[Path]) -> Iterator[dict[str, Any]]:
        """Stream rows from Parquet shards in bounded Arrow batches."""
        columns = ["source_tokens", "tag_ids", "detect_ids"]
        for path in shards:
            pf = pq.ParquetFile(path)
            for batch in pf.iter_batches(batch_size=1024, columns=columns):
                yield from batch.to_pylist()

    def __iter__(self) -> Iterator[EncodedExample]:
        """Yield tokenized, first-subword aligned ``EncodedExample`` items."""
        shards, rng = self._worker_shards()
        raw_iter = self._iter_raw_rows(shards)

        if not self._shuffle or self._shuffle_buffer_size <= 1:
            for row in raw_iter:
                yield align_subword_labels(
                    self._tokenizer,
                    row["source_tokens"],
                    tag_ids=row["tag_ids"],
                    detect_ids=row["detect_ids"],
                    max_seq_len=self._max_seq_len,
                )
            return

        buffer: list[dict[str, Any]] = []
        for row in raw_iter:
            buffer.append(row)
            if len(buffer) >= self._shuffle_buffer_size:
                idx = rng.randrange(len(buffer))
                buffer[idx], buffer[-1] = buffer[-1], buffer[idx]
                chosen = buffer.pop()
                yield align_subword_labels(
                    self._tokenizer,
                    chosen["source_tokens"],
                    tag_ids=chosen["tag_ids"],
                    detect_ids=chosen["detect_ids"],
                    max_seq_len=self._max_seq_len,
                )

        rng.shuffle(buffer)
        for chosen in buffer:
            yield align_subword_labels(
                self._tokenizer,
                chosen["source_tokens"],
                tag_ids=chosen["tag_ids"],
                detect_ids=chosen["detect_ids"],
                max_seq_len=self._max_seq_len,
            )


class GECDataCollator:
    """Dynamic-padding collator returning PyTorch tensors for dual-head GECToR."""

    def __init__(self, *, pad_token_id: int) -> None:
        """Initialize collator with tokenizer pad token ID."""
        self._pad_id = pad_token_id

    def __call__(self, batch: list[EncodedExample]) -> dict[str, Any]:
        """Pad variable-length examples to the longest sequence in the batch."""
        import torch

        max_len = max(len(item.input_ids) for item in batch)
        input_ids: list[list[int]] = []
        attention_mask: list[list[int]] = []
        tag_labels: list[list[int]] = []
        detect_labels: list[list[int]] = []

        for item in batch:
            pad_len = max_len - len(item.input_ids)
            input_ids.append(item.input_ids + [self._pad_id] * pad_len)
            attention_mask.append(item.attention_mask + [0] * pad_len)
            tag_labels.append(item.tag_labels + [IGNORE_INDEX] * pad_len)
            detect_labels.append(item.detect_labels + [IGNORE_INDEX] * pad_len)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "tag_labels": torch.tensor(tag_labels, dtype=torch.long),
            "detect_labels": torch.tensor(detect_labels, dtype=torch.long),
        }

"""End-to-end Track A Stage I-III Parquet shard preparation pipeline."""

__all__ = [
    "StageStats",
    "build_stage1_shards",
    "build_stage2_and_stage3_shards",
    "encode_staged_shards",
    "normalize_staged_shards",
    "run_full_pipeline",
]

import json
import random
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from gec_engine.config import PipelineConfig
from gec_engine.data.corruptor import corrupt_sentence
from gec_engine.data.download import iter_c4_200m_pairs, iter_fineweb_sentences
from gec_engine.data.hygiene import evaluate_pair, normalize_text
from gec_engine.data.protected import (
    SpanOverflowError,
    inject_protected_sentinel,
    mask_protected_spans,
)
from gec_engine.data.tagger import (
    TAG_INFLECT,
    TAG_SPELL,
    TagVocabulary,
    align_sentence_pair,
)

_STAGED_SCHEMA = pa.schema(
    [
        ("stage", pa.string()),
        ("split", pa.string()),
        ("source", pa.string()),
        ("target", pa.string()),
        ("source_tokens", pa.list_(pa.string())),
        ("tags", pa.list_(pa.string())),
        ("is_identity", pa.bool_()),
        ("has_protected", pa.bool_()),
        ("word_edits", pa.int8()),
        ("char_edit_ratio", pa.float32()),
    ]
)

_ENCODED_SCHEMA = pa.schema(
    [
        ("stage", pa.string()),
        ("split", pa.string()),
        ("source_tokens", pa.list_(pa.string())),
        ("tag_ids", pa.list_(pa.int32())),
        ("detect_ids", pa.list_(pa.int8())),
        ("is_identity", pa.bool_()),
        ("has_protected", pa.bool_()),
    ]
)


@dataclass(slots=True)
class StageStats:
    """Empirical throughput and rejection metrics for a prepared stage."""

    stage: str
    accepted_train: int = 0
    accepted_val: int = 0
    identity_rows: int = 0
    protected_rows: int = 0
    rejected_by_reason: Counter[str] = field(default_factory=Counter)

    def to_dict(self) -> dict[str, object]:
        """Serialize metrics to a JSON-compatible dictionary."""
        return {
            "stage": self.stage,
            "accepted_train": self.accepted_train,
            "accepted_val": self.accepted_val,
            "identity_rows": self.identity_rows,
            "protected_rows": self.protected_rows,
            "rejected_by_reason": dict(self.rejected_by_reason),
        }


class _ShardWriter:
    """Buffered zstd Parquet shard writer."""

    def __init__(
        self,
        output_dir: Path,
        schema: pa.Schema,
        *,
        shard_rows: int,
    ) -> None:
        self._output_dir = output_dir
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._schema = schema
        self._shard_rows = shard_rows
        self._buffer: list[dict[str, object]] = []
        self._shard_index = 0
        self.written_paths: list[Path] = []

    def add(self, row: dict[str, object]) -> None:
        """Append a row and flush when the shard buffer fills."""
        self._buffer.append(row)
        if len(self._buffer) >= self._shard_rows:
            self.flush()

    def flush(self) -> None:
        """Write buffered rows to the next numbered Parquet shard."""
        if not self._buffer:
            return
        path = self._output_dir / f"part-{self._shard_index:05d}.parquet"
        table = pa.Table.from_pylist(self._buffer, schema=self._schema)
        pq.write_table(table, path, compression="zstd")
        self.written_paths.append(path)
        self._buffer.clear()
        self._shard_index += 1


def _safe_mask(text: str, *, protected_token: str) -> str | None:
    """Mask Stage 1 protected spans or return None on span overflow."""
    try:
        return mask_protected_spans(text, protected_token=protected_token).masked_text
    except SpanOverflowError:
        return None


@dataclass(frozen=True, slots=True)
class _CleanRoomSpec:
    """Parameters governing a single clean-room synthetic generation stage."""

    stage: str
    target_train: int
    target_val: int
    shard_rows: int
    identity_ratio: float
    protected_rate: float
    max_corruptions: int


def _build_staged_row(
    source: str,
    target: str,
    config: PipelineConfig,
    *,
    stage: str,
    split: str,
    allow_identity: bool,
) -> tuple[dict[str, object] | None, str]:
    """Validate, align, and format a single candidate pair."""
    protected_tok = config.project.protected_token
    masked_src = _safe_mask(source, protected_token=protected_tok)
    masked_tgt = _safe_mask(target, protected_token=protected_tok)
    if masked_src is None or masked_tgt is None:
        return None, "span_overflow"
    if masked_src.count(protected_tok) != masked_tgt.count(protected_tok):
        return None, "sentinel_mismatch"

    decision = evaluate_pair(
        masked_src,
        masked_tgt,
        config.hygiene,
        allow_identity=allow_identity,
    )
    if not decision.accepted:
        return None, decision.reason

    aligned = align_sentence_pair(
        masked_src, masked_tgt, protected_token=protected_tok
    )
    row: dict[str, object] = {
        "stage": stage,
        "split": split,
        "source": masked_src,
        "target": masked_tgt,
        "source_tokens": list(aligned.source_tokens),
        "tags": list(aligned.tags),
        "is_identity": decision.word_edits == 0,
        "has_protected": protected_tok in masked_src,
        "word_edits": decision.word_edits,
        "char_edit_ratio": float(decision.char_edit_ratio),
    }
    return row, decision.reason


def build_stage1_shards(
    pairs: Iterable[tuple[str, str]],
    config: PipelineConfig,
    tag_counts: Counter[str],
    *,
    limit_rows: int | None = None,
) -> StageStats:
    """Filter, align, and stage Stage I (C4_200M) pairs into Parquet shards.

    Args:
        pairs: Stream of raw ``(source, target)`` pairs from C4_200M.
        config: Validated ``PipelineConfig``.
        tag_counts: Counter updated with observed training edit tags.
        limit_rows: Optional row cap for smoke tests.

    Returns:
        ``StageStats`` recording accepted and rejected row counts.
    """
    s1 = config.stage1_c4_200m
    target_train = min(s1.target_rows, limit_rows) if limit_rows else s1.target_rows
    target_val = min(s1.val_rows, max(1, target_train // 20)) if limit_rows else s1.val_rows

    train_writer = _ShardWriter(
        config.paths.staged_dir / "stage1" / "train",
        _STAGED_SCHEMA,
        shard_rows=s1.shard_rows,
    )
    val_writer = _ShardWriter(
        config.paths.staged_dir / "stage1" / "val",
        _STAGED_SCHEMA,
        shard_rows=max(1, s1.val_rows),
    )

    stats = StageStats(stage="stage1")
    total_goal = target_train + target_val
    pbar = tqdm(total=total_goal, desc="Stage I (C4_200M)", unit="rows")

    for source, target in pairs:
        if stats.accepted_train >= target_train and stats.accepted_val >= target_val:
            break
        split = "val" if stats.accepted_val < target_val else "train"
        row, reason = _build_staged_row(
            source,
            target,
            config,
            stage="stage1",
            split=split,
            allow_identity=False,
        )
        if row is None:
            stats.rejected_by_reason[reason] += 1
            continue

        if split == "val":
            val_writer.add(row)
            stats.accepted_val += 1
        else:
            train_writer.add(row)
            stats.accepted_train += 1
            tag_counts.update(row["tags"])  # type: ignore[arg-type]

        if row["has_protected"]:
            stats.protected_rows += 1
        pbar.update(1)

    pbar.close()
    train_writer.flush()
    val_writer.flush()
    return stats


def _generate_clean_room_stage(
    sentences: Iterator[str],
    config: PipelineConfig,
    tag_counts: Counter[str],
    *,
    spec: _CleanRoomSpec,
    rng: random.Random,
) -> StageStats:
    """Build Stage II or Stage III clean-room shards from permissive prose."""
    train_writer = _ShardWriter(
        config.paths.staged_dir / spec.stage / "train",
        _STAGED_SCHEMA,
        shard_rows=spec.shard_rows,
    )
    val_writer = _ShardWriter(
        config.paths.staged_dir / spec.stage / "val",
        _STAGED_SCHEMA,
        shard_rows=max(1, spec.target_val),
    )
    stats = StageStats(stage=spec.stage)
    protected_tok = config.project.protected_token
    pbar = tqdm(
        total=spec.target_train + spec.target_val,
        desc=f"{spec.stage} (clean-room)",
        unit="rows",
    )

    for clean_sent in sentences:
        if (
            stats.accepted_train >= spec.target_train
            and stats.accepted_val >= spec.target_val
        ):
            break

        is_identity = spec.identity_ratio > 0.0 and rng.random() < spec.identity_ratio
        if is_identity:
            source, target = clean_sent, clean_sent
        else:
            corrupted = corrupt_sentence(
                clean_sent,
                rng,
                max_corruptions=spec.max_corruptions,
                protected_token=protected_tok,
            )
            source, target = corrupted.corrupted, corrupted.clean

        if rng.random() < spec.protected_rate:
            source, target = inject_protected_sentinel(
                source, target, rng, protected_token=protected_tok
            )

        split = "val" if stats.accepted_val < spec.target_val else "train"
        row, reason = _build_staged_row(
            source,
            target,
            config,
            stage=spec.stage,
            split=split,
            allow_identity=is_identity,
        )
        if row is None:
            stats.rejected_by_reason[reason] += 1
            continue

        if split == "val":
            val_writer.add(row)
            stats.accepted_val += 1
        else:
            train_writer.add(row)
            stats.accepted_train += 1
            tag_counts.update(row["tags"])  # type: ignore[arg-type]

        if row["is_identity"]:
            stats.identity_rows += 1
        if row["has_protected"]:
            stats.protected_rows += 1
        pbar.update(1)

    pbar.close()
    train_writer.flush()
    val_writer.flush()
    return stats


def build_stage2_and_stage3_shards(
    sentences: Iterable[str],
    config: PipelineConfig,
    tag_counts: Counter[str],
    *,
    limit_rows: int | None = None,
) -> tuple[StageStats, StageStats]:
    """Generate disjoint Stage II and Stage III shards from clean English prose.

    Args:
        sentences: Stream of clean permissive English sentences.
        config: Validated ``PipelineConfig``.
        tag_counts: Counter updated with observed training edit tags.
        limit_rows: Optional row cap per stage for smoke tests.

    Returns:
        Tuple of ``(stage2_stats, stage3_stats)``.
    """
    rng = random.Random(config.project.seed)
    sent_iter = iter(sentences)

    s2 = config.stage2_clean_room
    s2_train = min(s2.target_rows, limit_rows) if limit_rows else s2.target_rows
    s2_val = min(s2.val_rows, max(1, s2_train // 20)) if limit_rows else s2.val_rows
    stats2 = _generate_clean_room_stage(
        sent_iter,
        config,
        tag_counts,
        spec=_CleanRoomSpec(
            stage="stage2",
            target_train=s2_train,
            target_val=s2_val,
            shard_rows=s2.shard_rows,
            identity_ratio=0.0,
            protected_rate=s2.protected_injection_rate,
            max_corruptions=s2.max_corruptions_per_sentence,
        ),
        rng=rng,
    )

    s3 = config.stage3_polish
    s3_train = min(s3.target_rows, limit_rows) if limit_rows else s3.target_rows
    s3_val = min(s3.val_rows, max(1, s3_train // 20)) if limit_rows else s3.val_rows
    stats3 = _generate_clean_room_stage(
        sent_iter,
        config,
        tag_counts,
        spec=_CleanRoomSpec(
            stage="stage3",
            target_train=s3_train,
            target_val=s3_val,
            shard_rows=s3.shard_rows,
            identity_ratio=s3.identity_ratio,
            protected_rate=s3.protected_injection_rate,
            max_corruptions=s3.max_corruptions_per_sentence,
        ),
        rng=rng,
    )
    return stats2, stats3


def encode_staged_shards(
    config: PipelineConfig,
    vocab: TagVocabulary,
) -> dict[str, int]:
    """Encode all staged Parquet shards into compact integer-ID Colab shards.

    Args:
        config: Validated ``PipelineConfig``.
        vocab: Built 5,000-label ``TagVocabulary``.

    Returns:
        Summary counters of encoded rows, ``$SPELL`` tags, and ``$INFLECT`` tags.
    """
    from gec_engine.data.tagger import AlignedSentence  # noqa: PLC0415

    staged_files = sorted(config.paths.staged_dir.rglob("*.parquet"))
    summary = {"encoded_rows": 0, "spell_tags": 0, "inflect_tags": 0}
    spell_id = vocab.encode_aligned(
        AlignedSentence(("$START",), (TAG_SPELL,), (1,))
    )[0][0]
    inflect_prefix = TAG_INFLECT

    for src_path in staged_files:
        rel = src_path.relative_to(config.paths.staged_dir)
        dst_path = config.paths.shards_dir / rel
        dst_path.parent.mkdir(parents=True, exist_ok=True)

        table = pq.read_table(src_path)
        rows = table.to_pylist()
        encoded_rows: list[dict[str, object]] = []

        for row in rows:
            aligned = AlignedSentence(
                source_tokens=tuple(row["source_tokens"]),
                tags=tuple(row["tags"]),
                detect_labels=tuple(0 if t == "$KEEP" else 1 for t in row["tags"]),
            )
            tag_ids, detect_ids = vocab.encode_aligned(aligned)
            summary["spell_tags"] += sum(1 for tid in tag_ids if tid == spell_id)
            summary["inflect_tags"] += sum(
                1 for t in row["tags"] if str(t).startswith(inflect_prefix)
            )
            encoded_rows.append(
                {
                    "stage": row["stage"],
                    "split": row["split"],
                    "source_tokens": row["source_tokens"],
                    "tag_ids": tag_ids,
                    "detect_ids": detect_ids,
                    "is_identity": row["is_identity"],
                    "has_protected": row["has_protected"],
                }
            )

        out_table = pa.Table.from_pylist(encoded_rows, schema=_ENCODED_SCHEMA)
        pq.write_table(out_table, dst_path, compression="zstd")
        summary["encoded_rows"] += len(encoded_rows)

    return summary


def normalize_staged_shards(config: PipelineConfig) -> dict[str, object]:
    """Normalize Unicode/typographic chars in existing staged shards and re-encode.

    Only re-aligns rows whose ``source`` or ``target`` actually changes under
    ``normalize_text()``, then rebuilds the 5,000-tag vocabulary and refreshes
    ``data/shards/**/*.parquet`` without re-streaming raw C4_200M archives.

    Args:
        config: Validated ``PipelineConfig``.

    Returns:
        Summary dictionary of scanned rows, modified rows, and encoding stats.
    """
    staged_files = sorted(config.paths.staged_dir.rglob("*.parquet"))
    if not staged_files:
        msg = f"No staged Parquet shards found under {config.paths.staged_dir}"
        raise FileNotFoundError(msg)

    protected_tok = config.project.protected_token
    tag_counts: Counter[str] = Counter()
    scanned_rows = 0
    realigned_rows = 0

    for shard_path in tqdm(staged_files, desc="Normalizing staged shards", unit="shard"):
        rows = pq.read_table(shard_path).to_pylist()
        shard_dirty = False

        for row in rows:
            scanned_rows += 1
            src = str(row["source"])
            tgt = str(row["target"])
            norm_src = normalize_text(src)
            norm_tgt = normalize_text(tgt)
            if norm_src != src or norm_tgt != tgt:
                aligned = align_sentence_pair(
                    norm_src, norm_tgt, protected_token=protected_tok
                )
                row["source"] = norm_src
                row["target"] = norm_tgt
                row["source_tokens"] = list(aligned.source_tokens)
                row["tags"] = list(aligned.tags)
                realigned_rows += 1
                shard_dirty = True

            if row["split"] == "train":
                tag_counts.update(row["tags"])

        if shard_dirty:
            table = pa.Table.from_pylist(rows, schema=_STAGED_SCHEMA)
            pq.write_table(table, shard_path, compression="zstd")

    vocab = TagVocabulary.build_from_counts(
        tag_counts, max_size=config.project.tag_vocab_size
    )
    vocab_path = vocab.save(config.paths.vocab_dir)
    encoding_summary = encode_staged_shards(config, vocab)

    return {
        "scanned_rows": scanned_rows,
        "realigned_rows": realigned_rows,
        "tag_vocab_size": len(vocab),
        "vocab_path": str(vocab_path),
        "encoding": encoding_summary,
    }


def run_full_pipeline(
    config: PipelineConfig,
    *,
    stage: str = "all",
    limit_rows: int | None = None,
) -> dict[str, object]:
    """Execute staged filtering, 5k vocab construction, and final Parquet encoding.

    Args:
        config: Validated ``PipelineConfig``.
        stage: One of ``"all"``, ``"stage1"``, ``"stage2"``, or ``"stage3"``.
        limit_rows: Optional row cap per stage for fast verification runs.

    Returns:
        Manifest dictionary persisted to ``data/shards/manifest.json``.
    """
    tag_counts: Counter[str] = Counter()
    stage_reports: dict[str, object] = {}

    if stage in {"all", "stage1"} and config.stage1_c4_200m.enabled:
        c4_zip = config.paths.raw_dir / "c4_200m" / "data.zip"
        stats1 = build_stage1_shards(
            iter_c4_200m_pairs(c4_zip), config, tag_counts, limit_rows=limit_rows
        )
        stage_reports["stage1"] = stats1.to_dict()

    if stage in {"all", "stage2", "stage3"} and (
        config.stage2_clean_room.enabled or config.stage3_polish.enabled
    ):
        fineweb_files = sorted((config.paths.raw_dir / "fineweb_edu").rglob("*.parquet"))
        if not fineweb_files:
            msg = f"No FineWeb-EDU Parquet files found under {config.paths.raw_dir / 'fineweb_edu'}"
            raise FileNotFoundError(msg)
        stats2, stats3 = build_stage2_and_stage3_shards(
            iter_fineweb_sentences(fineweb_files),
            config,
            tag_counts,
            limit_rows=limit_rows,
        )
        stage_reports["stage2"] = stats2.to_dict()
        stage_reports["stage3"] = stats3.to_dict()

    vocab = TagVocabulary.build_from_counts(
        tag_counts, max_size=config.project.tag_vocab_size
    )
    vocab_path = vocab.save(config.paths.vocab_dir)
    encoding_summary = encode_staged_shards(config, vocab)

    manifest: dict[str, object] = {
        "track": config.project.track,
        "backbone_model": config.project.backbone_model,
        "tag_vocab_size": len(vocab),
        "vocab_path": str(vocab_path),
        "stages": stage_reports,
        "encoding": encoding_summary,
    }
    config.paths.shards_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = config.paths.shards_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest

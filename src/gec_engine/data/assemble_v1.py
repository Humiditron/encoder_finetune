"""v1.0.0 dataset assembler: Stage I re-alignment + Gemini-distilled Stage II/III + clean vocab v2."""

from __future__ import annotations

__all__ = [
    "AssembleV1Summary",
    "assemble_v1_dataset",
]

import json
import random
from collections import Counter
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from gec_engine.data.corruptor import corrupt_sentence
from gec_engine.data.download import iter_fineweb_sentences
from gec_engine.data.hygiene import evaluate_pair, normalize_text
from gec_engine.data.pipeline import _ENCODED_SCHEMA, _STAGED_SCHEMA, _ShardWriter
from gec_engine.data.polish_v2 import (
    _corrupt_targeted_confusable,
    _sample_synthetic_conversational_pair,
)
from gec_engine.data.protected import inject_protected_sentinel, mask_protected_spans
from gec_engine.data.tagger import (
    TAG_INFLECT,
    TAG_SPELL,
    AlignedSentence,
    TagVocabulary,
    align_sentence_pair,
)

if TYPE_CHECKING:
    from pathlib import Path

    from gec_engine.config import PipelineConfig

_PROTECTED_RATE = 0.15
_CLEAN_SAMPLE_PROB = 0.30
_PAREN_HARD_NEG_PROB = 0.15
_CONVERSATIONAL_PROB = 0.15
_CONFUSABLE_CUM_PROB = 0.55

_PARENTHETICAL_HARD_NEGATIVES: tuple[str, ...] = (
    "The committee, however, approved the final budget without any objections.",
    "The benchmark results, therefore, confirm that CPU latency remains under budget.",
    "This configuration, moreover, keeps idle memory below sixty-five megabytes.",
    "The local engine, consequently, never sends private user documents over the network.",
    "Their engineering team, however, tested the patch on three different machines.",
    "It's clear, therefore, that they're ready to deploy their update over there.",
    "The principal scientist, however, insisted on verifying every principle first.",
    "The stationary sensor, moreover, had no measurable effect on battery life.",
    "Each volunteer must calibrate their own equipment before the shift begins.",
    "Neither the lead developer nor the reviewers were aware of the edge case.",
)


@dataclass(frozen=True, slots=True)
class AssembleV1Summary:
    """Empirical metrics emitted after assembling the v1.0.0 training dataset."""

    stage1_train: int
    stage1_val: int
    stage2_train: int
    stage2_val: int
    stage3_train: int
    stage3_val: int
    distilled_rows_used: int
    tag_vocab_size: int
    shards_dir: str
    vocab_dir: str


def _realign_stage1(
    src_stage1_dir: Path,
    dst_staged_dir: Path,
    *,
    protected_token: str,
    tag_counts: Counter[str],
) -> tuple[int, int]:
    """Re-align existing Stage I C4_200M shards with v1.0.0 directional aligner."""
    files = sorted(src_stage1_dir.rglob("*.parquet"))
    if not files:
        msg = f"No Stage I staged shards found under {src_stage1_dir}"
        raise FileNotFoundError(msg)

    train_n = 0
    val_n = 0
    for path in tqdm(files, desc="Re-aligning Stage I (v1.0.0)", unit="shard"):
        rel = path.relative_to(src_stage1_dir)
        out_path = dst_staged_dir / "stage1" / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)

        rows = pq.read_table(path).to_pylist()
        updated: list[dict[str, object]] = []
        for row in rows:
            src = normalize_text(str(row["source"]))
            tgt = normalize_text(str(row["target"]))
            aligned = align_sentence_pair(src, tgt, protected_token=protected_token)
            row["source"] = src
            row["target"] = tgt
            row["source_tokens"] = list(aligned.source_tokens)
            row["tags"] = list(aligned.tags)
            updated.append(row)
            if row["split"] == "train":
                train_n += 1
                tag_counts.update(aligned.tags)
            else:
                val_n += 1

        pq.write_table(
            pa.Table.from_pylist(updated, schema=_STAGED_SCHEMA),
            out_path,
            compression="zstd",
        )
    return train_n, val_n


def _load_distilled_rows(distilled_dir: Path) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Load all Gemini-distilled Parquet files split into (errorful, identity)."""
    files = sorted(distilled_dir.glob("*.parquet"))
    if not files:
        msg = f"No distilled Parquet files found under {distilled_dir}"
        raise FileNotFoundError(msg)

    errorful: list[dict[str, object]] = []
    identity: list[dict[str, object]] = []
    for path in files:
        for row in pq.read_table(path).to_pylist():
            if row["is_identity"]:
                identity.append(row)
            else:
                errorful.append(row)
    return errorful, identity


def _make_staged_dict(
    src: str,
    tgt: str,
    *,
    stage: str,
    protected_token: str,
    is_identity: bool,
) -> dict[str, object]:
    """Align and format one staged row dictionary."""
    aligned = align_sentence_pair(src, tgt, protected_token=protected_token)
    return {
        "stage": stage,
        "split": "train",
        "source": src,
        "target": tgt,
        "source_tokens": list(aligned.source_tokens),
        "tags": list(aligned.tags),
        "is_identity": is_identity,
        "has_protected": protected_token in src,
        "word_edits": 0 if is_identity else 1,
        "char_edit_ratio": 0.0 if is_identity else 0.05,
    }


def _try_build_clean_hard_neg(
    sent: str,
    config: PipelineConfig,
    rng: random.Random,
) -> dict[str, object] | None:
    """Build one clean F0_HARD_NEG row (including parentheticals and <PROTECTED>)."""
    prot_tok = config.project.protected_token
    cand = (
        rng.choice(_PARENTHETICAL_HARD_NEGATIVES)
        if rng.random() < _PAREN_HARD_NEG_PROB
        else mask_protected_spans(sent, protected_token=prot_tok).masked_text
    )
    if rng.random() < _PROTECTED_RATE:
        cand, _ = inject_protected_sentinel(cand, cand, rng, protected_token=prot_tok)
    if not evaluate_pair(cand, cand, config.hygiene, allow_identity=True).accepted:
        return None
    return _make_staged_dict(
        cand, cand, stage="stage3", protected_token=prot_tok, is_identity=True
    )


def _try_build_targeted_error(
    sent: str,
    config: PipelineConfig,
    rng: random.Random,
) -> dict[str, object] | None:
    """Build one targeted confusable, conversational, or general error row."""
    prot_tok = config.project.protected_token
    roll = rng.random()
    if roll < _CONVERSATIONAL_PROB:
        src, tgt = _sample_synthetic_conversational_pair(rng, clean_identity=False)
    elif roll < _CONFUSABLE_CUM_PROB:
        mut = _corrupt_targeted_confusable(sent, rng, protected_token=prot_tok)
        if mut is None:
            return None
        src, tgt = mut, sent
    else:
        res = corrupt_sentence(sent, rng, max_corruptions=2, protected_token=prot_tok)
        src, tgt = res.corrupted, res.clean

    if rng.random() < _PROTECTED_RATE:
        src, tgt = inject_protected_sentinel(src, tgt, rng, protected_token=prot_tok)
    if not evaluate_pair(src, tgt, config.hygiene, allow_identity=False).accepted:
        return None
    return _make_staged_dict(
        src, tgt, stage="stage2", protected_token=prot_tok, is_identity=False
    )


def _generate_targeted_supplement(
    config: PipelineConfig,
    *,
    target_errorful: int,
    target_clean_hard_neg: int,
    seed: int,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Generate targeted confusable/syntax errorful rows and clean hard negatives."""
    fineweb_files = sorted((config.paths.raw_dir / "fineweb_edu").rglob("*.parquet"))
    if not fineweb_files:
        msg = f"No FineWeb-EDU Parquet files found under {config.paths.raw_dir / 'fineweb_edu'}"
        raise FileNotFoundError(msg)

    rng = random.Random(seed)
    err_rows: list[dict[str, object]] = []
    clean_rows: list[dict[str, object]] = []
    pbar = tqdm(
        total=target_errorful + target_clean_hard_neg,
        desc="Generating targeted syntax & hard negatives",
        unit="rows",
    )
    for raw_sent in iter_fineweb_sentences(fineweb_files):
        if len(err_rows) >= target_errorful and len(clean_rows) >= target_clean_hard_neg:
            break
        sent = normalize_text(raw_sent)
        if not sent:
            continue
        if len(clean_rows) < target_clean_hard_neg and rng.random() < _CLEAN_SAMPLE_PROB:
            row = _try_build_clean_hard_neg(sent, config, rng)
            if row is not None:
                clean_rows.append(row)
                pbar.update(1)
            continue
        if len(err_rows) < target_errorful:
            row = _try_build_targeted_error(sent, config, rng)
            if row is not None:
                err_rows.append(row)
                pbar.update(1)

    pbar.close()
    return err_rows, clean_rows


def _write_stage_split(
    rows: list[dict[str, object]],
    dst_dir: Path,
    *,
    stage: str,
    val_and_shard: tuple[int, int],
    tag_counts: Counter[str],
) -> tuple[int, int]:
    """Split rows into train/val and write zstd staged Parquet shards."""
    val_count, shard_rows = val_and_shard
    val_rows = rows[:val_count]
    train_rows = rows[val_count:]

    train_writer = _ShardWriter(dst_dir / stage / "train", _STAGED_SCHEMA, shard_rows=shard_rows)
    val_writer = _ShardWriter(dst_dir / stage / "val", _STAGED_SCHEMA, shard_rows=max(1, val_count))

    for row in val_rows:
        row["stage"] = stage
        row["split"] = "val"
        val_writer.add(row)
    for row in train_rows:
        row["stage"] = stage
        row["split"] = "train"
        train_writer.add(row)
        tag_counts.update(row["tags"])  # type: ignore[arg-type]

    train_writer.flush()
    val_writer.flush()
    return len(train_rows), len(val_rows)


def _encode_all_v1(
    staged_v1_dir: Path,
    shards_v1_dir: Path,
    vocab: TagVocabulary,
) -> dict[str, int]:
    """Encode staged v1.0.0 shards into compact integer-ID Parquet files."""
    files = sorted(staged_v1_dir.rglob("*.parquet"))
    summary = {"encoded_rows": 0, "spell_tags": 0, "inflect_tags": 0}
    spell_id = vocab.encode_aligned(AlignedSentence(("$START",), (TAG_SPELL,), (1,)))[0][0]

    for src_path in tqdm(files, desc="Encoding v1.0.0 shards", unit="shard"):
        rel = src_path.relative_to(staged_v1_dir)
        dst_path = shards_v1_dir / rel
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        encoded_rows: list[dict[str, object]] = []

        for row in pq.read_table(src_path).to_pylist():
            aligned = AlignedSentence(
                source_tokens=tuple(row["source_tokens"]),
                tags=tuple(row["tags"]),
                detect_labels=tuple(0 if t == "$KEEP" else 1 for t in row["tags"]),
            )
            tag_ids, detect_ids = vocab.encode_aligned(aligned)
            summary["spell_tags"] += sum(1 for tid in tag_ids if tid == spell_id)
            summary["inflect_tags"] += sum(
                1 for t in row["tags"] if str(t).startswith(TAG_INFLECT)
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

        pq.write_table(
            pa.Table.from_pylist(encoded_rows, schema=_ENCODED_SCHEMA),
            dst_path,
            compression="zstd",
        )
        summary["encoded_rows"] += len(encoded_rows)
    return summary


def assemble_v1_dataset(
    config: PipelineConfig,
    *,
    supplement_errorful: int = 150_000,
    stage3_total: int = 120_000,
    seed: int = 2026,
) -> AssembleV1Summary:
    """Assemble clean v1.0.0 Stage I-III shards and 5k vocab v2 for Colab L4.

    Args:
        config: Validated ``PipelineConfig``.
        supplement_errorful: Targeted structural/confusable rows added to Stage II.
        stage3_total: Total Stage III polish rows (60% edits / 40% clean hard negs).
        seed: Deterministic RNG seed.

    Returns:
        ``AssembleV1Summary`` with exact row counts and output paths.
    """
    rng = random.Random(seed)
    prot_tok = config.project.protected_token
    staged_v1 = config.paths.staged_dir.parent / "staged_v1"
    shards_v1 = config.paths.shards_dir.parent / "shards_v1"
    vocab_v1 = config.paths.vocab_dir.parent / "vocab_v1"
    tag_counts: Counter[str] = Counter()

    s1_train, s1_val = _realign_stage1(
        config.paths.staged_dir / "stage1",
        staged_v1,
        protected_token=prot_tok,
        tag_counts=tag_counts,
    )

    ascii_distilled = config.paths.staged_dir.parent / "staged_ascii" / "distilled"
    distilled_src = (
        ascii_distilled
        if ascii_distilled.is_dir() and any(ascii_distilled.glob("*.parquet"))
        else (config.paths.staged_dir / "distilled")
    )
    dist_err, dist_id = _load_distilled_rows(distilled_src)
    rng.shuffle(dist_err)
    rng.shuffle(dist_id)

    stage3_clean_goal = int(stage3_total * 0.40)
    stage3_err_goal = stage3_total - stage3_clean_goal
    extra_clean_needed = max(0, stage3_clean_goal - len(dist_id))

    supp_err, supp_clean = _generate_targeted_supplement(
        config,
        target_errorful=supplement_errorful,
        target_clean_hard_neg=extra_clean_needed,
        seed=seed + 7,
    )

    stage2_pool: list[dict[str, object]] = [
        _make_staged_dict(
            str(r["source"]), str(r["target"]),
            stage="stage2", protected_token=prot_tok, is_identity=False,
        )
        for r in dist_err
    ] + supp_err
    rng.shuffle(stage2_pool)
    s2_train, s2_val = _write_stage_split(
        stage2_pool, staged_v1, stage="stage2", val_and_shard=(5_000, 100_000), tag_counts=tag_counts
    )

    stage3_err_pool = stage2_pool[:stage3_err_goal]
    stage3_clean_pool: list[dict[str, object]] = [
        _make_staged_dict(
            str(r["source"]), str(r["target"]),
            stage="stage3", protected_token=prot_tok, is_identity=True,
        )
        for r in dist_id[:stage3_clean_goal]
    ] + supp_clean
    stage3_pool = stage3_err_pool + stage3_clean_pool[:stage3_clean_goal]
    rng.shuffle(stage3_pool)
    s3_train, s3_val = _write_stage_split(
        stage3_pool, staged_v1, stage="stage3", val_and_shard=(4_000, 40_000), tag_counts=tag_counts
    )

    vocab = TagVocabulary.build_from_counts(tag_counts, max_size=config.project.tag_vocab_size)
    vocab.save(vocab_v1)
    enc = _encode_all_v1(staged_v1, shards_v1, vocab)

    summary = AssembleV1Summary(
        stage1_train=s1_train,
        stage1_val=s1_val,
        stage2_train=s2_train,
        stage2_val=s2_val,
        stage3_train=s3_train,
        stage3_val=s3_val,
        distilled_rows_used=len(dist_err) + len(dist_id),
        tag_vocab_size=len(vocab),
        shards_dir=str(shards_v1),
        vocab_dir=str(vocab_v1),
    )
    (shards_v1 / "manifest.json").write_text(
        json.dumps({"summary": asdict(summary), "encoding": enc}, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary

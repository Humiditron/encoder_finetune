"""Targeted Stage III Polish v2 dataset builder for confusables, contractions, and prepositions."""

from __future__ import annotations

__all__ = [
    "PolishV2Summary",
    "build_stage3_polish_v2",
]

import json
import random
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from gec_engine.data.corruptor import (
    _CONFUSABLE_MAP,
    _PREPOSITION_SWAPS,
    _detokenize,
    _match_case,
    corrupt_sentence,
)
from gec_engine.data.download import iter_fineweb_sentences
from gec_engine.data.hygiene import evaluate_pair, normalize_text, tokenize_words
from gec_engine.data.pipeline import _ENCODED_SCHEMA
from gec_engine.data.protected import inject_protected_sentinel
from gec_engine.data.tagger import TagVocabulary, align_sentence_pair

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from gec_engine.config import PipelineConfig

# Conversational contraction & confusable frames underrepresented in academic web prose.
_CONTRACTION_SUBJECTS: tuple[tuple[str, str], ...] = (
    ("They're", "Their"),
    ("They're", "There"),
    ("It's", "Its"),
    ("You're", "Your"),
    ("Who's", "Whose"),
)

_CONTRACTION_VERBS_PLURAL: tuple[str, ...] = (
    "going to deploy the update",
    "planning to test the patch",
    "working on the new release",
    "building a faster engine",
    "running the benchmark right now",
    "waiting for the build to finish",
    "reviewing the pull request today",
    "checking the latency numbers",
    "updating the documentation soon",
    "preparing the final package",
)

_CONTRACTION_PREDICATES_ITS: tuple[str, ...] = (
    "a great day to ship local software",
    "going to rain later this afternoon",
    "important to verify every threshold",
    "hard to beat sub-second CPU latency",
    "already running in the background",
    "time to run the calibration suite",
    "much faster than autoregressive decoding",
    "ready for the final release check",
    "clear that the fix resolved the crash",
    "better to keep the worker isolated",
)

_AFFECT_EFFECT_PAIRS: tuple[tuple[str, str], ...] = (
    ("The policy change will affect every user on the server.", "The policy change will effect every user on the server."),
    ("This update could affect startup latency on older laptops.", "This update could effect startup latency on older laptops."),
    ("Higher temperatures directly affect battery longevity.", "Higher temperatures directly effect battery longevity."),
    ("Network jitter will not affect local offline inference.", "Network jitter will not effect local offline inference."),
    ("The new rule had an immediate effect on response times.", "The new rule had an immediate affect on response times."),
    ("Quantization had a minimal effect on model accuracy.", "Quantization had a minimal affect on model accuracy."),
    ("The side effect was caught during the soak test.", "The side affect was caught during the soak test."),
    ("We measured the full effect across three thousand rows.", "We measured the full affect across three thousand rows."),
)

_COLLOCATION_PREP_PAIRS: tuple[tuple[str, str], ...] = (
    ("He is very good at writing Rust code.", "He is very good in writing Rust code."),
    ("She is skilled at debugging memory leaks.", "She is skilled in debugging memory leaks."),
    ("They are interested in local inference engines.", "They are interested on local inference engines."),
    ("The result depends on the calibration split.", "The result depends of the calibration split."),
    ("This version is different from the baseline.", "This version is different than the baseline."),
    ("The system is capable of sub-second latency.", "The system is capable to sub-second latency."),
    ("We arrived at the office before noon.", "We arrived in the office before noon."),
    ("Please focus on the precision gate first.", "Please focus at the precision gate first."),
)

_HIGH_PRIORITY_CONFUSABLES: frozenset[str] = frozenset(_CONFUSABLE_MAP)


@dataclass(frozen=True, slots=True)
class PolishV2Summary:
    """Summary metrics emitted after building Stage III Polish v2 shards."""

    train_rows: int
    val_rows: int
    confusable_rows: int
    general_error_rows: int
    identity_rows: int
    protected_rows: int
    output_dir: str


def _corrupt_targeted_confusable(
    clean_sent: str,
    rng: random.Random,
    *,
    protected_token: str,
) -> str | None:
    """Introduce a single targeted confusable or preposition swap."""
    tokens = tokenize_words(clean_sent)
    conf_indices = [
        idx
        for idx, tok in enumerate(tokens)
        if tok != protected_token and tok.lower() in _HIGH_PRIORITY_CONFUSABLES
    ]
    if conf_indices:
        idx = rng.choice(conf_indices)
        gold = tokens[idx]
        alt = _match_case(gold, rng.choice(_CONFUSABLE_MAP[gold.lower()]))
        if alt != gold:
            mutated = list(tokens)
            mutated[idx] = alt
            return _detokenize(mutated)

    prep_indices = [
        idx
        for idx, tok in enumerate(tokens)
        if tok != protected_token and tok.lower() in _PREPOSITION_SWAPS
    ]
    if prep_indices:
        idx = rng.choice(prep_indices)
        gold = tokens[idx]
        alt = _match_case(gold, rng.choice(_PREPOSITION_SWAPS[gold.lower()]))
        if alt != gold:
            mutated = list(tokens)
            mutated[idx] = alt
            return _detokenize(mutated)
    return None


def _sample_synthetic_conversational_pair(
    rng: random.Random,
    *,
    clean_identity: bool,
) -> tuple[str, str]:
    """Generate a high-value contraction/affect/collocation pair."""
    bucket = rng.random()
    if bucket < 0.45:
        gold_subj, bad_subj = rng.choice(_CONTRACTION_SUBJECTS)
        if gold_subj == "It's":
            pred = rng.choice(_CONTRACTION_PREDICATES_ITS)
        elif gold_subj == "Who's":
            pred = rng.choice(_CONTRACTION_VERBS_PLURAL).replace("going", "coming")
        else:
            pred = rng.choice(_CONTRACTION_VERBS_PLURAL)
        tail = rng.choice((".", " tomorrow.", " this week.", " on Monday."))
        clean = f"{gold_subj} {pred}{tail}"
        corrupted = clean if clean_identity else f"{bad_subj} {pred}{tail}"
        return corrupted, clean

    if bucket < 0.75:
        clean, bad = rng.choice(_AFFECT_EFFECT_PAIRS)
        return (clean if clean_identity else bad), clean

    clean, bad = rng.choice(_COLLOCATION_PREP_PAIRS)
    return (clean if clean_identity else bad), clean


def _encode_pair(
    source: str,
    target: str,
    vocab: TagVocabulary,
    *,
    stage: str,
    split: str,
    protected_token: str,
    is_identity: bool,
) -> dict[str, object]:
    """Align and encode one pair using the frozen 5,000-tag vocabulary."""
    aligned = align_sentence_pair(source, target, protected_token=protected_token)
    tag_ids, detect_ids = vocab.encode_aligned(aligned)
    return {
        "stage": stage,
        "split": split,
        "source_tokens": list(aligned.source_tokens),
        "tag_ids": tag_ids,
        "detect_ids": detect_ids,
        "is_identity": is_identity,
        "has_protected": protected_token in source,
    }


def build_stage3_polish_v2(
    sentences: Iterable[str],
    config: PipelineConfig,
    vocab: TagVocabulary,
    *,
    target_train: int = 100_000,
    target_val: int = 2_500,
    seed: int = 2026,
) -> PolishV2Summary:
    """Build Stage III Polish v2 shards (40% identity, 35% confusables, 25% general).

    Reuses the existing 5,000-tag ``TagVocabulary`` so ``final_best/`` can resume
    directly for a ~6-minute Stage III polish without retraining Stages 0-II.

    Args:
        sentences: Stream of clean permissive English sentences.
        config: Validated ``PipelineConfig``.
        vocab: Existing frozen 5,000-tag ``TagVocabulary``.
        target_train: Number of training rows (default 100,000).
        target_val: Number of validation rows (default 2,500).
        seed: Deterministic RNG seed.

    Returns:
        ``PolishV2Summary`` with exact bucket counts and output path.
    """
    rng = random.Random(seed)
    prot_tok = config.project.protected_token
    prot_rate = config.stage3_polish.protected_injection_rate
    total_goal = target_train + target_val

    train_rows: list[dict[str, object]] = []
    val_rows: list[dict[str, object]] = []
    counts = {"confusable": 0, "general": 0, "identity": 0, "protected": 0}

    pbar = tqdm(total=total_goal, desc="Stage III Polish v2", unit="rows")
    for raw_sent in sentences:
        if len(train_rows) >= target_train and len(val_rows) >= target_val:
            break
        clean_sent = normalize_text(raw_sent)
        if not clean_sent:
            continue

        roll = rng.random()
        is_identity = roll < 0.40
        kind = "identity" if is_identity else ("confusable" if roll < 0.75 else "general")

        # Mix 12% synthetic conversational contraction/affect/collocation frames
        # so They're / It's / You're / affect / effect get strong signal.
        if kind in {"confusable", "identity"} and rng.random() < 0.12:
            source, target = _sample_synthetic_conversational_pair(
                rng, clean_identity=is_identity
            )
        elif kind == "identity":
            source, target = clean_sent, clean_sent
        elif kind == "confusable":
            mutated = _corrupt_targeted_confusable(
                clean_sent, rng, protected_token=prot_tok
            )
            if mutated is None:
                continue
            source, target = mutated, clean_sent
        else:
            res = corrupt_sentence(
                clean_sent, rng, max_corruptions=2, protected_token=prot_tok
            )
            source, target = res.corrupted, res.clean

        if rng.random() < prot_rate:
            source, target = inject_protected_sentinel(
                source, target, rng, protected_token=prot_tok
            )

        decision = evaluate_pair(
            source, target, config.hygiene, allow_identity=is_identity
        )
        if not decision.accepted:
            continue

        split = "val" if len(val_rows) < target_val else "train"
        row = _encode_pair(
            source,
            target,
            vocab,
            stage="stage3_v2",
            split=split,
            protected_token=prot_tok,
            is_identity=is_identity,
        )
        if split == "val":
            val_rows.append(row)
        else:
            train_rows.append(row)

        counts[kind] += 1
        if row["has_protected"]:
            counts["protected"] += 1
        pbar.update(1)

    pbar.close()
    out_root = config.paths.shards_dir / "stage3_v2"
    (out_root / "train").mkdir(parents=True, exist_ok=True)
    (out_root / "val").mkdir(parents=True, exist_ok=True)

    pq.write_table(
        pa.Table.from_pylist(train_rows, schema=_ENCODED_SCHEMA),
        out_root / "train" / "part-00000.parquet",
        compression="zstd",
    )
    pq.write_table(
        pa.Table.from_pylist(val_rows, schema=_ENCODED_SCHEMA),
        out_root / "val" / "part-00000.parquet",
        compression="zstd",
    )

    summary = PolishV2Summary(
        train_rows=len(train_rows),
        val_rows=len(val_rows),
        confusable_rows=counts["confusable"],
        general_error_rows=counts["general"],
        identity_rows=counts["identity"],
        protected_rows=counts["protected"],
        output_dir=str(out_root),
    )
    (out_root / "polish_v2_manifest.json").write_text(
        json.dumps(summary.__dict__ if hasattr(summary, "__dict__") else {
            "train_rows": summary.train_rows,
            "val_rows": summary.val_rows,
            "confusable_rows": summary.confusable_rows,
            "general_error_rows": summary.general_error_rows,
            "identity_rows": summary.identity_rows,
            "protected_rows": summary.protected_rows,
            "output_dir": summary.output_dir,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def run_build_polish_v2(
    config: PipelineConfig,
    *,
    target_train: int = 100_000,
    target_val: int = 2_500,
) -> PolishV2Summary:
    """Load existing vocab and FineWeb-EDU shard 0 to generate ``stage3_v2``."""
    vocab_path = config.paths.vocab_dir / "tag_vocab.json"
    vocab = TagVocabulary.load(vocab_path)
    fineweb_files = sorted((config.paths.raw_dir / "fineweb_edu").rglob("*.parquet"))
    if not fineweb_files:
        msg = f"No FineWeb-EDU Parquet files found under {config.paths.raw_dir / 'fineweb_edu'}"
        raise FileNotFoundError(msg)
    return build_stage3_polish_v2(
        iter_fineweb_sentences(fineweb_files),
        config,
        vocab,
        target_train=target_train,
        target_val=target_val,
    )

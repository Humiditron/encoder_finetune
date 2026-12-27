"""Disjoint clean-room builder for the 6,000-row SPEC-WG-EVAL-001 calibration set."""

__all__ = [
    "EvalBuildSummary",
    "build_eval_csv",
    "download_disjoint_fineweb_shard",
]

import csv
import random
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

from gec_engine.config import EvalSlotConfig
from gec_engine.data.corruptor import (
    _ARTICLE_SWAPS,
    _CONFUSABLE_MAP,
    _PREPOSITION_SWAPS,
    _apply_inflection_error,
    _apply_spelling_typo,
    _detokenize,
    _match_case,
)
from gec_engine.data.download import (
    DownloadError,
    _extract_clean_sentences,
    iter_fineweb_sentences,
)
from gec_engine.data.eval_slot import EvalRow
from gec_engine.data.hygiene import normalize_text, tokenize_words
from gec_engine.data.protected import inject_protected_sentinel


@dataclass(frozen=True, slots=True)
class EvalBuildSummary:
    """Counts emitted after generating a reviewable SPEC-WG-EVAL-001 CSV."""

    output_path: Path
    total_rows: int
    auto_correct_rows: int
    suggest_rows: int
    ignore_rows: int


def download_disjoint_fineweb_shard(
    raw_dir: Path,
    *,
    repo_id: str = "HuggingFaceFW/fineweb-edu",
    subset: str = "sample-10BT",
    shard_index: int = 1,
) -> Path:
    """Download a single disjoint FineWeb-EDU shard into ``raw_dir/fineweb_edu_eval``.

    Defaults to ``shard_index=1`` (skipping shard ``0`` used for Stage II/III
    training) so calibration/test prose never overlaps training shards.

    Args:
        raw_dir: Base raw data directory.
        repo_id: Hugging Face dataset repository ID.
        subset: Dataset subset (e.g. ``sample-10BT``).
        shard_index: Zero-based shard index to download (must be >= 1).

    Returns:
        Path to the downloaded disjoint Parquet shard.

    Raises:
        ValueError: If ``shard_index < 1``.
        DownloadError: If listing or downloading the shard fails.
    """
    if shard_index < 1:
        msg = "shard_index must be >= 1 to stay disjoint from training shard 0"
        raise ValueError(msg)

    target_dir = raw_dir / "fineweb_edu_eval"
    target_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"sample/{subset.removeprefix('sample-')}/"

    try:
        api = HfApi()
        files = sorted(
            f
            for f in api.list_repo_files(repo_id=repo_id, repo_type="dataset")
            if f.startswith(prefix) and f.endswith(".parquet")
        )
    except Exception as exc:
        msg = f"Failed to list shards in {repo_id}: {exc}"
        raise DownloadError(msg) from exc

    if shard_index >= len(files):
        msg = f"Requested shard_index={shard_index}, but only {len(files)} shards exist"
        raise DownloadError(msg)

    filename = files[shard_index]
    try:
        local_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
            local_dir=str(target_dir),
        )
    except Exception as exc:
        msg = f"Failed to download {repo_id}/{filename}: {exc}"
        raise DownloadError(msg) from exc
    return Path(local_path)


def _make_ignore_row(
    sentence: str,
    rng: random.Random,
    *,
    protected_token: str,
) -> EvalRow | None:
    """Construct a clean ``ignore`` row, preferring hard-negative confusables."""
    if rng.random() < 0.20:
        sentence, _ = inject_protected_sentinel(
            sentence, sentence, rng, protected_token=protected_token
        )
    tokens = tokenize_words(sentence)
    alpha_tokens = [
        tok for tok in tokens if tok != protected_token and tok.isalpha() and len(tok) >= 3
    ]
    if not alpha_tokens:
        return None
    hard_negatives = [tok for tok in alpha_tokens if tok.lower() in _CONFUSABLE_MAP]
    chosen = rng.choice(hard_negatives) if hard_negatives else rng.choice(alpha_tokens)
    return EvalRow(
        sentence=sentence,
        original=chosen,
        gold_word=chosen,
        expected_auth_tier="ignore",
    )


def _make_auto_correct_row(
    sentence: str,
    rng: random.Random,
    *,
    protected_token: str,
) -> EvalRow | None:
    """Construct an unambiguous mechanical-error ``auto_correct`` row."""
    tokens = tokenize_words(sentence)
    indices = [
        idx
        for idx, tok in enumerate(tokens)
        if tok != protected_token and tok.isalpha() and len(tok) >= 5
    ]
    rng.shuffle(indices)
    for idx in indices:
        gold = tokens[idx]
        corrupted = _apply_spelling_typo(gold, rng)
        if corrupted != gold:
            mutated = list(tokens)
            mutated[idx] = corrupted
            return EvalRow(
                sentence=_detokenize(mutated),
                original=corrupted,
                gold_word=gold,
                expected_auth_tier="auto_correct",
            )
    return None


def _make_suggest_row(
    sentence: str,
    rng: random.Random,
    *,
    protected_token: str,
) -> EvalRow | None:
    """Construct a contextual confusable, preposition, or inflection ``suggest`` row."""
    tokens = tokenize_words(sentence)
    indices = [
        idx
        for idx, tok in enumerate(tokens)
        if tok != protected_token and tok.isalpha()
    ]
    rng.shuffle(indices)

    for idx in indices:
        gold = tokens[idx]
        lower = gold.lower()
        replacement: str | None = None
        if lower in _CONFUSABLE_MAP:
            replacement = _match_case(gold, rng.choice(_CONFUSABLE_MAP[lower]))
        elif lower in _PREPOSITION_SWAPS:
            replacement = _match_case(gold, rng.choice(_PREPOSITION_SWAPS[lower]))
        elif lower in _ARTICLE_SWAPS:
            cand = rng.choice([c for c in _ARTICLE_SWAPS[lower] if c])
            replacement = _match_case(gold, cand)
        else:
            replacement = _apply_inflection_error(gold, rng)

        if replacement is not None and replacement != gold:
            mutated = list(tokens)
            mutated[idx] = replacement
            return EvalRow(
                sentence=_detokenize(mutated),
                original=replacement,
                gold_word=gold,
                expected_auth_tier="suggest",
            )
    return None


def iter_text_file_sentences(text_path: Path) -> Iterable[str]:
    """Yield clean sentences from a local UTF-8 prose file."""
    content = text_path.read_text(encoding="utf-8")
    yield from _extract_clean_sentences(content, min_chars=25, max_chars=320)


def build_eval_csv(
    sentences: Iterable[str],
    output_path: Path,
    config: EvalSlotConfig,
    *,
    seed: int = 42,
    protected_token: str = "<PROTECTED>",
) -> EvalBuildSummary:
    """Build a balanced, reviewable SPEC-WG-EVAL-001 CSV from disjoint prose.

    Args:
        sentences: Stream of clean sentences disjoint from training data.
        output_path: Destination CSV path.
        config: ``EvalSlotConfig`` specifying ``expected_rows`` (default 6,000).
        seed: Deterministic shuffle/generation seed.
        protected_token: Atomic sentinel token string.

    Returns:
        ``EvalBuildSummary`` with exact per-tier row counts.

    Raises:
        ValueError: If the sentence stream runs out before reaching ``expected_rows``.
    """
    rng = random.Random(seed)
    per_tier = config.expected_rows // 3
    quotas = {
        "auto_correct": per_tier,
        "suggest": per_tier,
        "ignore": config.expected_rows - (2 * per_tier),
    }
    buckets: dict[str, list[EvalRow]] = {
        "auto_correct": [],
        "suggest": [],
        "ignore": [],
    }
    builders = {
        "auto_correct": _make_auto_correct_row,
        "suggest": _make_suggest_row,
        "ignore": _make_ignore_row,
    }

    tier_order = ("auto_correct", "suggest", "ignore")
    cursor = 0
    for raw_sent in sentences:
        sent = normalize_text(raw_sent)
        if not sent:
            continue
        if all(len(buckets[t]) >= quotas[t] for t in tier_order):
            break
        for offset in range(len(tier_order)):
            tier = tier_order[(cursor + offset) % len(tier_order)]
            if len(buckets[tier]) >= quotas[tier]:
                continue
            row = builders[tier](sent, rng, protected_token=protected_token)
            if row is not None:
                buckets[tier].append(row)
                cursor = (cursor + offset + 1) % len(tier_order)
                break

    all_rows = buckets["auto_correct"] + buckets["suggest"] + buckets["ignore"]
    if len(all_rows) != config.expected_rows:
        msg = (
            f"Source prose exhausted before reaching {config.expected_rows} rows "
            f"(built {len(all_rows)}: auto_correct={len(buckets['auto_correct'])}, "
            f"suggest={len(buckets['suggest'])}, ignore={len(buckets['ignore'])})"
        )
        raise ValueError(msg)

    rng.shuffle(all_rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["sentence", "original", "gold_word", "expected_auth_tier"],
        )
        writer.writeheader()
        for row in all_rows:
            writer.writerow(row.model_dump())

    return EvalBuildSummary(
        output_path=output_path,
        total_rows=len(all_rows),
        auto_correct_rows=len(buckets["auto_correct"]),
        suggest_rows=len(buckets["suggest"]),
        ignore_rows=len(buckets["ignore"]),
    )


def load_disjoint_sentences(
    *,
    parquet_path: Path | None = None,
    text_path: Path | None = None,
) -> Iterable[str]:
    """Load disjoint clean sentences from a Parquet shard or local text file."""
    if text_path is not None:
        return iter_text_file_sentences(text_path)
    if parquet_path is not None:
        return iter_fineweb_sentences([parquet_path])
    msg = "Provide either parquet_path or text_path for eval generation"
    raise ValueError(msg)

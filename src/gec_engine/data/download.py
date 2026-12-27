"""Resumable Track A dataset downloaders and streaming readers."""

__all__ = [
    "DownloadError",
    "download_c4_200m",
    "download_fineweb_edu_shards",
    "iter_c4_200m_pairs",
    "iter_fineweb_sentences",
]

import io
import re
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

from gec_engine.data.hygiene import normalize_text

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
_WHITESPACE_RE = re.compile(r"\s+")


class DownloadError(RuntimeError):
    """Raised when downloading or reading a source corpus fails."""


def download_c4_200m(raw_dir: Path, *, repo_id: str = "liweili/c4_200m") -> Path:
    """Download ``liweili/c4_200m`` ``data.zip`` resumably into ``raw_dir``.

    Args:
        raw_dir: Base raw data directory.
        repo_id: Hugging Face dataset repository ID.

    Returns:
        Path to the downloaded ``data.zip`` archive.

    Raises:
        DownloadError: If the Hugging Face download fails.
    """
    target_dir = raw_dir / "c4_200m"
    target_dir.mkdir(parents=True, exist_ok=True)
    try:
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename="data.zip",
            repo_type="dataset",
            local_dir=str(target_dir),
        )
    except Exception as exc:
        msg = f"Failed to download {repo_id}/data.zip: {exc}"
        raise DownloadError(msg) from exc
    return Path(downloaded)


def download_fineweb_edu_shards(
    raw_dir: Path,
    *,
    repo_id: str = "HuggingFaceFW/fineweb-edu",
    subset: str = "sample-10BT",
    num_shards: int = 1,
) -> list[Path]:
    """Download ``num_shards`` Parquet files from FineWeb-EDU (ODC-BY).

    Args:
        raw_dir: Base raw data directory.
        repo_id: Hugging Face dataset repository ID.
        subset: Dataset subset (e.g. ``sample-10BT``).
        num_shards: Number of Parquet shards to fetch (1 shard ~ 2.1 GB).

    Returns:
        Ordered list of downloaded local Parquet paths.

    Raises:
        DownloadError: If listing or downloading shards fails.
    """
    target_dir = raw_dir / "fineweb_edu"
    target_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"sample/{subset.removeprefix('sample-')}/"

    try:
        api = HfApi()
        files = [
            f
            for f in api.list_repo_files(repo_id=repo_id, repo_type="dataset")
            if f.startswith(prefix) and f.endswith(".parquet")
        ]
    except Exception as exc:
        msg = f"Failed to list shards in {repo_id}: {exc}"
        raise DownloadError(msg) from exc

    if not files:
        msg = f"No Parquet shards found under {repo_id}/{prefix}"
        raise DownloadError(msg)

    selected = sorted(files)[:num_shards]
    paths: list[Path] = []
    for filename in selected:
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
        paths.append(Path(local_path))
    return paths


def iter_c4_200m_pairs(archive_path: Path) -> Iterator[tuple[str, str]]:
    """Stream ``(source, target)`` TSV pairs directly from ``data.zip``.

    Avoids extracting ~50 GB of uncompressed TSV files to disk by reading
    archive members line-by-line.

    Args:
        archive_path: Path to ``data.zip`` or a directory of extracted TSV files.

    Yields:
        ``(corrupted_source, clean_target)`` pairs.

    Raises:
        DownloadError: If the archive does not exist or cannot be opened.
    """
    if not archive_path.exists():
        msg = f"C4_200M source not found: {archive_path}"
        raise DownloadError(msg)

    if archive_path.is_dir():
        for tsv_file in sorted(archive_path.rglob("*.tsv*")):
            yield from _iter_tsv_lines(tsv_file.open("r", encoding="utf-8", errors="ignore"))
        return

    with zipfile.ZipFile(archive_path, "r") as zf:
        members = sorted(
            name
            for name in zf.namelist()
            if not name.endswith("/") and ".tsv" in name
        )
        for member in members:
            with zf.open(member, "r") as raw_stream:
                text_stream = io.TextIOWrapper(raw_stream, encoding="utf-8", errors="ignore")
                yield from _iter_tsv_lines(text_stream)


def _iter_tsv_lines(stream: io.TextIOBase) -> Iterator[tuple[str, str]]:
    """Parse two-column tab-separated GEC pairs from a text stream."""
    for line in stream:
        parts = line.rstrip("\r\n").split("\t")
        if len(parts) < 2:
            continue
        source = normalize_text(parts[0])
        target = normalize_text(parts[1])
        if source and target:
            yield source, target


def iter_fineweb_sentences(
    parquet_paths: list[Path],
    *,
    min_chars: int = 25,
    max_chars: int = 320,
) -> Iterator[str]:
    """Stream clean single English sentences from FineWeb-EDU Parquet shards.

    Args:
        parquet_paths: List of local FineWeb-EDU Parquet files.
        min_chars: Minimum sentence length to yield.
        max_chars: Maximum sentence length to yield.

    Yields:
        Cleaned single sentences suitable for synthetic GEC corruption.
    """
    for path in parquet_paths:
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=2048, columns=["text"]):
            for doc in batch.column("text").to_pylist():
                if not isinstance(doc, str) or not doc:
                    continue
                yield from _extract_clean_sentences(
                    doc, min_chars=min_chars, max_chars=max_chars
                )


def _extract_clean_sentences(
    document: str,
    *,
    min_chars: int,
    max_chars: int,
) -> Iterator[str]:
    """Split a document into well-formed prose sentences."""
    for para in document.splitlines():
        cleaned = normalize_text(para)
        if len(cleaned) < min_chars:
            continue
        for sent in _SENTENCE_SPLIT_RE.split(cleaned):
            sent = sent.strip()
            if not (min_chars <= len(sent) <= max_chars):
                continue
            if sent[-1] not in ".!?":
                continue
            if not sent[0].isupper():
                continue
            yield sent

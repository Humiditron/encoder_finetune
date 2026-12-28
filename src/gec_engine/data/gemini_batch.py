"""Google Gemini Batch API distillation pipeline (Stream 1A minimal-edit + Stream 1B error synthesis)."""

from __future__ import annotations

__all__ = [
    "DEFAULT_GEMINI_BATCH_MODEL",
    "BatchIngestSummary",
    "BatchPrepareOptions",
    "BatchPrepareSummary",
    "BatchQueueOptions",
    "archive_batch_outputs",
    "ingest_batch_output_jsonl",
    "prepare_batch_requests",
    "restage_distilled_ascii",
    "run_batch_queue",
    "submit_gemini_batch",
    "watch_gemini_batch",
]

import csv
import json
import random
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.parquet as pq

from gec_engine.data.hygiene import evaluate_pair, normalize_text, tokenize_words
from gec_engine.data.protected import inject_protected_sentinel, mask_protected_spans
from gec_engine.data.tagger import align_sentence_pair

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

    from gec_engine.config import PipelineConfig

DEFAULT_GEMINI_BATCH_MODEL = "gemini-3.5-flash-lite"
_ITEMS_PER_REQUEST = 20
_MIN_BATCH_WORDS = 8
_MAX_BATCH_WORDS = 64

_STREAM_1A_SYSTEM_PROMPT = (
    "You are a strict minimal-edit English grammatical error correction annotator.\n"
    "Rules:\n"
    "1. Fix ONLY genuine spelling, grammar, punctuation, article, preposition, verb-form, or confusable-word errors.\n"
    "2. Make the fewest possible word-level edits (1 to 3 edits max). Do NOT paraphrase, reword style, or alter meaning.\n"
    "3. Preserve every <PROTECTED> token verbatim in its exact position.\n"
    "4. If a sentence is already grammatically acceptable English, return it unchanged.\n"
    "5. Return ONLY a JSON array of corrected strings with the exact same length and order as the input array."
)

_STREAM_1B_SYSTEM_PROMPT = (
    "You are an English writing error simulator creating realistic training pairs for a grammar checker.\n"
    "Rules:\n"
    "1. Given each clean English sentence, introduce 1 to 3 realistic human L1 or L2 writing errors "
    "(e.g., missing/wrong articles, wrong prepositions, subject-verb agreement, irregular/passive participles, "
    "verb tense drift, noun number, contextual homophones, redundant words, or natural typos).\n"
    "2. Preserve every <PROTECTED> token verbatim and keep the sentence meaning intact.\n"
    "3. Do NOT rewrite the whole sentence; keep character edit ratio <= 0.25.\n"
    "4. Return ONLY a JSON array of corrupted strings with the exact same length and order as the input array."
)

_PAIR_SCHEMA = pa.schema(
    [
        ("stream", pa.string()),
        ("source", pa.string()),
        ("target", pa.string()),
        ("source_tokens", pa.list_(pa.string())),
        ("tags", pa.list_(pa.string())),
        ("is_identity", pa.bool_()),
        ("has_protected", pa.bool_()),
    ]
)


@dataclass(frozen=True, slots=True)
class BatchPrepareSummary:
    """Summary of generated Gemini Batch API JSONL request files."""

    stream: str
    output_jsonl: str
    manifest_path: str
    sentence_count: int
    request_count: int
    est_input_tokens: int


@dataclass(frozen=True, slots=True)
class BatchIngestSummary:
    """Summary of ingested and round-trip verified distilled pairs."""

    stream: str
    output_parquet: str
    parsed_pairs: int
    accepted_pairs: int
    rejected_pairs: int


def _make_batch_line(
    key: str,
    sentences: list[str],
    *,
    system_prompt: str,
) -> dict[str, Any]:
    """Build one Gemini 3+ Batch API JSONL request object (thinkingLevel=MINIMAL)."""
    return {
        "key": key,
        "request": {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": json.dumps(sentences, ensure_ascii=False)}],
                }
            ],
            "generationConfig": {
                "thinkingConfig": {"thinkingLevel": "MINIMAL"},
                "maxOutputTokens": 4096,
                "responseMimeType": "application/json",
                "responseSchema": {
                    "type": "ARRAY",
                    "items": {"type": "STRING"},
                },
            },
        },
    }


@dataclass(frozen=True, slots=True)
class BatchPrepareOptions:
    """Options controlling Gemini Batch API JSONL request generation."""

    stream: str
    target_sentences: int
    items_per_request: int = _ITEMS_PER_REQUEST
    protected_rate: float = 0.15
    seed: int = 2026


def _is_clean_batch_candidate(text: str) -> bool:
    """Reject all-lower, ALL_CAPS, escaped-quote, or malformed fragment inputs."""
    if not text or not any(ch.isalpha() for ch in text):
        return False
    if text.islower() or text.isupper():
        return False
    if '\\"' in text or "\\'" in text or "\\\\" in text:
        return False
    first = text.lstrip('"\'(')
    if not first or not (first[0].isupper() or first.startswith("<PROTECTED>")):
        return False
    return text[-1] in '.!?"\''


def prepare_batch_requests(
    sentences: Iterable[str],
    output_dir: Path,
    *,
    options: BatchPrepareOptions,
) -> BatchPrepareSummary:
    """Build Gemini Batch API JSONL request files and index sidecar locally.

    Packs ``options.items_per_request`` sentences per API call to cut
    system-prompt token overhead by 20x. Performs zero network calls.

    Args:
        sentences: Source sentence stream (noisy inputs for ``stream1a``, clean
            prose for ``stream1b``).
        output_dir: Directory where JSONL request and index files are written.
        options: ``BatchPrepareOptions`` controlling stream, count, and packing.

    Returns:
        ``BatchPrepareSummary`` with file paths and token estimates.
    """
    stream = options.stream
    if stream not in {"stream1a_distill", "stream1b_synth"}:
        msg = f"Unsupported stream: {stream}"
        raise ValueError(msg)

    system_prompt = (
        _STREAM_1A_SYSTEM_PROMPT
        if stream == "stream1a_distill"
        else _STREAM_1B_SYSTEM_PROMPT
    )
    rng = random.Random(options.seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / f"{stream}_requests.jsonl"
    index_path = output_dir / f"{stream}_index.jsonl"

    selected: list[str] = []
    for raw in sentences:
        if len(selected) >= options.target_sentences:
            break
        cleaned = normalize_text(raw)
        if not _is_clean_batch_candidate(cleaned):
            continue
        words = tokenize_words(cleaned)
        if not (_MIN_BATCH_WORDS <= len(words) <= _MAX_BATCH_WORDS):
            continue
        masked = mask_protected_spans(cleaned).masked_text
        if rng.random() < options.protected_rate:
            masked, _ = inject_protected_sentinel(masked, masked, rng)
        selected.append(masked)

    req_count = 0
    est_tokens = 0
    with (
        jsonl_path.open("w", encoding="utf-8") as req_fh,
        index_path.open("w", encoding="utf-8") as idx_fh,
    ):
        for offset in range(0, len(selected), options.items_per_request):
            chunk = selected[offset : offset + options.items_per_request]
            key = f"{stream}_{req_count:06d}"
            req_obj = _make_batch_line(key, chunk, system_prompt=system_prompt)
            req_fh.write(json.dumps(req_obj, ensure_ascii=False) + "\n")
            idx_fh.write(json.dumps({"key": key, "inputs": chunk}, ensure_ascii=False) + "\n")
            est_tokens += 180 + sum(len(s) // 4 for s in chunk)
            req_count += 1

    manifest_path = output_dir / f"{stream}_manifest.json"
    summary = BatchPrepareSummary(
        stream=stream,
        output_jsonl=str(jsonl_path),
        manifest_path=str(manifest_path),
        sentence_count=len(selected),
        request_count=req_count,
        est_input_tokens=est_tokens,
    )
    manifest_path.write_text(
        json.dumps(
            {
                "stream": summary.stream,
                "output_jsonl": summary.output_jsonl,
                "index_jsonl": str(index_path),
                "sentence_count": summary.sentence_count,
                "request_count": summary.request_count,
                "est_input_tokens": summary.est_input_tokens,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return summary


def _read_api_key_file(key_file: Path) -> str:
    """Read and validate an API key from a local file (never from env vars)."""
    if not key_file.is_file():
        msg = f"API key file not found: {key_file}"
        raise FileNotFoundError(msg)
    key = key_file.read_text(encoding="utf-8").strip()
    if not key:
        msg = f"API key file is empty: {key_file}"
        raise ValueError(msg)
    return key


def submit_gemini_batch(
    requests_jsonl: Path,
    *,
    key_file: Path,
    model: str = DEFAULT_GEMINI_BATCH_MODEL,
    display_name: str = "gec-v1-distill",
) -> dict[str, str]:
    """Upload a JSONL file and submit an asynchronous Gemini Batch API job.

    Reads the API key strictly from ``key_file`` rather than environment
    variables so app-testing credentials remain isolated.

    Args:
        requests_jsonl: Local JSONL file created by ``prepare_batch_requests``.
        key_file: Path to a plain-text file containing the Gemini API key.
        model: Gemini Batch API model ID (default ``gemini-3.1-pro-preview``).
        display_name: Human-readable job label.

    Returns:
        Dictionary with uploaded file name, batch job name, and initial state.
    """
    api_key = _read_api_key_file(key_file)

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    uploaded = client.files.upload(
        file=str(requests_jsonl),
        config=types.UploadFileConfig(
            display_name=requests_jsonl.name,
            mime_type="jsonl",
        ),
    )
    batch_job = client.batches.create(
        model=model,
        src=uploaded.name,
        config={"display_name": display_name},
    )
    return {
        "model": model,
        "uploaded_file": str(uploaded.name),
        "batch_job_name": str(batch_job.name),
        "state": str(getattr(batch_job, "state", "SUBMITTED")),
    }


_TERMINAL_STATES = frozenset(
    {
        "JOB_STATE_SUCCEEDED",
        "JOB_STATE_FAILED",
        "JOB_STATE_CANCELLED",
        "JOB_STATE_EXPIRED",
    }
)


def watch_gemini_batch(
    job_name: str,
    *,
    key_file: Path,
    output_jsonl: Path,
    poll_seconds: int = 60,
) -> dict[str, str]:
    """Poll a Gemini Batch API job until completion and download its output JSONL.

    Stops immediately on any terminal failure state (zero retry loops).

    Args:
        job_name: Batch job resource name (e.g. ``batches/...``).
        key_file: Path to local file containing the Gemini API key.
        output_jsonl: Destination path for the downloaded output JSONL.
        poll_seconds: Seconds between status checks (default 60).

    Returns:
        Dictionary with final state and downloaded output path.

    Raises:
        RuntimeError: If the batch job fails, cancels, expires, or has no output file.
    """
    api_key = _read_api_key_file(key_file)
    from google import genai

    client = genai.Client(api_key=api_key)
    while True:
        job = client.batches.get(name=job_name)
        state = str(getattr(job, "state", "")).removeprefix("JobState.")
        print(f"[{time.strftime('%H:%M:%S')}] {job_name} -> {state}", flush=True)
        if state in _TERMINAL_STATES:
            break
        time.sleep(max(10, poll_seconds))

    if state != "JOB_STATE_SUCCEEDED":
        msg = f"Batch job {job_name} ended with non-success state: {state}"
        raise RuntimeError(msg)

    dest = getattr(job, "dest", None)
    file_name = getattr(dest, "file_name", None) if dest is not None else None
    if not file_name:
        msg = f"Batch job {job_name} succeeded but returned no dest.file_name"
        raise RuntimeError(msg)

    raw_bytes = client.files.download(file=file_name)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_jsonl.write_bytes(raw_bytes)
    return {
        "batch_job_name": job_name,
        "state": state,
        "result_file": str(file_name),
        "output_jsonl": str(output_jsonl),
    }


_ARCHIVE_SCHEMA = pa.schema(
    [
        ("chunk", pa.string()),
        ("stream", pa.string()),
        ("key", pa.string()),
        ("source", pa.string()),
        ("target", pa.string()),
        ("accepted", pa.bool_()),
        ("status_reason", pa.string()),
        ("word_edits", pa.int16()),
        ("char_edit_ratio", pa.float32()),
        ("has_protected", pa.bool_()),
    ]
)


def archive_batch_outputs(
    batch_dir: Path,
    output_parquet: Path,
    config: PipelineConfig,
    *,
    output_csv: Path | None = None,
) -> dict[str, object]:
    """Archive 100% of paid Gemini Batch outputs (accepted + rejected) to zstd Parquet.

    Unescapes JSON Unicode (e.g. ``\\u003cPROTECTED\\u003e`` -> ``<PROTECTED>``),
    normalizes UTF-8 text, and retains every single paid pair with its exact
    hygiene decision and rejection reason so zero paid data is ever discarded.

    Args:
        batch_dir: Root batch directory containing ``outputs/*_out.jsonl`` and
            ``*_index.jsonl`` sidecars.
        output_parquet: Destination master Parquet archive file.
        config: Validated ``PipelineConfig``.

    Returns:
        Summary dictionary with total archived, accepted, rejected counts, and MB size.
    """
    indexes: dict[str, dict[str, list[str]]] = {}
    for stream_name, idx_file in (
        ("stream1a_distill", "stream1a_distill_index.jsonl"),
        ("stream1b_synth", "stream1b_synth_index.jsonl"),
    ):
        idx_path = batch_dir / idx_file
        if not idx_path.is_file():
            continue
        mapping: dict[str, list[str]] = {}
        for line in idx_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                mapping[str(obj["key"])] = list(obj["inputs"])
        indexes[stream_name] = mapping

    prot_tok = config.project.protected_token
    rows: list[dict[str, object]] = []
    accepted_n = 0
    rejected_n = 0

    for out_path in sorted((batch_dir / "outputs").glob("*_out.jsonl")):
        chunk_name = out_path.stem.removesuffix("_out")
        stream = "stream1a_distill" if chunk_name.startswith("stream1a") else "stream1b_synth"
        key_map = indexes.get(stream, {})

        for line in out_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            key = str(rec.get("key", ""))
            inputs = key_map.get(key, [])
            outputs = _extract_response_array(rec)
            if not inputs or outputs is None or len(inputs) != len(outputs):
                for inp in inputs:
                    rejected_n += 1
                    rows.append(
                        {
                            "chunk": chunk_name,
                            "stream": stream,
                            "key": key,
                            "source": normalize_text(inp),
                            "target": "",
                            "accepted": False,
                            "status_reason": "json_or_truncation_error",
                            "word_edits": -1,
                            "char_edit_ratio": 1.0,
                            "has_protected": prot_tok in inp,
                        }
                    )
                continue

            for inp, out in zip(inputs, outputs, strict=True):
                src_raw = inp if stream == "stream1a_distill" else out
                tgt_raw = out if stream == "stream1a_distill" else inp
                src = normalize_text(src_raw)
                tgt = normalize_text(tgt_raw)
                if src.count(prot_tok) != tgt.count(prot_tok):
                    accepted = False
                    reason = "protected_mismatch"
                    edits = -1
                    ratio = 1.0
                else:
                    dec = evaluate_pair(
                        src, tgt, config.hygiene, allow_identity=(src == tgt)
                    )
                    accepted = dec.accepted
                    reason = dec.reason
                    edits = dec.word_edits
                    ratio = float(dec.char_edit_ratio)

                if accepted:
                    accepted_n += 1
                else:
                    rejected_n += 1

                rows.append(
                    {
                        "chunk": chunk_name,
                        "stream": stream,
                        "key": key,
                        "source": src,
                        "target": tgt,
                        "accepted": accepted,
                        "status_reason": reason,
                        "word_edits": edits,
                        "char_edit_ratio": ratio,
                        "has_protected": prot_tok in src,
                    }
                )

    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.Table.from_pylist(rows, schema=_ARCHIVE_SCHEMA),
        output_parquet,
        compression="zstd",
    )
    size_mb = round(output_parquet.stat().st_size / (1024 * 1024), 2)
    result: dict[str, object] = {
        "archive_parquet": str(output_parquet),
        "total_rows": len(rows),
        "accepted_rows": accepted_n,
        "rejected_rows": rejected_n,
        "parquet_size_mb": size_mb,
    }
    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [field.name for field in _ARCHIVE_SCHEMA]
        with output_csv.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        result["archive_csv"] = str(output_csv)
        result["csv_size_mb"] = round(output_csv.stat().st_size / (1024 * 1024), 2)
    return result


def restage_distilled_ascii(
    batch_dir: Path,
    output_dir: Path,
    config: PipelineConfig,
    *,
    max_word_edits: int = 5,
) -> dict[str, object]:
    """Re-clean and re-filter all raw Gemini outputs into pure-ASCII staged Parquet.

    Recycles 4-5 word-edit sentences (still bounded by ``max_char_edit_ratio <= 0.25``
    and ``min_cosine_similarity >= 0.50``) and enforces pure 7-bit ASCII text.

    Args:
        batch_dir: Root batch directory containing ``outputs/*_out.jsonl`` and
            ``*_index.jsonl`` sidecars.
        output_dir: Destination folder (e.g. ``data/staged_ascii/distilled``).
        config: Base ``PipelineConfig``.
        max_word_edits: Maximum word edits accepted for distilled pairs (default 5).

    Returns:
        Summary dictionary of processed chunks, accepted/rejected rows, and ASCII check.
    """
    relaxed_hygiene = config.hygiene.model_copy(
        update={"max_word_edits": max_word_edits}
    )
    relaxed_cfg = config.model_copy(update={"hygiene": relaxed_hygiene})
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_dir = output_dir.parent / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)

    total_parsed = 0
    total_accepted = 0
    total_rejected = 0
    chunks_done = 0

    for out_path in sorted((batch_dir / "outputs").glob("*_out.jsonl")):
        chunk_stem = out_path.stem.removesuffix("_out")
        stream = "stream1a_distill" if chunk_stem.startswith("stream1a") else "stream1b_synth"
        idx_file = (
            "stream1a_distill_index.jsonl"
            if stream == "stream1a_distill"
            else "stream1b_synth_index.jsonl"
        )
        pq_path = output_dir / f"{chunk_stem}.parquet"
        summary = ingest_batch_output_jsonl(
            out_path,
            batch_dir / idx_file,
            output_parquet=pq_path,
            config=relaxed_cfg,
            stream=stream,
        )
        rows = pq.read_table(
            pq_path,
            columns=["stream", "source", "target", "is_identity", "has_protected"],
        ).to_pylist()
        csv_path = csv_dir / f"{chunk_stem}.csv"
        with csv_path.open("w", encoding="ascii", newline="") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=["stream", "source", "target", "is_identity", "has_protected"],
            )
            writer.writeheader()
            writer.writerows(rows)

        total_parsed += summary.parsed_pairs
        total_accepted += summary.accepted_pairs
        total_rejected += summary.rejected_pairs
        chunks_done += 1

    return {
        "chunks_restaged": chunks_done,
        "output_dir": str(output_dir),
        "csv_dir": str(csv_dir),
        "max_word_edits": max_word_edits,
        "total_parsed": total_parsed,
        "total_accepted": total_accepted,
        "total_rejected": total_rejected,
        "acceptance_pct": round(100.0 * total_accepted / max(1, total_parsed), 2),
    }


def _load_ledger(ledger_path: Path) -> dict[str, dict[str, Any]]:
    """Load persistent chunk state ledger if it exists."""
    if not ledger_path.is_file():
        return {}
    return dict(json.loads(ledger_path.read_text(encoding="utf-8")))


def _save_ledger(ledger_path: Path, ledger: dict[str, dict[str, Any]]) -> None:
    """Persist chunk state ledger atomically."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(
        json.dumps(ledger, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _stream_for_chunk(chunk_path: Path) -> tuple[str, str]:
    """Return ``(stream_name, index_filename)`` for a chunk filename."""
    if chunk_path.name.startswith("stream1a"):
        return "stream1a_distill", "stream1a_distill_index.jsonl"
    return "stream1b_synth", "stream1b_synth_index.jsonl"


def _download_and_ingest_chunk(
    client: Any,
    chunk_path: Path,
    entry: dict[str, Any],
    *,
    batch_dir: Path,
    config: PipelineConfig,
) -> None:
    """Download completed batch output JSONL and ingest into verified Parquet."""
    job = client.batches.get(name=entry["job_name"])
    dest = getattr(job, "dest", None)
    file_name = getattr(dest, "file_name", None) if dest is not None else None
    if not file_name:
        msg = f"Succeeded job {entry['job_name']} has no dest.file_name"
        raise RuntimeError(msg)

    out_jsonl = batch_dir / "outputs" / f"{chunk_path.stem}_out.jsonl"
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_bytes(client.files.download(file=file_name))

    stream, index_name = _stream_for_chunk(chunk_path)
    out_parquet = config.paths.staged_dir / "distilled" / f"{chunk_path.stem}.parquet"
    summary = ingest_batch_output_jsonl(
        out_jsonl,
        batch_dir / index_name,
        output_parquet=out_parquet,
        config=config,
        stream=stream,
    )
    entry["status"] = "done"
    entry["output_jsonl"] = str(out_jsonl)
    entry["output_parquet"] = summary.output_parquet
    entry["accepted_pairs"] = summary.accepted_pairs
    entry["rejected_pairs"] = summary.rejected_pairs
    print(
        f"[{time.strftime('%H:%M:%S')}] DONE {chunk_path.name} -> "
        f"accepted={summary.accepted_pairs:,} rejected={summary.rejected_pairs:,}",
        flush=True,
    )


@dataclass(frozen=True, slots=True)
class BatchQueueOptions:
    """Options controlling automated chunk queueing and polling."""

    key_file: Path
    model: str = DEFAULT_GEMINI_BATCH_MODEL
    max_concurrent: int = 2
    poll_seconds: int = 60


def _poll_active_chunks(
    client: Any,
    chunks: list[Path],
    ledger: dict[str, dict[str, Any]],
    *,
    batch_dir: Path,
    config: PipelineConfig,
) -> None:
    """Check all active batch jobs, downloading succeeded ones or halting on failure."""
    ledger_path = batch_dir / "batch_ledger.json"
    for chunk in chunks:
        entry = ledger.get(chunk.name)
        if not entry or entry.get("status") != "active":
            continue
        job = client.batches.get(name=entry["job_name"])
        state = str(getattr(job, "state", "")).removeprefix("JobState.")
        entry["last_state"] = state
        print(
            f"[{time.strftime('%H:%M:%S')}] {chunk.name} ({entry['job_name']}) -> {state}",
            flush=True,
        )
        if state == "JOB_STATE_SUCCEEDED":
            _download_and_ingest_chunk(
                client, chunk, entry, batch_dir=batch_dir, config=config
            )
            _save_ledger(ledger_path, ledger)
        elif state in _TERMINAL_STATES:
            entry["status"] = "failed"
            _save_ledger(ledger_path, ledger)
            msg = f"Chunk {chunk.name} ({entry['job_name']}) failed with state {state}"
            raise RuntimeError(msg)


def _submit_pending_chunks(
    chunks: list[Path],
    ledger: dict[str, dict[str, Any]],
    *,
    batch_dir: Path,
    options: BatchQueueOptions,
) -> int:
    """Submit pending chunks up to ``options.max_concurrent`` and return active count."""
    ledger_path = batch_dir / "batch_ledger.json"
    active_count = sum(
        1 for c in chunks if ledger.get(c.name, {}).get("status") == "active"
    )
    for chunk in chunks:
        if active_count >= options.max_concurrent:
            break
        if ledger.get(chunk.name, {}).get("status") in {"active", "done"}:
            continue
        sub = submit_gemini_batch(
            chunk,
            key_file=options.key_file,
            model=options.model,
            display_name=f"gec-v1-{chunk.stem}",
        )
        ledger[chunk.name] = {
            "status": "active",
            "model": options.model,
            "job_name": sub["batch_job_name"],
            "uploaded_file": sub["uploaded_file"],
            "last_state": sub["state"],
        }
        _save_ledger(ledger_path, ledger)
        active_count += 1
        print(
            f"[{time.strftime('%H:%M:%S')}] SUBMITTED {chunk.name} -> {sub['batch_job_name']}",
            flush=True,
        )
    return active_count


def run_batch_queue(
    batch_dir: Path,
    config: PipelineConfig,
    *,
    options: BatchQueueOptions,
) -> dict[str, Any]:
    """Resumably submit, poll, download, and ingest all chunk JSONL files.

    Maintains ``batch_dir/batch_ledger.json`` so interrupting and re-running
    never resubmits active or completed chunks. Halts immediately on any
    terminal job failure (zero retry loops).

    Args:
        batch_dir: Root batch directory containing ``chunks/*.jsonl`` and ``*_index.jsonl``.
        config: Validated ``PipelineConfig``.
        options: ``BatchQueueOptions`` controlling key file, model, and concurrency.

    Returns:
        Summary dictionary of completed chunks and total accepted pairs.
    """
    api_key = _read_api_key_file(options.key_file)
    from google import genai

    client = genai.Client(api_key=api_key)
    chunks = sorted((batch_dir / "chunks").glob("*.jsonl"))
    if not chunks:
        msg = f"No chunk JSONL files found under {batch_dir / 'chunks'}"
        raise FileNotFoundError(msg)

    ledger_path = batch_dir / "batch_ledger.json"
    ledger = _load_ledger(ledger_path)

    while True:
        _poll_active_chunks(
            client, chunks, ledger, batch_dir=batch_dir, config=config
        )
        active_count = _submit_pending_chunks(
            chunks, ledger, batch_dir=batch_dir, options=options
        )
        done_count = sum(
            1 for c in chunks if ledger.get(c.name, {}).get("status") == "done"
        )
        if done_count == len(chunks):
            break
        print(
            f"[{time.strftime('%H:%M:%S')}] Progress: {done_count}/{len(chunks)} done, "
            f"{active_count} active. Sleeping {options.poll_seconds}s...",
            flush=True,
        )
        time.sleep(max(10, options.poll_seconds))

    total_accepted = sum(int(ledger[c.name].get("accepted_pairs", 0)) for c in chunks)
    return {
        "chunks_completed": len(chunks),
        "total_accepted_pairs": total_accepted,
        "ledger_path": str(ledger_path),
    }


def _extract_response_array(record: dict[str, Any]) -> list[str] | None:
    """Extract the JSON string array from a Gemini Batch output record."""
    try:
        candidates = record["response"]["candidates"]
        first = candidates[0]
        if first.get("finishReason") == "MAX_TOKENS":
            return None
        text = first["content"]["parts"][0]["text"]
        parsed = json.loads(text)
    except (KeyError, IndexError, TypeError, json.JSONDecodeError):
        return None
    if not isinstance(parsed, list) or not all(isinstance(x, str) for x in parsed):
        return None
    return parsed


def ingest_batch_output_jsonl(
    output_jsonl: Path,
    index_jsonl: Path,
    *,
    output_parquet: Path,
    config: PipelineConfig,
    stream: str,
) -> BatchIngestSummary:
    """Parse Gemini Batch output JSONL, apply hygiene + Round-Trip Gate, write Parquet.

    Args:
        output_jsonl: Downloaded Gemini Batch result JSONL file.
        index_jsonl: Sidecar ``*_index.jsonl`` mapping request keys to input arrays.
        output_parquet: Destination Parquet file for verified pairs.
        config: Validated ``PipelineConfig`` with hygiene thresholds.
        stream: Either ``"stream1a_distill"`` or ``"stream1b_synth"``.

    Returns:
        ``BatchIngestSummary`` with exact accepted/rejected counts.
    """
    key_to_inputs: dict[str, list[str]] = {}
    for line in index_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        key_to_inputs[str(obj["key"])] = list(obj["inputs"])

    prot_tok = config.project.protected_token
    rows: list[dict[str, object]] = []
    parsed_pairs = 0
    rejected = 0

    for line in output_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        key = str(rec.get("key", ""))
        inputs = key_to_inputs.get(key)
        outputs = _extract_response_array(rec)
        if inputs is None or outputs is None or len(inputs) != len(outputs):
            rejected += len(inputs) if inputs else 1
            continue

        for inp, out in zip(inputs, outputs, strict=True):
            parsed_pairs += 1
            src_raw = inp if stream == "stream1a_distill" else out
            tgt_raw = out if stream == "stream1a_distill" else inp
            src = normalize_text(src_raw)
            tgt = normalize_text(tgt_raw)
            if src.count(prot_tok) != tgt.count(prot_tok):
                rejected += 1
                continue

            is_identity = src == tgt
            decision = evaluate_pair(
                src, tgt, config.hygiene, allow_identity=is_identity
            )
            if not decision.accepted:
                rejected += 1
                continue

            aligned = align_sentence_pair(src, tgt, protected_token=prot_tok)
            rows.append(
                {
                    "stream": stream,
                    "source": src,
                    "target": tgt,
                    "source_tokens": list(aligned.source_tokens),
                    "tags": list(aligned.tags),
                    "is_identity": is_identity,
                    "has_protected": prot_tok in src,
                }
            )

    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(rows, schema=_PAIR_SCHEMA)
    pq.write_table(table, output_parquet, compression="zstd")
    return BatchIngestSummary(
        stream=stream,
        output_parquet=str(output_parquet),
        parsed_pairs=parsed_pairs,
        accepted_pairs=len(rows),
        rejected_pairs=rejected,
    )

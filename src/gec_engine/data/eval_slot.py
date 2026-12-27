"""Reserved ingestion and split validator for SPEC-WG-EVAL-001 (6,000 rows)."""

__all__ = [
    "EvalIngestionError",
    "EvalRow",
    "EvalSplitSummary",
    "ingest_eval_dataset",
]

import csv
import hashlib
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field

from gec_engine.config import EvalSlotConfig
from gec_engine.data.hygiene import normalize_text


class EvalIngestionError(ValueError):
    """Raised when SPEC-WG-EVAL-001 fails schema or row-count validation."""


class EvalRow(BaseModel):
    """Single validated row from SPEC-WG-EVAL-001."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sentence: str = Field(min_length=1)
    original: str = Field(min_length=1)
    gold_word: str
    expected_auth_tier: Literal["auto_correct", "suggest", "ignore"]


@dataclass(frozen=True, slots=True)
class EvalSplitSummary:
    """Manifest summary emitted after ingesting SPEC-WG-EVAL-001."""

    total_rows: int
    cal_val_rows: int
    locked_test_rows: int
    cal_val_path: Path
    locked_test_path: Path
    locked_test_sha256: str


def _load_raw_rows(input_path: Path) -> list[dict[str, str]]:
    """Load CSV, TSV, JSONL, or Parquet rows from disk."""
    suffix = input_path.suffix.lower()
    if suffix == ".parquet":
        return pq.read_table(input_path).to_pylist()
    if suffix == ".jsonl":
        lines = input_path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]
    if suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        with input_path.open("r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle, delimiter=delimiter))
    msg = f"Unsupported SPEC-WG-EVAL-001 format: {input_path.suffix}"
    raise EvalIngestionError(msg)


def _write_rows_parquet(rows: list[EvalRow], output_path: Path) -> str:
    """Write validated eval rows to Parquet and return the file SHA-256."""
    table = pa.Table.from_pylist([row.model_dump() for row in rows])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, output_path, compression="zstd")
    return hashlib.sha256(output_path.read_bytes()).hexdigest()


def ingest_eval_dataset(
    input_path: Path,
    output_dir: Path,
    config: EvalSlotConfig,
    *,
    seed: int = 42,
) -> EvalSplitSummary:
    """Validate and split SPEC-WG-EVAL-001 into ``cal_val`` and ``locked_test``.

    Stratifies by ``expected_auth_tier`` so calibration and locked test splits
    preserve identical tier proportions.

    Args:
        input_path: Source CSV, TSV, JSONL, or Parquet file.
        output_dir: Directory where ``cal_val.parquet`` and ``locked_test.parquet``
            will be written.
        config: Expected row-count and split configuration.
        seed: Deterministic shuffle seed.

    Returns:
        ``EvalSplitSummary`` with output paths and locked test SHA-256 digest.

    Raises:
        EvalIngestionError: If input file is missing, malformed, or row counts mismatch.
    """
    if not input_path.is_file():
        msg = f"SPEC-WG-EVAL-001 file not found: {input_path}"
        raise EvalIngestionError(msg)

    raw_rows = _load_raw_rows(input_path)
    cleaned_rows = [
        {
            "sentence": normalize_text(str(item.get("sentence", ""))),
            "original": normalize_text(str(item.get("original", ""))),
            "gold_word": normalize_text(str(item.get("gold_word", ""))),
            "expected_auth_tier": str(item.get("expected_auth_tier", "")).strip(),
        }
        for item in raw_rows
    ]
    try:
        validated = [EvalRow.model_validate(item) for item in cleaned_rows]
    except Exception as exc:
        msg = f"SPEC-WG-EVAL-001 schema validation failed: {exc}"
        raise EvalIngestionError(msg) from exc

    if len(validated) != config.expected_rows:
        msg = (
            f"SPEC-WG-EVAL-001 row count mismatch: expected {config.expected_rows}, "
            f"got {len(validated)}"
        )
        raise EvalIngestionError(msg)

    buckets: dict[str, list[EvalRow]] = defaultdict(list)
    for row in validated:
        buckets[row.expected_auth_tier].append(row)

    rng = random.Random(seed)
    cal_val: list[EvalRow] = []
    locked_test: list[EvalRow] = []
    cal_fraction = config.cal_val_rows / config.expected_rows

    for tier in sorted(buckets):
        tier_rows = buckets[tier]
        rng.shuffle(tier_rows)
        cut = round(len(tier_rows) * cal_fraction)
        cal_val.extend(tier_rows[:cut])
        locked_test.extend(tier_rows[cut:])

    # Rebalance rounding remainder deterministically.
    while len(cal_val) > config.cal_val_rows:
        locked_test.append(cal_val.pop())
    while len(cal_val) < config.cal_val_rows:
        cal_val.append(locked_test.pop())

    cal_path = output_dir / "cal_val.parquet"
    test_path = output_dir / "locked_test.parquet"
    _write_rows_parquet(cal_val, cal_path)
    test_sha = _write_rows_parquet(locked_test, test_path)

    manifest = {
        "total_rows": len(validated),
        "cal_val_rows": len(cal_val),
        "locked_test_rows": len(locked_test),
        "locked_test_sha256": test_sha,
    }
    (output_dir / "eval_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    return EvalSplitSummary(
        total_rows=len(validated),
        cal_val_rows=len(cal_val),
        locked_test_rows=len(locked_test),
        cal_val_path=cal_path,
        locked_test_path=test_path,
        locked_test_sha256=test_sha,
    )

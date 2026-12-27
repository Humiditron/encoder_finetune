from typing import TYPE_CHECKING

import pytest

from gec_engine.config import EvalSlotConfig
from gec_engine.data.eval_builder import build_eval_csv, download_disjoint_fineweb_shard
from gec_engine.data.eval_slot import ingest_eval_dataset

if TYPE_CHECKING:
    from pathlib import Path


def test_build_eval_csv_and_ingest_roundtrip(tmp_path: Path) -> None:
    sentences = [
        f"Their engineering team reviewed deployment {i} in the morning before releasing updates."
        for i in range(60)
    ]
    cfg = EvalSlotConfig(expected_rows=30, cal_val_rows=15, locked_test_rows=15)
    out_csv = tmp_path / "eval_raw.csv"

    summary = build_eval_csv(sentences, out_csv, cfg, seed=123)
    assert summary.total_rows == 30
    assert summary.auto_correct_rows == 10
    assert summary.suggest_rows == 10
    assert summary.ignore_rows == 10

    split = ingest_eval_dataset(out_csv, tmp_path / "eval_out", cfg, seed=42)
    assert split.cal_val_rows == 15
    assert split.locked_test_rows == 15
    assert split.cal_val_path.is_file()
    assert split.locked_test_path.is_file()


def test_download_disjoint_rejects_training_shard_zero(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="disjoint"):
        download_disjoint_fineweb_shard(tmp_path, shard_index=0)

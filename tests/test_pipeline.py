from collections import Counter
from typing import TYPE_CHECKING

import pyarrow.parquet as pq

if TYPE_CHECKING:
    from pathlib import Path

from gec_engine.config import EvalSlotConfig, PathsConfig, PipelineConfig
from gec_engine.data.eval_slot import ingest_eval_dataset
from gec_engine.data.pipeline import (
    build_stage1_shards,
    build_stage2_and_stage3_shards,
    encode_staged_shards,
    normalize_staged_shards,
)
from gec_engine.data.tagger import TagVocabulary


def test_end_to_end_pipeline_smoke(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        paths=PathsConfig(
            raw_dir=tmp_path / "raw",
            staged_dir=tmp_path / "staged",
            shards_dir=tmp_path / "shards",
            vocab_dir=tmp_path / "vocab",
            eval_dir=tmp_path / "eval",
        )
    )
    tag_counts: Counter[str] = Counter()

    c4_pairs = [
        ("Their going to the park today.", "They're going to the park today."),
        ("The server run very smoothly now.", "The server runs very smoothly now."),
        ("She recieve the letter yesterday.", "She received the letter yesterday."),
        ("We went to a apple orchard.", "We went to an apple orchard."),
    ]
    s1_stats = build_stage1_shards(c4_pairs, cfg, tag_counts, limit_rows=3)
    assert s1_stats.accepted_train + s1_stats.accepted_val == 4

    clean_sentences = [
        f"The research team analyzed sample {i} and their results confirmed the hypothesis."
        for i in range(60)
    ]
    s2_stats, s3_stats = build_stage2_and_stage3_shards(
        clean_sentences, cfg, tag_counts, limit_rows=10
    )
    assert s2_stats.accepted_train == 10
    assert s3_stats.accepted_train == 10
    assert s3_stats.identity_rows >= 1

    vocab = TagVocabulary.build_from_counts(tag_counts, max_size=256)
    vocab.save(cfg.paths.vocab_dir)
    enc = encode_staged_shards(cfg, vocab)
    assert enc["encoded_rows"] >= 24

    encoded_files = list(cfg.paths.shards_dir.rglob("*.parquet"))
    assert encoded_files
    table = pq.read_table(encoded_files[0])
    assert {"source_tokens", "tag_ids", "detect_ids"}.issubset(set(table.column_names))


def test_eval_slot_stratified_split(tmp_path: Path) -> None:
    csv_path = tmp_path / "eval.csv"
    lines = ["sentence,original,gold_word,expected_auth_tier"]
    tiers = ("auto_correct", "suggest", "ignore")
    for idx in range(30):
        tier = tiers[idx % 3]
        lines.append(f"Example sentence {idx}.,orig,gold,{tier}")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = ingest_eval_dataset(
        csv_path,
        tmp_path / "out_eval",
        EvalSlotConfig(expected_rows=30, cal_val_rows=15, locked_test_rows=15),
    )
    assert summary.cal_val_rows == 15
    assert summary.locked_test_rows == 15
    assert len(summary.locked_test_sha256) == 64


def test_normalize_staged_shards_cleans_curly_quotes(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        paths=PathsConfig(
            raw_dir=tmp_path / "raw",
            staged_dir=tmp_path / "staged",
            shards_dir=tmp_path / "shards",
            vocab_dir=tmp_path / "vocab",
            eval_dir=tmp_path / "eval",
        )
    )
    # Write a staged shard containing curly quotes directly to simulate pre-fix output.
    shard_dir = cfg.paths.staged_dir / "stage1" / "train"
    shard_dir.mkdir(parents=True, exist_ok=True)
    import pyarrow as pa

    from gec_engine.data.pipeline import _STAGED_SCHEMA

    table = pa.Table.from_pylist(
        [
            {
                "stage": "stage1",
                "split": "train",
                "source": "\u201cTheir\u201d going home.",
                "target": "\u201cThey\u2019re\u201d going home.",
                "source_tokens": ["$START", "\u201c", "Their", "\u201d", "going", "home", "."],
                "tags": ["$KEEP", "$KEEP", "$REPLACE_They\u2019re", "$KEEP", "$KEEP", "$KEEP", "$KEEP"],
                "is_identity": False,
                "has_protected": False,
                "word_edits": 1,
                "char_edit_ratio": 0.1,
            }
        ],
        schema=_STAGED_SCHEMA,
    )
    pq.write_table(table, shard_dir / "part-00000.parquet", compression="zstd")

    summary = normalize_staged_shards(cfg)
    assert summary["scanned_rows"] == 1
    assert summary["realigned_rows"] == 1

    cleaned = pq.read_table(shard_dir / "part-00000.parquet").to_pylist()[0]
    assert cleaned["source"] == '"Their" going home.'
    assert cleaned["target"] == '"They\'re" going home.'
    assert "\u201c" not in cleaned["source_tokens"]
    assert "$REPLACE_They're" in cleaned["tags"]

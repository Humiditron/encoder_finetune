import json
from pathlib import Path

from gec_engine.data.tagger import IGNORE_INDEX
from gec_engine.train.config import load_train_config
from gec_engine.train.dataset import align_subword_labels
from gec_engine.train.metrics import EditMetricAccumulator


def test_load_train_config_validates_default_toml() -> None:
    cfg = load_train_config(Path("configs/train_ettin_68m.toml"))
    assert cfg.model.backbone_model == "jhu-clsp/ettin-encoder-68m"
    assert cfg.model.max_seq_len == 128
    assert cfg.model.tag_vocab_size == 5000
    assert cfg.stage0_cold_start.freeze_encoder is True
    assert cfg.stage1_synthetic.freeze_encoder is False
    assert cfg.stage3_polish.learning_rate == 5e-6


def test_edit_metric_accumulator_f05_and_clean_fp() -> None:
    acc = EditMetricAccumulator(keep_tag_id=0)
    # Sentence 1: 1 TP (pred=5, gold=5), 1 ignored (-100)
    # Sentence 2: clean gold (all 0), 1 FP (pred=3) -> clean_sentence_fp_rate = 1.0
    acc.update_batch(
        pred_tag_ids=[[0, 5, 9, 0], [0, 3, 0]],
        gold_tag_ids=[[0, 5, IGNORE_INDEX, 0], [0, 0, 0]],
    )
    metrics = acc.compute()
    assert metrics.true_positives == 1
    assert metrics.false_positives == 1
    assert metrics.false_negatives == 0
    assert abs(metrics.precision - 0.5) < 1e-6
    assert abs(metrics.recall - 1.0) < 1e-6
    # F0.5 = 1.25 * 0.5 * 1.0 / (0.25 * 0.5 + 1.0) = 0.625 / 1.125 = 0.5555...
    assert abs(metrics.f05 - (5 / 9)) < 1e-6
    assert abs(metrics.clean_sentence_fp_rate - 1.0) < 1e-6


def test_align_subword_labels_first_subword_only() -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("jhu-clsp/ettin-encoder-68m")
    tokenizer.add_special_tokens({"additional_special_tokens": ["<PROTECTED>"]})

    # "unbelievable" splits into multiple subwords; only its first subword gets tag 7.
    source_tokens = ["$START", "In", "<PROTECTED>", "unbelievable", "work", "."]
    tag_ids = [0, 0, 0, 7, 12, 0]
    detect_ids = [0, 0, 0, 1, 1, 0]

    example = align_subword_labels(
        tokenizer,
        source_tokens,
        tag_ids=tag_ids,
        detect_ids=detect_ids,
        max_seq_len=128,
    )
    assert len(example.input_ids) == len(example.tag_labels)
    assert len(example.input_ids) <= 128
    # Position 0 ([CLS]) carries $START tag (0).
    assert example.tag_labels[0] == 0
    # Tag 7 and Tag 12 appear exactly once each; continuation subwords are -100.
    assert example.tag_labels.count(7) == 1
    assert example.tag_labels.count(12) == 1
    assert IGNORE_INDEX in example.tag_labels


def test_colab_notebook_is_valid_json() -> None:
    nb = json.loads(Path("notebooks/train_colab.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 4


def test_parquet_dataset_shuffle_buffer_swap_pop(
    tmp_path: Path, monkeypatch: object
) -> None:
    import sys
    from types import SimpleNamespace

    import pyarrow as pa
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    from gec_engine.train.dataset import DatasetOptions, ParquetGECDataset

    fake_data = SimpleNamespace(get_worker_info=lambda: None)
    fake_utils = SimpleNamespace(data=fake_data)
    fake_torch = SimpleNamespace(utils=fake_utils)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch.utils", fake_utils)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch.utils.data", fake_data)  # type: ignore[attr-defined]

    shard = tmp_path / "part-00000.parquet"
    rows = [
        {
            "source_tokens": ["$START", "The", "cat", "sat", "."],
            "tag_ids": [0, 0, 0, 0, 0],
            "detect_ids": [0, 0, 0, 0, 0],
        }
        for _ in range(20)
    ]
    pq.write_table(pa.Table.from_pylist(rows), shard)
    tokenizer = AutoTokenizer.from_pretrained("jhu-clsp/ettin-encoder-68m")
    ds = ParquetGECDataset(
        [shard],
        tokenizer,
        options=DatasetOptions(
            max_seq_len=32, shuffle=True, seed=0, shuffle_buffer_size=3
        ),
    )
    items = list(ds)
    assert len(items) == 20

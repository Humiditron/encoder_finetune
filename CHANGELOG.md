# Changelog

All notable changes to this project are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Targeted Stage III Polish v2 builder (`gec-data build-polish-v2`, `configs/train_stage3_polish_v2.toml`) sharpening conversational contractions, contextual confusables, and preposition collocations while reusing the frozen 5,000-tag vocabulary.
- Formal `SPEC-META-001` specifications: `docs/SPEC-WG-GEC-001.md` (Rev `0.3.0`) and `docs/SPEC-WG-GEC-IMPL-001.md` (Rev `0.3.0`).
- Public repository documentation baseline (`LICENSE`, `CONTRIBUTING.md`, `ARCHITECTURE.md`, `AGENTS.md`, `CHANGELOG.md`).

### Changed
- Anchored `/data/`, `/checkpoints/`, and `/artifacts/` to the repository root in `.gitignore` so `src/gec_engine/data/` is tracked normally.
- Decoupled `gec_engine.train` from `gec_engine.data` by defining `IGNORE_INDEX = -100` inside `gec_engine.train`.
- Updated Phase D quantization node matching (`src/gec_engine/export/quantize.py`) to match both node names and folded initializer weight shapes (`19x` GeGLU `mlp.Wo`, `tag_proj`, `detect_proj`).
- Updated Phase E calibration (`src/gec_engine/export/calibrate.py`) to load `tokenizer.json` directly via `PreTrainedTokenizerFast` for cross-version `transformers` compatibility.

### Fixed
- Added `from __future__ import annotations` across `train/` and `export/` modules for Python `3.12` Google Colab runtime compatibility.
- Fixed shuffle-buffer swap-pop index boundary in `ParquetGECDataset.__iter__`.
- Replaced `.__dict__` serialization on slotted dataclasses with `dataclasses.asdict()`.

## [0.2.0] - 2026-12-27

### Added
- **Phase A (`gec-data`):** Track A commercial clean-room pipeline (`hygiene.py`, `protected.py`, `corruptor.py`, `tagger.py`, `download.py`, `pipeline.py`, `eval_slot.py`, `eval_builder.py`) with Unicode NFC recomposition, ASCII typographic folding, 5,000-tag vocabulary builder, `$SPELL` / `$INFLECT_*` routing, and 6,000-row stratified `SPEC-WG-EVAL-001` slot.
- **Phase B (`gec-train`):** 3-stage `jhu-clsp/ettin-encoder-68m` + dual-head GECToR fine-tuning pipeline (`configs/train_ettin_68m.toml`, `notebooks/train_colab.ipynb`) with streaming Parquet shards, first-subword `-100` masking, auto BF16/FP16 selection, rolling checkpoints, and token-level F0.5 evaluation.
- **Phases C–E (`gec-export`):** ModernBERT/Ettin-safe FP32 ONNX Opset 18 export (`onnx_export.py`), non-VNNI AVX2 `reduce_range=True` Selective-INT8 quantization (`quantize.py`), post-quantization NLL temperature & tier threshold calibration (`calibrate.py`), and physical CPU latency benchmarking (`32/64/128/256` tokens).

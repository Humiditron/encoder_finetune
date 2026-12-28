# Sub-200 MB Local English GEC Engine (`encoder_finetune`)

Local, offline English spelling and grammar correction engine built on `jhu-clsp/ettin-encoder-68m` (MIT) with a 5,000-tag dual-head GECToR architecture, non-VNNI AVX2 Selective-INT8 ONNX export (`99.94 MB` full bundle), and `62.09 ms` P95 CPU latency at `128 tokens` on AMD Ryzen 5 5600G (`0 MiB` VRAM).

## Prerequisites

- Python `3.12`–`3.14`
- [`uv`](https://docs.astral.sh/uv/)
- Google Colab GPU (`L4` or `T4`) for Phase B fine-tuning; CPU-only local host for Phases A, C, D, and E

## Installation

```powershell
# Data preparation & tests
uv sync --extra dev

# Add PyTorch training + ONNX export/quantization tools
uv sync --extra dev --extra train --extra export
```

## Usage

```powershell
# Phase A: Verify Ettin-68M tokenizer, download Track A corpora, build Parquet shards & eval slot
uv run gec-data verify-tokenizer --config configs/track_a_full.toml
uv run gec-data download --config configs/track_a_full.toml --source all --fineweb-shards 1
uv run gec-data prepare --config configs/track_a_full.toml
uv run gec-data build-eval --config configs/track_a_full.toml --ingest
uv run gec-data stats --config configs/track_a_full.toml

# Phase B: Run 3-stage curriculum in Google Colab via notebooks/train_colab.ipynb (or locally via gec-train)
uv run gec-train --config configs/train_ettin_68m.toml

# Phases C-E: Export FP32 ONNX, quantize AVX2 Selective-INT8, calibrate on SPEC-WG-EVAL-001, benchmark CPU
uv run gec-export onnx --checkpoint checkpoints/ettin_68m_track_a/final_best --output-dir artifacts/onnx
uv run gec-export quantize --fp32-onnx artifacts/onnx/ettin_gec_fp32_prep.onnx --output artifacts/onnx/ettin_gec_int8.onnx
uv run gec-export calibrate --int8-onnx artifacts/onnx/ettin_gec_int8.onnx --tokenizer-dir checkpoints/ettin_68m_track_a/final_best --eval-dir data/eval
uv run gec-export benchmark --onnx artifacts/onnx/ettin_gec_int8.onnx --runs 100 --threads 4
```

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — Package map, data flow, and system invariants.
- [SPEC-WG-GEC-001 (Rev 0.3.0)](docs/SPEC-WG-GEC-001.md) — Architectural specification, backbone trade-offs, Track A/B licensing, and consolidated ratings.
- [SPEC-WG-GEC-IMPL-001 (Rev 0.3.0)](docs/SPEC-WG-GEC-IMPL-001.md) — Release bundle format, ONNX Opset 18 tensor contract, tag decoding, IPC framing, and reference runner.
- [SPEC-WG-GEC-V1-001 (Rev 1.0.0)](docs/SPEC-WG-GEC-V1-001.md) — `v1.0.0` upgrade blueprint: `v0.3.0` baseline diagnostics, clean `tag_vocab.json` v2, Round-Trip Decode Gate, hybrid LLM-distilled + `spaCy` curriculum, and Rust parity requirements.
- [CHANGELOG.md](CHANGELOG.md) — Release history (Keep a Changelog v2.0).
- [AGENTS.md](AGENTS.md) — Project-specific instructions for coding agents.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for local setup, Track A commercial licensing rules, verification gates (`uv run ruff check .`, `uv run pytest -v`), and review conventions.

## License

MIT — see [LICENSE](LICENSE).

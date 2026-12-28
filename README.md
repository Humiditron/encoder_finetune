# Sub-200 MB Local English GEC Engine (`encoder_finetune`)

Local, offline English spelling and grammar correction engine built on `jhu-clsp/ettin-encoder-68m` (MIT) with a 5,000-tag dual-head GECToR architecture, non-VNNI AVX2 Selective-INT8 ONNX export (`99.94 MB` full bundle), and `51.37 ms` P95 CPU latency at `128 tokens` on AMD Ryzen 5 5600G (`0 MiB` VRAM).

## Prerequisites

- Python `3.12`–`3.14`
- [`uv`](https://docs.astral.sh/uv/)
- Google Colab GPU (`L4` recommended, `24 GB` BF16) for Phase B fine-tuning; CPU-only local host for Phases A, C, D, and E
- Optional: Google Gemini Batch API key stored in a local `.key` file (never read from env vars) for `v1.0.0` minimal-edit distillation

## Installation

```powershell
# Data preparation & unit test baseline
uv sync --extra dev

# Add PyTorch training, ONNX export/quantization, and Gemini Batch API SDK
uv sync --extra dev --extra train --extra export --extra batch
```

## End-to-End Commands

### Phase A — Track A Clean-Room Data Preparation (`gec-data`)

```powershell
# 1. Verify Ettin-68M tokenizer, <PROTECTED> atomicity, and subword alignment
uv run gec-data verify-tokenizer --config configs/track_a_full.toml

# 2. Download Track A corpora (C4_200M + FineWeb-EDU sample-10BT shard 0)
uv run gec-data download --config configs/track_a_full.toml --source all --fineweb-shards 1

# 3. Filter, align (directional $INFLECT_* + Round-Trip Decode Gate), build 5k vocab, encode Parquet shards
uv run gec-data prepare --config configs/track_a_full.toml

# 4. (Optional) Normalize existing staged shards & rebuild vocab/shards without re-streaming raw archives
uv run gec-data normalize-staged --config configs/track_a_full.toml

# 5. Build disjoint 6,000-row SPEC-WG-EVAL-001 calibration/test split (FineWeb-EDU shard 1)
uv run gec-data build-eval --config configs/track_a_full.toml --ingest

# 6. Inspect shard distributions via DuckDB
uv run gec-data stats --config configs/track_a_full.toml
```

### Phase A (v1.0.0) — Gemini Batch API Minimal-Edit Distillation (`gec-data batch-*`)

```powershell
# 1. Build JSONL batch request files locally (20 sentences/request, zero API spend)
uv run gec-data batch-prepare --stream stream1a_distill --count 200000 --output-dir data/batch
uv run gec-data batch-prepare --stream stream1b_synth --count 150000 --output-dir data/batch

# 2. Submit asynchronous batch jobs using an explicit local key file (default: gemini-3.1-pro-preview)
uv run gec-data batch-submit `
  --requests-jsonl data/batch/stream1a_distill_requests.jsonl `
  --key-file path\to\gemini_batch.key `
  --model gemini-3.1-pro-preview `
  --display-name gec-v1-stream1a

uv run gec-data batch-submit `
  --requests-jsonl data/batch/stream1b_synth_requests.jsonl `
  --key-file path\to\gemini_batch.key `
  --model gemini-3.1-pro-preview `
  --display-name gec-v1-stream1b

# 3. Ingest downloaded Batch output JSONL through hygiene + Round-Trip Decode Gate into Parquet
uv run gec-data batch-ingest `
  --stream stream1a_distill `
  --output-jsonl data/batch/stream1a_output.jsonl `
  --index-jsonl data/batch/stream1a_distill_index.jsonl `
  --output-parquet data/staged/distilled/stream1a.parquet
```

### Phase B — 3-Stage Ettin-68M Fine-Tuning (`gec-train`)

Run in Google Colab via [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb) (or locally on GPU):

```powershell
# Colab Pro L4 optimized config (micro_batch_size=256, num_workers=4, prefetch=4, TF32 + fused AdamW)
uv run gec-train --config configs/train_v100_l4.toml

# Baseline config (T4/L4 compatible, micro_batch_size=64)
uv run gec-train --config configs/train_ettin_68m.toml
```

### Phases C–E — ONNX Export, AVX2 Quantization, Calibration & 5600G Benchmark (`gec-export`)

```powershell
# Phase C: Export FP32 ONNX (Opset 18, eager attention) + pre-process + FP32 parity check
uv run gec-export onnx `
  --checkpoint checkpoints/ettin_68m_track_a_v2/final_best `
  --output-dir artifacts/onnx

# Phase D: Non-VNNI AVX2 Selective-INT8 quantization (QUInt8, reduce_range=True, 21 FP32-preserved nodes)
uv run gec-export quantize `
  --fp32-onnx artifacts/onnx/ettin_gec_fp32_prep.onnx `
  --output artifacts/onnx/ettin_gec_int8.onnx `
  --bundle-extra checkpoints/ettin_68m_track_a_v2/final_best/tokenizer.json `
  --bundle-extra data/vocab/tag_vocab.json

# Phase E: Post-quantization temperature & tier calibration on SPEC-WG-EVAL-001
uv run gec-export calibrate `
  --int8-onnx artifacts/onnx/ettin_gec_int8.onnx `
  --tokenizer-dir checkpoints/ettin_68m_track_a_v2/final_best `
  --eval-dir data/eval

# Physical CPU latency benchmark (32 / 64 / 128 / 256 tokens, 4 intra threads)
uv run gec-export benchmark --onnx artifacts/onnx/ettin_gec_int8.onnx --runs 100 --threads 4
```

### Local Verification Gates

```powershell
uv run ruff check .
uv run pytest -v
```

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — Package map, data flow, and system invariants.
- [SPEC-WG-GEC-001 (Rev 0.3.0)](docs/SPEC-WG-GEC-001.md) — Architectural specification, backbone trade-offs, Track A/B licensing, and consolidated ratings.
- [SPEC-WG-GEC-IMPL-001 (Rev 0.3.0)](docs/SPEC-WG-GEC-IMPL-001.md) — Release bundle format, ONNX Opset 18 tensor contract, tag decoding, IPC framing, and reference runner.
- [SPEC-WG-GEC-V1-001 (Rev 1.0.0)](docs/SPEC-WG-GEC-V1-001.md) — `v1.0.0` upgrade blueprint: `v0.3.0` baseline diagnostics, clean `tag_vocab.json` v2, Round-Trip Decode Gate, hybrid LLM-distilled + `spaCy` curriculum, and Rust parity requirements.
- [CHANGELOG.md](CHANGELOG.md) — Release history (Keep a Changelog v2.0).
- [AGENTS.md](AGENTS.md) — Project-specific instructions for coding agents.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for local setup, Track A commercial licensing rules, verification gates, and review conventions.

## License

MIT — see [LICENSE](LICENSE).

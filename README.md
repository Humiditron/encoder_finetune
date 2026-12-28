# Sub-200 MB Local English GEC Engine (`encoder_finetune`)

Local, offline English spelling and grammar correction engine built on `jhu-clsp/ettin-encoder-68m` (MIT) with a 5,000-tag dual-head GECToR architecture, non-VNNI AVX2 Selective-INT8 ONNX export (`99.94 MB` full bundle on `v0.3.0`), and `51.37 ms` P95 CPU latency at `128 tokens` on AMD Ryzen 5 5600G (`0 MiB` VRAM).

## Training & Evaluation Datasets (Track A Clean-Room)

All training, calibration, and evaluation data is strictly Track A commercially clean (zero `W&I+LOCNESS`, `FCE`, `NUCLE`, `Lang-8`, or `CoEdIT`) and normalized to pure 7-bit ASCII (`0` non-ASCII rows across all `5,467,981` training/validation rows):

| Dataset / Source | License | Curriculum Stage | Rows (Train / Val) | Purpose |
| :--- | :--- | :--- | :---: | :--- |
| **`C4_200M`** (`allenai/c4`) | CC-BY-4.0 / ODC-BY | Stage 0 & Stage I | `5,000,000` / `5,000` | Broad spelling, inflection, and synthetic corruption pre-training |
| **`FineWeb-EDU`** (`sample-10BT`, shard 0) | ODC-BY | Stage II & Stage III | Base prose source | Clean educational prose for structural error synthesis & hard negatives |
| **Curated Minimal-Edit Corpus** (`gemini-3.5-flash-lite` Batch API annotation + rule-based structural/confusable synthesis) | Track A synthetic | Stage II & Stage III | Stage II: `337,981` / `5,000`<br>Stage III: `116,000` / `4,000` | Realistic minimal-edit grammar corrections, confusables, `<PROTECTED>` spans, and `~40%` clean identity hard negatives |
| **`SPEC-WG-EVAL-001`** (`FineWeb-EDU` disjoint shard 1) | ODC-BY | Phase E (Local) | `3,000` `cal_val` / `3,000` `locked_test` | Post-quantization INT8 temperature/threshold calibration and locked acceptance gate |

## Prerequisites

- Python `3.12`–`3.14`
- [`uv`](https://docs.astral.sh/uv/)
- Google Colab GPU (`L4` recommended, `24 GB` BF16) for Phase B fine-tuning; CPU-only local host for Phases A, C, D, and E
- Optional: Google Gemini API key stored in a local `.key` file (never read from env vars) for batch minimal-edit data annotation

## Installation

```powershell
# Data preparation & unit test baseline
uv sync --extra dev

# Add PyTorch training, ONNX export/quantization, and Google GenAI Batch SDK
uv sync --extra dev --extra train --extra export --extra batch
```

## End-to-End Commands

### Phase A — Track A Clean-Room Data Preparation (`gec-data`)

```powershell
# 1. Verify Ettin-68M tokenizer, <PROTECTED> atomicity, and subword alignment
uv run gec-data verify-tokenizer --config configs/track_a_full.toml

# 2. Download Track A corpora (C4_200M + FineWeb-EDU sample-10BT shard 0)
uv run gec-data download --config configs/track_a_full.toml --source all --fineweb-shards 1

# 3. Build disjoint 6,000-row SPEC-WG-EVAL-001 calibration/test split (FineWeb-EDU shard 1)
uv run gec-data build-eval --config configs/track_a_full.toml --ingest

# 4. Assemble v1.0.0 pure-ASCII Stage I-III shards + clean 5,000-tag vocabulary
uv run gec-data assemble-v1 --config configs/track_a_full.toml

# 5. Inspect shard distributions via DuckDB
uv run gec-data stats --config configs/track_a_full.toml
```

### Phase A (Optional) — Batch Minimal-Edit Data Annotation (`gec-data batch-*`)

```powershell
# 1. Build JSONL batch request files locally (20 sentences/request, zero API spend)
uv run gec-data batch-prepare --stream stream1a_distill --count 200000 --output-dir data/batch
uv run gec-data batch-prepare --stream stream1b_synth --count 150000 --output-dir data/batch

# 2. Submit asynchronous batch jobs using an explicit local key file (gemini-3.5-flash-lite, thinkingLevel=MINIMAL)
uv run gec-data batch-submit `
  --requests-jsonl data/batch/chunks/stream1a_part01.jsonl `
  --key-file path\to\gemini_studio.key `
  --model gemini-3.5-flash-lite `
  --display-name gec-v1-stream1a-p01

# 3. Restage raw batch outputs into pure 7-bit ASCII Parquet + per-part CSVs
uv run gec-data restage-distilled --raw-dir data/batch/outputs --output-dir data/staged_ascii
```

### Phase B — 3-Stage Ettin-68M Fine-Tuning (`gec-train`)

Run in Google Colab via [notebooks/train_colab.ipynb](notebooks/train_colab.ipynb) (or locally on GPU):

```powershell
# Colab Pro L4 optimized config (micro_batch_size=256, num_workers=4, prefetch=4, TF32 + fused AdamW)
uv run gec-train --config configs/train_v100_l4.toml
```

### Phases C–E — ONNX Export, AVX2 Quantization, Calibration & 5600G Benchmark (`gec-export`)

```powershell
# Phase C: Export FP32 ONNX (Opset 18, eager attention) + pre-process + FP32 parity check
uv run gec-export onnx `
  --checkpoint checkpoints/ettin_68m_v100/final_best `
  --output-dir artifacts/onnx_v1

# Phase D: Non-VNNI AVX2 Selective-INT8 quantization (QUInt8, reduce_range=True, 21 FP32-preserved nodes)
uv run gec-export quantize `
  --fp32-onnx artifacts/onnx_v1/ettin_gec_fp32_prep.onnx `
  --output artifacts/onnx_v1/ettin_gec_int8.onnx `
  --bundle-extra checkpoints/ettin_68m_v100/final_best/tokenizer.json `
  --bundle-extra data/vocab_v1/tag_vocab.json

# Phase E: Post-quantization temperature & tier calibration on SPEC-WG-EVAL-001
uv run gec-export calibrate `
  --int8-onnx artifacts/onnx_v1/ettin_gec_int8.onnx `
  --tokenizer-dir checkpoints/ettin_68m_v100/final_best `
  --eval-dir data/eval

# Physical CPU latency benchmark (32 / 64 / 128 / 256 tokens, 4 intra threads)
uv run gec-export benchmark --onnx artifacts/onnx_v1/ettin_gec_int8.onnx --runs 100 --threads 4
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
- [SPEC-WG-GEC-V1-001 (Rev 1.0.0)](docs/SPEC-WG-GEC-V1-001.md) — `v1.0.0` upgrade blueprint: `v0.3.0` baseline diagnostics, clean `tag_vocab.json` v2, Round-Trip Decode Gate, hybrid synthetic curriculum, and Rust parity requirements.
- [CHANGELOG.md](CHANGELOG.md) — Release history (Keep a Changelog v2.0).
- [AGENTS.md](AGENTS.md) — Project-specific instructions for coding agents.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for local setup, Track A commercial licensing rules, verification gates, and review conventions.

## License

MIT — see [LICENSE](LICENSE).

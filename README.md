# Sub-200 MB Local English GEC Engine (`encoder_finetune`)

Implementation workspace for **SPEC-WG-GEC-001 (Rev 0.2.0)**: a sub-200 MB local English spelling and grammar correction engine built on `jhu-clsp/ettin-encoder-68m` (MIT) with a dual-head GECToR edit-tagging architecture, AVX2-safe INT8 ONNX export, and out-of-process Rust worker inference.

## Track A (Commercial Clean-Room) Data Preparation

All training datasets are strictly commercial-clean (Track A):
- **Stage I (Synthetic Pre-Training):** 5M filtered pairs from `liweili/c4_200m` (CC-BY-4.0 / ODC-BY).
- **Stage II (Clean-Room Fine-Tuning):** 500k synthetically corrupted educational English prose pairs from `HuggingFaceFW/fineweb-edu` (`sample-10BT`, ODC-BY) with ~15% `<PROTECTED>` sentinel injection.
- **Stage III (Minimal-Edit Polish):** 80k mixed pairs (60% errorful, 40% clean all-`$KEEP` identity, ~15% `<PROTECTED>`).
- **Evaluation Slot:** Reserved schema and split validator for the 6,000-row `SPEC-WG-EVAL-001` calibration/test benchmark.

## Quickstart

```powershell
# 1. Sync environment
uv sync --extra dev

# 2. Run unit tests & linter
uv run pytest
uv run ruff check .

# 3. Verify Ettin-68M tokenizer + <PROTECTED> alignment
uv run gec-data verify-tokenizer --config configs/track_a_full.toml

# 4. Run smoke test or full Track A data preparation
uv run gec-data download --config configs/track_a_full.toml
uv run gec-data prepare --config configs/track_a_full.toml
```

## Specifications

- [SPEC-WG-GEC-001 (Rev 0.3.0)](docs/specs/SPEC-WG-GEC-001.md) — System architecture, backbone trade-offs, Track A/B dataset licensing, 3-stage curriculum, and consolidated ratings.
- [SPEC-WG-GEC-IMPL-001 (Rev 0.3.0)](docs/specs/SPEC-WG-GEC-IMPL-001.md) — Release bundle formats, ONNX Opset 18 tensor contract, tag decoding, IPC framing, measured 5600G latency, and reference runner.

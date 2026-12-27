# Agent Instructions (`encoder_finetune`)

Project-specific operating guide for automated coding agents working in this repository. See [ARCHITECTURE.md](ARCHITECTURE.md) for the module map and [docs/SPEC-WG-GEC-IMPL-001.md](docs/SPEC-WG-GEC-IMPL-001.md) for runtime contracts.

## Environment & Commands

```powershell
# Sync base + dev dependencies
uv sync --extra dev

# Sync full stack (PyTorch training + ONNX export/quantization)
uv sync --extra dev --extra train --extra export

# Mandatory local verification gates
uv run ruff check .
uv run pytest -v

# CLI entrypoints
uv run gec-data --help
uv run gec-train --help
uv run gec-export --help
```

## Non-Negotiable Project Invariants

1. **Python 3.12 Colab Compatibility:** Keep `from __future__ import annotations` in all modules under `src/gec_engine/train/` and `src/gec_engine/export/` (Google Colab runs Python `3.12`, where `TYPE_CHECKING` annotations evaluate eagerly without it).
2. **Track A Commercial Boundary:** Never add non-commercial GEC corpora (`W&I+LOCNESS`, `FCE`, `NUCLE`, `Lang-8`, `CoEdIT`) to `configs/track_a_full.toml` or `SPEC-WG-EVAL-001` calibration pipelines.
3. **AVX2 Quantization Rules:** Always preserve `reduce_range=True`, `QUInt8`, and FP32 exclusion of `tag_proj`, `detect_proj`, and all `19` GeGLU `mlp.Wo` projections in `src/gec_engine/export/quantize.py`.
4. **No Large Artifacts in Git:** Keep `/data/`, `/checkpoints/`, and `/artifacts/` gitignored; never commit Parquet shards, `.pt` weights, or `.onnx` binaries.
5. **Slotted Dataclasses:** Use `dataclasses.asdict()` rather than `.__dict__` when serializing `@dataclass(slots=True)` records.

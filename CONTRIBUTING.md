# Contributing to `encoder_finetune`

Thank you for contributing to the Sub-200 MB Local English GEC Engine (`SPEC-WG-GEC-001`).

## Prerequisites

- Python `3.12`–`3.14` (Colab training targets Python `3.12`; local data prep and ONNX export support `3.12`–`3.14`)
- [`uv`](https://docs.astral.sh/uv/) package manager

## Local Setup

```powershell
# Data preparation and unit test baseline
uv sync --extra dev

# Optional: add PyTorch training and ONNX export/quantization dependencies
uv sync --extra dev --extra train --extra export
```

## Commercial Clean-Room Licensing Invariant (Track A)

Production training configs (`configs/track_a_full.toml`, `configs/train_*.toml`) and calibration datasets (`SPEC-WG-EVAL-001`) **must remain 100% commercially shippable**:

- Permitted sources: `liweili/c4_200m` (CC-BY-4.0 edits / ODC-BY text), `HuggingFaceFW/fineweb-edu` (ODC-BY), and clean-room synthetic augmentations.
- **Do not** mix non-commercial academic GEC corpora (`W&I+LOCNESS`, `FCE`, `NUCLE`, `Lang-8`, `CoEdIT`) into Track A training or calibration paths.

## Verification Gates Before Opening a Pull Request

Run both checks locally and ensure zero warnings or failures:

```powershell
uv run ruff check .
uv run pytest -v
```

### Repository Hygiene

- Never commit large datasets, checkpoints, or model binaries (`/data/`, `/checkpoints/`, `/artifacts/`, `*.parquet`, `*.onnx`, `*.pt`).
- Keep `from __future__ import annotations` in modules executed under Python `3.12` (including `src/gec_engine/train/` and `src/gec_engine/export/`).
- Update `docs/`, `ARCHITECTURE.md`, and `CHANGELOG.md` in the same pull request whenever CLI flags, tensor contracts, or rating bounds change.

## Code Review Rubric

Pull request reviews follow [Conventional Comments](https://conventionalcomments.org/) prefixes:

- `issue (blocking):` Correctness defect, licensing violation, or invariant break that must be resolved before merge.
- `suggestion:` Concrete improvement with a clear rationale.
- `question:` Clarification request on design intent or edge-case behavior.
- `nitpick (non-blocking):` Minor readability or style preference.

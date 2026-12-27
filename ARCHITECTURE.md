# Architecture Overview

`encoder_finetune` builds, fine-tunes, quantizes, and calibrates a sub-200 MB local English spelling and grammar correction engine (`jhu-clsp/ettin-encoder-68m` + 5,000-tag GECToR edit-tagger) targeting CPU-only desktop execution (`<= 250 ms` P95 at `128 tokens`, `0 MiB` VRAM).

## Pipeline & Module Map

The codebase is organized into three unidirectional lifecycle packages under `src/gec_engine/`:

```text
configs/*.toml -> gec_engine.data (gec-data) -> data/shards/*.parquet
                                                        |
                                                        v
                gec_engine.train (gec-train) -> checkpoints/*/final_best/
                                                        |
                                                        v
                gec_engine.export (gec-export) -> artifacts/onnx/ (<= 100 MB bundle)
```

| Package / Directory | Responsibility | Key Modules |
| :--- | :--- | :--- |
| `src/gec_engine/data/` | Track A commercial clean-room downloading, Unicode NFC + ASCII folding, hygiene filtering, `<PROTECTED>` masking, synthetic corruption, GECToR word-level alignment, 5k vocab build, and `SPEC-WG-EVAL-001` ingestion. | `hygiene.py`, `protected.py`, `corruptor.py`, `tagger.py`, `download.py`, `pipeline.py`, `polish_v2.py`, `eval_slot.py`, `eval_builder.py` |
| `src/gec_engine/train/` | Standalone PyTorch training stack (zero runtime dependency on `gec_engine.data`) implementing `EttinGECToR` dual FP32 heads, streaming `ParquetGECDataset`, first-subword `-100` alignment, F0.5 metrics, and 3-stage curriculum orchestration. | `config.py`, `model.py`, `dataset.py`, `metrics.py`, `trainer.py`, `cli.py` |
| `src/gec_engine/export/` | CPU ONNX Opset 18 export (`attn_implementation="eager"`), non-VNNI AVX2 Selective-INT8 quantization (`reduce_range=True`, `21` FP32-preserved nodes), post-quantization NLL calibration on `SPEC-WG-EVAL-001`, and physical CPU latency benchmarking. | `onnx_export.py`, `quantize.py`, `calibrate.py`, `cli.py` |
| `configs/` | Declarative TOML configurations validated by Pydantic v2. | `track_a_full.toml`, `train_ettin_68m.toml`, `train_stage3_polish_v2.toml` |
| `notebooks/` | Google Colab GPU training launcher with local `/content` SSD staging and automatic `runtime.unassign()`. | `train_colab.ipynb` |
| `docs/` | Formal `SPEC-META-001` architectural and integration datasheets. | `SPEC-WG-GEC-001.md`, `SPEC-WG-GEC-IMPL-001.md` |
| `tests/` | Isolated unit and smoke tests using temporary directories (`tmp_path`). | `test_hygiene.py`, `test_protected.py`, `test_corruptor.py`, `test_tagger.py`, `test_pipeline.py`, `test_eval_builder.py`, `test_train.py`, `test_export.py` |

## Architectural Invariants

- **Unidirectional Layering:** `gec_engine.train` does not import `gec_engine.data`, allowing minimal Colab GPU environments to execute training independently of data-preparation code.
- **Commercial Clean-Room Boundary:** All default configs enforce `track = "track_a_commercial"` and keep training shards (`FineWeb-EDU` shard `0`) strictly disjoint from evaluation prose (`FineWeb-EDU` shard `>= 1`).
- **Protected-Span Bijection:** `<PROTECTED>` (`token_id = 50368`) is registered as a single atomic token, locked to `$KEEP` (`tag_id = 0`), and verified for exact count preservation at Stage 4 reassembly.
- **Non-VNNI AVX2 Quantization Safety:** Dynamic `QUInt8` quantization always sets `reduce_range=True` and preserves all `19` GeGLU `mlp.Wo` layers plus `tag_proj` and `detect_proj` in FP32.
- **Post-Quantization Calibration:** Temperature `T_cal`, `keep_bias`, `min_error_probability`, `tau_auto`, and `tau_suggest` are fitted strictly on logits emitted by the deployed `ettin_gec_int8.onnx` binary.

## Deep Specifications

- [SPEC-WG-GEC-001](docs/SPEC-WG-GEC-001.md) — System architecture, candidate trade-offs, dataset licensing, and consolidated ratings.
- [SPEC-WG-GEC-IMPL-001](docs/SPEC-WG-GEC-IMPL-001.md) — Release bundle formats, ONNX Opset 18 tensor contract, tag decoding, IPC framing, and runnable reference runner.

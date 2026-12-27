"""Phase D: Non-VNNI AVX2 Dynamic Selective-INT8 ONNX quantization."""

from __future__ import annotations

__all__ = [
    "QuantizationReport",
    "collect_excluded_nodes",
    "quantize_avx2_int8",
]

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

_BUNDLE_CAP_MB = 200.0
_DEFAULT_EXCLUDE_SUBSTRINGS: tuple[str, ...] = (
    "tag_proj",
    "detect_proj",
    "mlp.Wo",
    "mlp/Wo",
    "Wo/MatMul",
)
# Ettin-68M FP32-preserved projection shapes after quant_pre_process transpose folding:
# 19x GeGLU mlp.Wo ([768, 512]), detect_proj ([512, 2]), tag_proj ([512, 5000]).
_FP32_PRESERVED_SHAPES: frozenset[tuple[int, int]] = frozenset(
    {
        (768, 512),
        (512, 768),
        (512, 2),
        (2, 512),
        (512, 5000),
        (5000, 512),
    }
)


@dataclass(frozen=True, slots=True)
class QuantizationReport:
    """Empirical parity, saturation check, and bundle size report for INT8 ONNX."""

    int8_onnx_path: str
    int8_size_mb: float
    bundle_total_mb: float
    under_200mb_cap: bool
    excluded_node_count: int
    tag_cosine_parity: float
    detect_cosine_parity: float
    has_non_finite: bool


def collect_excluded_nodes(
    node_names: Iterable[str],
    *,
    exclude_patterns: tuple[str, ...] = _DEFAULT_EXCLUDE_SUBSTRINGS,
) -> list[str]:
    """Identify ONNX node names to preserve in FP32 (heads + GeGLU ``mlp.Wo``).

    Args:
        node_names: All node names in the pre-processed FP32 ONNX graph.
        exclude_patterns: Substrings identifying sensitive FP32-preserved layers.

    Returns:
        Sorted list of unique node names to pass to ``nodes_to_exclude``.
    """
    matched = {
        name
        for name in node_names
        if name and any(pat in name for pat in exclude_patterns)
    }
    return sorted(matched)


def _collect_excluded_from_model(model_proto: object) -> list[str]:
    """Match FP32-preserved nodes by name OR by folded initializer weight shape."""
    graph = model_proto.graph  # type: ignore[attr-defined]
    name_hits = set(collect_excluded_nodes(node.name for node in graph.node))
    init_shapes: dict[str, tuple[int, ...]] = {
        init.name: tuple(int(d) for d in init.dims) for init in graph.initializer
    }

    shape_hits: set[str] = set()
    for node in graph.node:
        if node.op_type not in {"MatMul", "Gemm"}:
            continue
        for inp in node.input:
            dims = init_shapes.get(inp)
            if dims is not None and len(dims) == 2 and dims in _FP32_PRESERVED_SHAPES:
                shape_hits.add(node.name)
                break

    return sorted(name_hits | shape_hits)
def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute flattened cosine similarity between two float arrays."""
    flat_a = a.astype(np.float64).ravel()
    flat_b = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(flat_a) * np.linalg.norm(flat_b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(flat_a, flat_b) / denom)


def _measure_bundle_mb(int8_path: Path, bundle_extras: list[Path]) -> float:
    """Compute total disk size in MiB/MB for model + tokenizer + tag_vocab."""
    total_bytes = int8_path.stat().st_size
    for extra in bundle_extras:
        if extra.is_file():
            total_bytes += extra.stat().st_size
    return round(total_bytes / (1024 * 1024), 2)


def quantize_avx2_int8(
    fp32_prep_path: Path,
    output_path: Path,
    *,
    quantize_embeddings: bool = True,
    bundle_extras: list[Path] | None = None,
) -> QuantizationReport:
    """Apply non-VNNI AVX2-safe Dynamic Selective-INT8 quantization.

    Enforces SPEC-WG-GEC-001 Rev 0.2.0 Phase D rules:
      1. Dynamic INT8 (``quantize_dynamic``), never Static QDQ.
      2. ``reduce_range=True`` (7-bit weights) + ``QUInt8`` to prevent
         ``VPMADDUBSW`` saturation on non-VNNI AVX2 CPUs (Ryzen 5 5600G).
      3. Preserves ``tag_proj``, ``detect_proj``, and GeGLU ``mlp.Wo`` in FP32.
      4. Optionally quantizes ``Gather`` embeddings to reach ~78-104 MB.

    Args:
        fp32_prep_path: Pre-processed FP32 ONNX model from Phase C.
        output_path: Destination ``ettin_gec_int8.onnx`` path.
        quantize_embeddings: Include ``Gather`` in ``op_types_to_quantize``.
        bundle_extras: Optional list of ``tokenizer.json`` / ``tag_vocab.json``
            paths to include in the <= 200 MB bundle size check.

    Returns:
        ``QuantizationReport`` with disk size, cosine parity, and finiteness check.
    """
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    model_proto = onnx.load(str(fp32_prep_path))
    excluded = _collect_excluded_from_model(model_proto)

    op_types = ["MatMul", "Gemm"]
    if quantize_embeddings:
        op_types.append("Gather")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(fp32_prep_path),
        model_output=str(output_path),
        weight_type=QuantType.QUInt8,
        reduce_range=True,
        op_types_to_quantize=op_types,
        nodes_to_exclude=excluded,
    )

    rng = np.random.default_rng(42)
    sample_ids = rng.integers(1, 1000, size=(2, 48), dtype=np.int64)
    sample_mask = np.ones((2, 48), dtype=np.int64)

    fp32_sess = ort.InferenceSession(str(fp32_prep_path), providers=["CPUExecutionProvider"])
    int8_sess = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])

    fp32_tags, fp32_det = fp32_sess.run(
        None, {"input_ids": sample_ids, "attention_mask": sample_mask}
    )
    int8_tags, int8_det = int8_sess.run(
        None, {"input_ids": sample_ids, "attention_mask": sample_mask}
    )

    has_non_finite = bool(
        not np.isfinite(int8_tags).all() or not np.isfinite(int8_det).all()
    )
    int8_mb = round(output_path.stat().st_size / (1024 * 1024), 2)
    bundle_mb = _measure_bundle_mb(output_path, bundle_extras or [])

    return QuantizationReport(
        int8_onnx_path=str(output_path),
        int8_size_mb=int8_mb,
        bundle_total_mb=bundle_mb,
        under_200mb_cap=bundle_mb <= _BUNDLE_CAP_MB,
        excluded_node_count=len(excluded),
        tag_cosine_parity=round(_cosine_similarity(fp32_tags, int8_tags), 6),
        detect_cosine_parity=round(_cosine_similarity(fp32_det, int8_det), 6),
        has_non_finite=has_non_finite,
    )

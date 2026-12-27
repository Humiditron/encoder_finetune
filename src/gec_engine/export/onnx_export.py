"""Phase C: ModernBERT/Ettin-safe FP32 ONNX export and parity verification."""

from __future__ import annotations

__all__ = [
    "ExportReport",
    "export_fp32_onnx",
]

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True, slots=True)
class ExportReport:
    """Empirical parity and footprint report for FP32 ONNX export."""

    fp32_onnx_path: str
    preprocessed_onnx_path: str
    fp32_size_mb: float
    tag_max_abs_diff: float
    detect_max_abs_diff: float
    parity_passed: bool


def _verify_fp32_parity(
    pt_outputs: tuple[np.ndarray, np.ndarray],
    onnx_path: Path,
    *,
    feeds: dict[str, np.ndarray],
    tolerance: float = 1e-4,
) -> tuple[float, float, bool]:
    """Compare FP32 ONNX Runtime outputs against PyTorch FP32 reference."""
    import onnxruntime as ort

    pt_tags, pt_detect = pt_outputs
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_tags, ort_detect = sess.run(None, feeds)
    tag_diff = float(np.max(np.abs(pt_tags - ort_tags)))
    detect_diff = float(np.max(np.abs(pt_detect - ort_detect)))
    passed = (
        np.isfinite(ort_tags).all()
        and np.isfinite(ort_detect).all()
        and tag_diff < tolerance
        and detect_diff < tolerance
    )
    return tag_diff, detect_diff, bool(passed)


def export_fp32_onnx(
    checkpoint_dir: Path,
    output_dir: Path,
    *,
    opset_version: int = 18,
    max_seq_len: int = 128,
    parity_tolerance: float = 1e-4,
) -> ExportReport:
    """Export a trained ``EttinGECToR`` checkpoint to FP32 ONNX and pre-process it.

    Disables SDPA (``attn_implementation="eager"``) and ``reference_compile`` for
    tracing safety, exports dual outputs ``(tag_logits, detect_logits)`` with
    dynamic ``batch`` and ``seq_len`` axes, verifies parity against PyTorch FP32,
    and runs ``quant_pre_process`` before Phase D quantization.

    Args:
        checkpoint_dir: Directory containing ``model.pt``, ``gec_config.json``,
            and tokenizer files.
        output_dir: Directory for exported ``.onnx`` artifacts.
        opset_version: Target ONNX opset (default 18).
        max_seq_len: Dummy export sequence length upper bound (default 128).
        parity_tolerance: Max allowed absolute FP32 parity difference (1e-4).

    Returns:
        ``ExportReport`` with paths, size, and parity verification results.
    """
    import torch
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from torch import nn

    from gec_engine.train.model import EttinGECToR

    class _DualHeadWrapper(nn.Module):
        def __init__(self, inner: EttinGECToR) -> None:
            super().__init__()
            self.inner = inner

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            out = self.inner(input_ids=input_ids, attention_mask=attention_mask)
            return out.tag_logits, out.detect_logits

    output_dir.mkdir(parents=True, exist_ok=True)
    model = EttinGECToR.load_checkpoint(
        checkpoint_dir, eager_attention=True, map_location="cpu"
    )
    model.eval()
    model.requires_grad_(requires_grad=False)
    wrapper = _DualHeadWrapper(model)

    dummy_len = min(32, max_seq_len)
    dummy_ids = torch.randint(1, 1000, (1, dummy_len), dtype=torch.long)
    dummy_mask = torch.ones((1, dummy_len), dtype=torch.long)

    with torch.no_grad():
        pt_tags_t, pt_detect_t = wrapper(dummy_ids, dummy_mask)

    fp32_path = output_dir / "ettin_gec_fp32.onnx"
    batch_dim = torch.export.Dim("batch", min=1, max=32)
    seq_dim = torch.export.Dim("seq_len", min=2, max=max_seq_len)

    torch.onnx.export(
        wrapper,
        (dummy_ids, dummy_mask),
        str(fp32_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["tag_logits", "detect_logits"],
        dynamic_shapes={
            "input_ids": {0: batch_dim, 1: seq_dim},
            "attention_mask": {0: batch_dim, 1: seq_dim},
        },
        opset_version=opset_version,
        dynamo=True,
    )

    prep_path = output_dir / "ettin_gec_fp32_prep.onnx"
    quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=False)

    tag_diff, detect_diff, passed = _verify_fp32_parity(
        (pt_tags_t.numpy(), pt_detect_t.numpy()),
        prep_path,
        feeds={
            "input_ids": dummy_ids.numpy(),
            "attention_mask": dummy_mask.numpy(),
        },
        tolerance=parity_tolerance,
    )
    size_mb = round(prep_path.stat().st_size / (1024 * 1024), 2)
    return ExportReport(
        fp32_onnx_path=str(fp32_path),
        preprocessed_onnx_path=str(prep_path),
        fp32_size_mb=size_mb,
        tag_max_abs_diff=tag_diff,
        detect_max_abs_diff=detect_diff,
        parity_passed=passed,
    )

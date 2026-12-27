"""CLI entrypoint for Phases C, D, and E (ONNX export, AVX2 quantize, calibrate, benchmark)."""

from __future__ import annotations

__all__ = ["main"]

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from gec_engine.export.calibrate import benchmark_onnx_latency, calibrate_quantized_onnx
from gec_engine.export.onnx_export import export_fp32_onnx
from gec_engine.export.quantize import quantize_avx2_int8


def _cmd_onnx(args: argparse.Namespace) -> None:
    """Export trained checkpoint to pre-processed FP32 ONNX."""
    report = export_fp32_onnx(
        Path(args.checkpoint),
        Path(args.output_dir),
        opset_version=args.opset,
        max_seq_len=args.max_seq_len,
    )
    print(json.dumps(asdict(report), indent=2))


def _cmd_quantize(args: argparse.Namespace) -> None:
    """Quantize pre-processed FP32 ONNX using non-VNNI AVX2 Selective-INT8."""
    extras = [Path(p) for p in args.bundle_extra]
    report = quantize_avx2_int8(
        Path(args.fp32_onnx),
        Path(args.output),
        quantize_embeddings=not args.keep_fp32_embeddings,
        bundle_extras=extras,
    )
    print(json.dumps(asdict(report), indent=2))


def _cmd_calibrate(args: argparse.Namespace) -> None:
    """Fit post-quantization Stage 4 calibration parameters on SPEC-WG-EVAL-001."""
    lock = calibrate_quantized_onnx(
        Path(args.int8_onnx),
        Path(args.tokenizer_dir),
        Path(args.eval_dir),
        output_path=Path(args.output) if args.output else None,
        intra_threads=args.threads,
    )
    print(json.dumps(asdict(lock), indent=2))


def _cmd_benchmark(args: argparse.Namespace) -> None:
    """Benchmark physical CPU cold/P50/P95/P99 latency across sequence lengths."""
    rows = benchmark_onnx_latency(
        Path(args.onnx),
        runs=args.runs,
        intra_threads=args.threads,
    )
    print(json.dumps([asdict(r) for r in rows], indent=2))


def _build_parser() -> argparse.ArgumentParser:
    """Build argument parser for ``gec-export``."""
    parser = argparse.ArgumentParser(
        prog="gec-export",
        description="Phases C-E: ONNX export, AVX2 INT8 quantization, calibration, and benchmark.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_onnx = sub.add_parser("onnx", help="Phase C: Export checkpoint to FP32 ONNX.")
    p_onnx.add_argument("--checkpoint", required=True)
    p_onnx.add_argument("--output-dir", default="artifacts/onnx")
    p_onnx.add_argument("--opset", type=int, default=18)
    p_onnx.add_argument("--max-seq-len", type=int, default=128)
    p_onnx.set_defaults(func=_cmd_onnx)

    p_q = sub.add_parser("quantize", help="Phase D: Non-VNNI AVX2 Selective-INT8 quantization.")
    p_q.add_argument("--fp32-onnx", required=True)
    p_q.add_argument("--output", default="artifacts/onnx/ettin_gec_int8.onnx")
    p_q.add_argument("--keep-fp32-embeddings", action="store_true")
    p_q.add_argument("--bundle-extra", action="append", default=[])
    p_q.set_defaults(func=_cmd_quantize)

    p_cal = sub.add_parser("calibrate", help="Phase E: Post-quantization SPEC-WG-EVAL-001 calibration.")
    p_cal.add_argument("--int8-onnx", required=True)
    p_cal.add_argument("--tokenizer-dir", required=True)
    p_cal.add_argument("--eval-dir", default="data/eval")
    p_cal.add_argument("--output", default=None)
    p_cal.add_argument("--threads", type=int, default=4)
    p_cal.set_defaults(func=_cmd_calibrate)

    p_bench = sub.add_parser("benchmark", help="Measure physical CPU P50/P95/P99 latency.")
    p_bench.add_argument("--onnx", required=True)
    p_bench.add_argument("--runs", type=int, default=100)
    p_bench.add_argument("--threads", type=int, default=4)
    p_bench.set_defaults(func=_cmd_benchmark)

    return parser


def main(argv: list[str] | None = None) -> None:
    """Entry point for ``gec-export``."""
    args = _build_parser().parse_args(argv)
    args.func(args)

"""Phase E: Post-quantization logit calibration & physical CPU latency benchmark."""

from __future__ import annotations

__all__ = [
    "CalibrationLock",
    "LatencyRow",
    "benchmark_onnx_latency",
    "calibrate_quantized_onnx",
    "fit_temperature_nll",
    "sweep_tier_thresholds",
]

import json
import os
import time
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow.parquet as pq

from gec_engine.data.hygiene import normalize_text, tokenize_words

if TYPE_CHECKING:
    from pathlib import Path

_GOLDEN_INV = 0.6180339887498949
_AUTO_PRECISION_FLOOR = 0.97


@dataclass(frozen=True, slots=True)
class CalibrationLock:
    """Frozen post-quantization Stage 4 routing parameters and locked test telemetry."""

    calibration_temp: float
    keep_bias: float
    min_error_probability: float
    tau_auto: float
    tau_suggest: float
    cal_val_nll_before: float
    cal_val_nll_after: float
    locked_test_nll: float
    locked_test_auto_precision: float
    locked_test_auto_recall: float
    locked_test_suggest_precision: float
    locked_test_suggest_recall: float


@dataclass(frozen=True, slots=True)
class LatencyRow:
    """Measured CPU latency statistics for a fixed subword sequence length."""

    seq_len: int
    runs: int
    cold_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float


def _build_cpu_session(onnx_path: Path, *, intra_threads: int = 4) -> Any:
    """Create a SPEC-WG-GEC-001 Rev 0.2.0 configured CPU ONNX Runtime session."""
    import onnxruntime as ort

    os.environ["OMP_NUM_THREADS"] = str(intra_threads)
    opts = ort.SessionOptions()
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = 1
    opts.enable_mem_pattern = False
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
    return ort.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def _binary_nll(detect_logits: np.ndarray, labels: np.ndarray, temp: float) -> float:
    """Compute binary cross-entropy NLL on ``(z_keep, z_edit) / T``."""
    scaled = detect_logits.astype(np.float64) / temp
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    idx = np.arange(len(labels))
    return float(-np.mean(log_probs[idx, labels]))


def fit_temperature_nll(
    detect_logits: np.ndarray,
    labels: np.ndarray,
    *,
    t_min: float = 0.50,
    t_max: float = 4.00,
    iterations: int = 60,
) -> tuple[float, float, float]:
    """Fit scalar post-hoc temperature ``T_cal`` minimizing NLL via golden-section search.

    Args:
        detect_logits: Raw INT8 detection logits of shape ``(N, 2)``.
        labels: Binary ground-truth edit labels ``(N,)`` (0 = keep, 1 = edit).
        t_min: Lower search bound (SPEC-WG-GEC-001: 0.50).
        t_max: Upper search bound (SPEC-WG-GEC-001: 4.00).
        iterations: Golden-section refinement steps.

    Returns:
        Tuple of ``(best_temp, nll_before_T1, nll_after)``.
    """
    nll_before = _binary_nll(detect_logits, labels, 1.0)
    a, b = t_min, t_max
    c = b - _GOLDEN_INV * (b - a)
    d = a + _GOLDEN_INV * (b - a)
    fc = _binary_nll(detect_logits, labels, c)
    fd = _binary_nll(detect_logits, labels, d)

    for _ in range(iterations):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - _GOLDEN_INV * (b - a)
            fc = _binary_nll(detect_logits, labels, c)
        else:
            a, c, fc = c, d, fd
            d = a + _GOLDEN_INV * (b - a)
            fd = _binary_nll(detect_logits, labels, d)

    best_t = round((a + b) / 2.0, 4)
    nll_after = _binary_nll(detect_logits, labels, best_t)
    return best_t, round(nll_before, 6), round(nll_after, 6)


def _calibrated_edit_probs(detect_logits: np.ndarray, temp: float) -> np.ndarray:
    """Compute calibrated ``P(edit)`` probabilities from ``(z_keep, z_edit) / T``."""
    scaled = detect_logits.astype(np.float64) / temp
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    probs = exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)
    return probs[:, 1]


def sweep_tier_thresholds(
    edit_probs: np.ndarray,
    labels: np.ndarray,
    *,
    auto_precision_floor: float = _AUTO_PRECISION_FLOOR,
) -> tuple[float, float]:
    """Select precision-constrained ``tau_auto`` and F0.5-optimal ``tau_suggest``.

    Args:
        edit_probs: Calibrated ``P(edit)`` probabilities of shape ``(N,)``.
        labels: Binary ground-truth labels ``(N,)`` (0 = ignore, 1 = edit).
        auto_precision_floor: Minimum required precision for silent auto-correction.

    Returns:
        Tuple of ``(tau_auto, tau_suggest)`` satisfying ``tau_auto > tau_suggest``.
    """
    best_auto = 0.99
    best_auto_recall = -1.0
    positives = int(np.sum(labels == 1))

    for tau in np.linspace(0.85, 0.99, 29):
        preds = edit_probs >= tau
        pred_pos = int(np.sum(preds))
        if pred_pos == 0:
            continue
        tp = int(np.sum(preds & (labels == 1)))
        prec = tp / pred_pos
        rec = tp / positives if positives > 0 else 0.0
        if prec >= auto_precision_floor and rec > best_auto_recall:
            best_auto = round(float(tau), 4)
            best_auto_recall = rec

    best_suggest = min(0.60, round(best_auto - 0.05, 4))
    best_f05 = -1.0
    upper_suggest = min(0.84, best_auto - 0.01)
    for tau in np.linspace(0.40, max(0.41, upper_suggest), 45):
        preds = edit_probs >= tau
        pred_pos = int(np.sum(preds))
        if pred_pos == 0:
            continue
        tp = int(np.sum(preds & (labels == 1)))
        prec = tp / pred_pos
        rec = tp / positives if positives > 0 else 0.0
        denom = (0.25 * prec) + rec
        f05 = (1.25 * prec * rec / denom) if denom > 0.0 else 0.0
        if f05 > best_f05:
            best_f05 = f05
            best_suggest = round(float(tau), 4)

    return best_auto, best_suggest


def _score_eval_split(
    session: Any,
    tokenizer: Any,
    parquet_path: Path,
    *,
    max_seq_len: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run INT8 ONNX over a SPEC-WG-EVAL-001 split and extract target-token logits."""
    rows = pq.read_table(parquet_path).to_pylist()
    detect_logits_list: list[np.ndarray] = []
    max_tag_margin_list: list[float] = []
    labels_list: list[int] = []

    for row in rows:
        sent = normalize_text(str(row["sentence"]))
        orig = normalize_text(str(row["original"]))
        tier = str(row["expected_auth_tier"])
        words = tokenize_words(sent)
        if not words:
            continue

        encoded = tokenizer(
            words,
            is_split_into_words=True,
            truncation=True,
            max_length=max_seq_len,
        )
        input_ids = np.array([encoded["input_ids"]], dtype=np.int64)
        attention_mask = np.array([encoded["attention_mask"]], dtype=np.int64)
        tag_logits, det_logits = session.run(
            None, {"input_ids": input_ids, "attention_mask": attention_mask}
        )

        # Locate the target word's first subword; fall back to max edit logit token.
        word_ids = encoded.word_ids()
        target_pos = _find_target_subword_pos(words, word_ids, orig)
        if target_pos is None:
            valid = [i for i, wid in enumerate(word_ids) if wid is not None]
            target_pos = max(valid, key=lambda i: float(det_logits[0, i, 1])) if valid else 0

        tok_tags = tag_logits[0, target_pos]
        best_non_keep = float(np.max(tok_tags[1:]))
        keep_logit = float(tok_tags[0])

        detect_logits_list.append(det_logits[0, target_pos])
        max_tag_margin_list.append(best_non_keep - keep_logit)
        labels_list.append(0 if tier == "ignore" else 1)

    return (
        np.asarray(detect_logits_list, dtype=np.float32),
        np.asarray(max_tag_margin_list, dtype=np.float32),
        np.asarray(labels_list, dtype=np.int64),
    )


def _find_target_subword_pos(
    words: list[str],
    word_ids: list[int | None],
    target_word: str,
) -> int | None:
    """Return the first subword index matching ``target_word``."""
    target_idx: int | None = None
    for idx, word in enumerate(words):
        if word == target_word:
            target_idx = idx
            break
    if target_idx is None:
        return None
    for pos, wid in enumerate(word_ids):
        if wid == target_idx:
            return pos
    return None


def _precision_recall(preds: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Compute binary precision and recall."""
    pred_pos = int(np.sum(preds))
    gold_pos = int(np.sum(labels == 1))
    tp = int(np.sum(preds & (labels == 1)))
    prec = tp / pred_pos if pred_pos > 0 else 1.0
    rec = tp / gold_pos if gold_pos > 0 else 0.0
    return round(prec, 4), round(rec, 4)


def calibrate_quantized_onnx(
    int8_onnx_path: Path,
    tokenizer_dir: Path,
    eval_dir: Path,
    *,
    output_path: Path | None = None,
    intra_threads: int = 4,
) -> CalibrationLock:
    """Fit post-quantization Stage 4 calibration on ``cal_val`` and verify ``locked_test``.

    Args:
        int8_onnx_path: Deployed quantized ``ettin_gec_int8.onnx`` binary.
        tokenizer_dir: Directory containing saved Ettin tokenizer files.
        eval_dir: Directory holding ``cal_val.parquet`` and ``locked_test.parquet``.
        output_path: Optional destination JSON for ``calibration_lock.json``.
        intra_threads: CPU thread count (default 4 for Ryzen 5 5600G).

    Returns:
        Frozen ``CalibrationLock`` telemetry record.
    """
    from transformers import PreTrainedTokenizerFast

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(tokenizer_dir / "tokenizer.json")
    )
    session = _build_cpu_session(int8_onnx_path, intra_threads=intra_threads)

    cal_det, cal_margin, cal_y = _score_eval_split(
        session, tokenizer, eval_dir / "cal_val.parquet"
    )
    t_cal, nll_before, nll_after = fit_temperature_nll(cal_det, cal_y)
    cal_probs = _calibrated_edit_probs(cal_det, t_cal)

    # Grid-search GECToR keep_bias (0.0-0.5) & min_error_probability (0.3-0.7) for F0.5.
    best_keep_bias = 0.0
    best_min_prob = 0.5
    best_grid_f05 = -1.0
    for kb in np.linspace(0.0, 0.5, 11):
        for mp in np.linspace(0.3, 0.7, 9):
            preds = (cal_margin > kb) & (cal_probs >= mp)
            prec, rec = _precision_recall(preds, cal_y)
            denom = (0.25 * prec) + rec
            f05 = (1.25 * prec * rec / denom) if denom > 0.0 else 0.0
            if f05 > best_grid_f05:
                best_grid_f05 = f05
                best_keep_bias = round(float(kb), 4)
                best_min_prob = round(float(mp), 4)

    tau_auto, tau_suggest = sweep_tier_thresholds(cal_probs, cal_y)

    # Evaluate once on untouched locked_test split.
    test_det, _test_margin, test_y = _score_eval_split(
        session, tokenizer, eval_dir / "locked_test.parquet"
    )
    test_nll = round(_binary_nll(test_det, test_y, t_cal), 6)
    test_probs = _calibrated_edit_probs(test_det, t_cal)
    auto_p, auto_r = _precision_recall(test_probs >= tau_auto, test_y)
    sugg_p, sugg_r = _precision_recall(test_probs >= tau_suggest, test_y)

    lock = CalibrationLock(
        calibration_temp=t_cal,
        keep_bias=best_keep_bias,
        min_error_probability=best_min_prob,
        tau_auto=tau_auto,
        tau_suggest=tau_suggest,
        cal_val_nll_before=nll_before,
        cal_val_nll_after=nll_after,
        locked_test_nll=test_nll,
        locked_test_auto_precision=auto_p,
        locked_test_auto_recall=auto_r,
        locked_test_suggest_precision=sugg_p,
        locked_test_suggest_recall=sugg_r,
    )
    dest = output_path or (int8_onnx_path.parent / "calibration_lock.json")
    dest.write_text(json.dumps(asdict(lock), indent=2) + "\n", encoding="utf-8")
    return lock


def benchmark_onnx_latency(
    onnx_path: Path,
    *,
    seq_lengths: tuple[int, ...] = (32, 64, 128, 256),
    runs: int = 100,
    intra_threads: int = 4,
) -> list[LatencyRow]:
    """Measure physical CPU cold/P50/P95/P99 latency across sequence lengths.

    Args:
        onnx_path: Path to ``ettin_gec_int8.onnx``.
        seq_lengths: Subword sequence lengths to benchmark.
        runs: Timed steady-state passes per sequence length.
        intra_threads: CPU thread count (default 4 for Ryzen 5 5600G).

    Returns:
        List of ``LatencyRow`` records.
    """
    session = _build_cpu_session(onnx_path, intra_threads=intra_threads)
    rng = np.random.default_rng(42)
    results: list[LatencyRow] = []

    for seq_len in seq_lengths:
        ids = rng.integers(1, 5000, size=(1, seq_len), dtype=np.int64)
        mask = np.ones((1, seq_len), dtype=np.int64)
        feeds = {"input_ids": ids, "attention_mask": mask}

        t0 = time.perf_counter()
        session.run(None, feeds)
        cold_ms = (time.perf_counter() - t0) * 1000.0

        # 5 warmup passes before steady-state timing.
        for _ in range(5):
            session.run(None, feeds)

        latencies_ms: list[float] = []
        for _ in range(runs):
            start = time.perf_counter()
            session.run(None, feeds)
            latencies_ms.append((time.perf_counter() - start) * 1000.0)

        arr = np.asarray(latencies_ms, dtype=np.float64)
        results.append(
            LatencyRow(
                seq_len=seq_len,
                runs=runs,
                cold_ms=round(cold_ms, 2),
                p50_ms=round(float(np.percentile(arr, 50)), 2),
                p95_ms=round(float(np.percentile(arr, 95)), 2),
                p99_ms=round(float(np.percentile(arr, 99)), 2),
            )
        )

    return results

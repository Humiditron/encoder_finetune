import numpy as np

from gec_engine.export.calibrate import fit_temperature_nll, sweep_tier_thresholds
from gec_engine.export.quantize import collect_excluded_nodes


def test_collect_excluded_nodes_protects_heads_and_mlp_wo() -> None:
    graph_nodes = [
        "/encoder/layers.0/attn/Wqkv/MatMul",
        "/encoder/layers.0/mlp/Wi/MatMul",
        "/encoder/layers.0/mlp/Wo/MatMul",
        "/encoder/layers.18/mlp.Wo/Gemm",
        "/tag_proj/Gemm",
        "/detect_proj/Gemm",
    ]
    excluded = collect_excluded_nodes(graph_nodes)
    assert "/tag_proj/Gemm" in excluded
    assert "/detect_proj/Gemm" in excluded
    assert "/encoder/layers.0/mlp/Wo/MatMul" in excluded
    assert "/encoder/layers.18/mlp.Wo/Gemm" in excluded
    assert "/encoder/layers.0/attn/Wqkv/MatMul" not in excluded


def test_fit_temperature_nll_reduces_overconfident_nll() -> None:
    rng = np.random.default_rng(7)
    labels = np.array([0] * 100 + [1] * 100, dtype=np.int64)
    # Overconfident logits with 15% label noise -> optimal T > 1.0 lowers NLL.
    logits = np.zeros((200, 2), dtype=np.float32)
    logits[:100, 0] = 6.0
    logits[100:, 1] = 6.0
    flip = rng.choice(200, size=30, replace=False)
    labels[flip] = 1 - labels[flip]

    t_cal, nll_before, nll_after = fit_temperature_nll(logits, labels)
    assert 1.0 < t_cal <= 4.0
    assert nll_after < nll_before


def test_sweep_tier_thresholds_respects_ordering() -> None:
    probs = np.array([0.05, 0.10, 0.20, 0.55, 0.72, 0.91, 0.96, 0.98])
    labels = np.array([0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int64)
    tau_auto, tau_suggest = sweep_tier_thresholds(probs, labels)
    assert 0.85 <= tau_auto <= 0.99
    assert 0.40 <= tau_suggest < tau_auto

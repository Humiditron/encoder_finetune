import random

import pytest

from gec_engine.data.protected import (
    SpanOverflowError,
    inject_protected_sentinel,
    mask_protected_spans,
    unmask_protected_spans,
)


def test_mask_and_unmask_bijection() -> None:
    raw = (
        "Check `foo_bar()` at https://example.com/docs and "
        r"C:\Users\dev\app_config.toml with camelCaseVar and HTTP_STATUS_OK."
    )
    masked = mask_protected_spans(raw)
    assert "<PROTECTED>" in masked.masked_text
    assert len(masked.spans) == 5
    assert unmask_protected_spans(masked.masked_text, masked.spans) == raw


def test_span_overflow_raises() -> None:
    raw = " ".join(f"var_{i}" for i in range(130))
    with pytest.raises(SpanOverflowError):
        mask_protected_spans(raw)


def test_inject_protected_sentinel_preserves_bijection() -> None:
    rng = random.Random(7)
    src, tgt = inject_protected_sentinel(
        "The function return an integer.",
        "The function returns an integer.",
        rng,
    )
    assert src.count("<PROTECTED>") == 1
    assert tgt.count("<PROTECTED>") == 1

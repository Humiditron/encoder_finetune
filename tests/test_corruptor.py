import random

from gec_engine.data.corruptor import corrupt_sentence


def test_corruptor_preserves_protected_tokens() -> None:
    rng = random.Random(42)
    clean = "In <PROTECTED>, their system processes the incoming requests quickly."
    result = corrupt_sentence(clean, rng, max_corruptions=2)
    assert "<PROTECTED>" in result.corrupted
    assert result.corrupted != result.clean
    assert 1 <= len(result.applied_ops) <= 2

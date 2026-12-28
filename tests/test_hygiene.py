from gec_engine.config import HygieneConfig
from gec_engine.data.hygiene import evaluate_pair, normalize_text


def test_normalize_text_nfc_and_typographic_folding() -> None:
    raw = "\u201cThey\u2019re\u201d\u00a0using\u200b cafe\u0301 \u2116 5 \u2014 wait\u2026 \u0435xtra"
    cleaned = normalize_text(raw)
    assert cleaned == '"They\'re" using cafe No. 5 - wait... extra'
    assert cleaned.isascii()


def test_hygiene_accepts_minimal_edit() -> None:
    cfg = HygieneConfig()
    res = evaluate_pair(
        "Their going to the library today.",
        "They're going to the library today.",
        cfg,
    )
    assert res.accepted
    assert res.word_edits == 1
    assert res.char_edit_ratio <= 0.25
    assert res.cosine_similarity >= 0.5


def test_hygiene_rejects_all_lower_and_all_caps() -> None:
    cfg = HygieneConfig()
    assert not evaluate_pair("their going home.", "they're going home.", cfg).accepted
    assert not evaluate_pair("THEIR GOING HOME.", "THEY'RE GOING HOME.", cfg).accepted


def test_hygiene_rejects_heavy_rewrite_and_over_editing() -> None:
    cfg = HygieneConfig()
    res = evaluate_pair(
        "The quick brown fox jumps over the lazy dog.",
        "A completely unrelated sentence about quantum physics and astronomy.",
        cfg,
    )
    assert not res.accepted
    assert res.reason in {"word_edits_out_of_range", "char_edit_ratio_exceeded"}


def test_hygiene_identity_gating() -> None:
    cfg = HygieneConfig()
    sent = "This sentence is already completely clean."
    assert not evaluate_pair(sent, sent, cfg, allow_identity=False).accepted
    accepted = evaluate_pair(sent, sent, cfg, allow_identity=True)
    assert accepted.accepted
    assert accepted.word_edits == 0

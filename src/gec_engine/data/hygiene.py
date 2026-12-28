"""Mandatory SPEC-WG-GEC-001 Rev 0.2.0 data hygiene filters."""

__all__ = [
    "HygieneDecision",
    "compute_char_edit_ratio",
    "compute_token_cosine_similarity",
    "evaluate_pair",
    "normalize_text",
    "tokenize_words",
]

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

from rapidfuzz.distance import Levenshtein

from gec_engine.config import HygieneConfig

_WHITESPACE_RE = re.compile(r"\s+")
_WORD_PUNCT_RE = re.compile(r"<PROTECTED>|[A-Za-z0-9]+(?:'[A-Za-z0-9]+)*|[^\w\s]")

_TYPOGRAPHIC_MAP = str.maketrans(
    {
        "\u2018": "'",    # left single quotation mark
        "\u2019": "'",    # right single quotation mark / curly apostrophe
        "\u201a": "'",    # single low-9 quotation mark
        "\u201b": "'",    # single high-reversed-9 quotation mark
        "\u2032": "'",    # prime
        "\u201c": '"',    # left double quotation mark
        "\u201d": '"',    # right double quotation mark
        "\u201e": '"',    # double low-9 quotation mark
        "\u201f": '"',    # double high-reversed-9 quotation mark
        "\u00ab": '"',    # left guillemet
        "\u00bb": '"',    # right guillemet
        "\u2033": '"',    # double prime
        "\u2010": "-",    # hyphen
        "\u2011": "-",    # non-breaking hyphen
        "\u2012": "-",    # figure dash
        "\u2013": "-",    # en dash
        "\u2014": "-",    # em dash
        "\u2015": "-",    # horizontal bar
        "\u2212": "-",    # minus sign
        "\u2022": "-",    # bullet
        "\u00b7": "-",    # middle dot
        "\u30fb": "-",    # katakana middle dot
        "\u2026": "...",  # horizontal ellipsis
        "\u2116": "No.",  # numero sign
        "\u00bd": "1/2",  # vulgar fraction 1/2
        "\u00bc": "1/4",  # vulgar fraction 1/4
        "\u00be": "3/4",  # vulgar fraction 3/4
        "\u00a3": "GBP ", # pound sign
        "\u20ac": "EUR ", # euro sign
        "\u00b0": " deg", # degree sign
        "\u00a9": "",     # copyright
        "\u00ae": "",     # registered
        "\u2122": "",     # trademark
        "\u00a0": " ",    # non-breaking space
        "\u2009": " ",    # thin space
        "\u202f": " ",    # narrow no-break space
        "\u205f": " ",    # medium mathematical space
        "\u3000": " ",    # ideographic space
        "\u200b": "",     # zero-width space
        "\u200c": "",     # zero-width non-joiner
        "\u200d": "",     # zero-width joiner
        "\ufeff": "",     # UTF-8 BOM
        "\u00ad": "",     # soft hyphen
        # Cyrillic homoglyphs masquerading as Latin letters in web text
        "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p",
        "\u0441": "c", "\u0443": "y", "\u0445": "x", "\u0456": "i",
        "\u0410": "A", "\u0412": "B", "\u0415": "E", "\u041a": "K",
        "\u041c": "M", "\u041d": "H", "\u041e": "O", "\u0420": "P",
        "\u0421": "C", "\u0422": "T", "\u0425": "X",
    }
)


def normalize_text(text: str) -> str:
    """Fold all Unicode / extended-ASCII characters into clean 7-bit printable ASCII.

    Translates typographic punctuation, web symbols (e.g. ``№ -> No.``), and
    Cyrillic homoglyphs, decomposes accented Latin letters via ``NFKD``
    (e.g. ``café -> cafe``), strips remaining non-ASCII/control bytes, and
    collapses whitespace.

    Args:
        text: Raw input string.

    Returns:
        Pure 7-bit ASCII string (``result.isascii() == True``).
    """
    folded = text.translate(_TYPOGRAPHIC_MAP)
    ascii_only = unicodedata.normalize("NFKD", folded).encode("ascii", "ignore").decode("ascii")
    printable = "".join(ch if (ch == " " or " " <= ch <= "~") else " " for ch in ascii_only)
    return _WHITESPACE_RE.sub(" ", printable).strip()


@dataclass(frozen=True, slots=True)
class HygieneDecision:
    """Outcome of applying SPEC-WG-GEC-001 hygiene checks to a pair."""

    accepted: bool
    reason: str
    word_edits: int = 0
    char_edit_ratio: float = 0.0
    cosine_similarity: float = 0.0


def tokenize_words(text: str) -> list[str]:
    """Split text into deterministic word/punctuation tokens preserving sentinels.

    Args:
        text: Input sentence string.

    Returns:
        Ordered list of word and punctuation tokens.
    """
    normalized = normalize_text(text)
    if not normalized:
        return []
    return _WORD_PUNCT_RE.findall(normalized)


def compute_token_cosine_similarity(
    source_tokens: list[str],
    target_tokens: list[str],
) -> float:
    """Compute lowercase bag-of-tokens cosine similarity between two sentences.

    Args:
        source_tokens: Tokenized source sentence.
        target_tokens: Tokenized target sentence.

    Returns:
        Cosine similarity in ``[0.0, 1.0]``.
    """
    if not source_tokens or not target_tokens:
        return 0.0
    src_counts = Counter(tok.lower() for tok in source_tokens)
    tgt_counts = Counter(tok.lower() for tok in target_tokens)
    dot = sum(count * tgt_counts[tok] for tok, count in src_counts.items())
    if dot == 0:
        return 0.0
    src_norm = math.sqrt(sum(c * c for c in src_counts.values()))
    tgt_norm = math.sqrt(sum(c * c for c in tgt_counts.values()))
    return dot / (src_norm * tgt_norm)


def compute_char_edit_ratio(source: str, target: str) -> float:
    """Compute normalized character Levenshtein edit ratio.

    Args:
        source: Source sentence string.
        target: Target sentence string.

    Returns:
        Character edit distance divided by ``max(len(source), len(target))``.
    """
    max_len = max(len(source), len(target))
    if max_len == 0:
        return 0.0
    return Levenshtein.distance(source, target) / max_len


def _has_invalid_casing(text: str, config: HygieneConfig) -> bool:
    """Return True if text violates all-lower or ALL_CAPS filters."""
    has_alpha = any(ch.isalpha() for ch in text)
    if not has_alpha:
        return True
    if config.drop_all_lower and text.islower():
        return True
    return bool(config.drop_all_upper and text.isupper())


def _check_surface_bounds(
    source: str,
    target: str,
    config: HygieneConfig,
) -> str | None:
    """Return a rejection reason if raw string bounds or casing fail."""
    if not source or not target:
        return "empty"
    if len(source) < config.min_chars or len(target) < config.min_chars:
        return "too_short_chars"
    if (
        len(source.encode("utf-8")) > config.max_chars
        or len(target.encode("utf-8")) > config.max_chars
    ):
        return "too_long_bytes"
    if _has_invalid_casing(source, config) or _has_invalid_casing(target, config):
        return "invalid_casing"
    return None


def evaluate_pair(
    source: str,
    target: str,
    config: HygieneConfig,
    *,
    allow_identity: bool = False,
) -> HygieneDecision:
    """Apply all mandatory Rev 0.2.0 hygiene gates to a ``(source, target)`` pair.

    Args:
        source: Corrupted or unedited source sentence.
        target: Clean reference target sentence.
        config: Hygiene thresholds from ``PipelineConfig``.
        allow_identity: Whether zero-edit clean identity pairs are accepted.

    Returns:
        ``HygieneDecision`` detailing acceptance and computed edit metrics.
    """
    src = normalize_text(source)
    tgt = normalize_text(target)

    surface_err = _check_surface_bounds(src, tgt, config)
    if surface_err is not None:
        return HygieneDecision(accepted=False, reason=surface_err)

    src_tokens = tokenize_words(src)
    tgt_tokens = tokenize_words(tgt)
    if len(src_tokens) < config.min_tokens or len(tgt_tokens) < config.min_tokens:
        return HygieneDecision(accepted=False, reason="too_few_tokens")
    if len(src_tokens) > config.max_tokens or len(tgt_tokens) > config.max_tokens:
        return HygieneDecision(accepted=False, reason="too_many_tokens")

    word_edits = Levenshtein.distance(src_tokens, tgt_tokens)
    char_ratio = compute_char_edit_ratio(src, tgt)
    cosine_sim = compute_token_cosine_similarity(src_tokens, tgt_tokens)

    if word_edits == 0:
        if allow_identity:
            return HygieneDecision(True, "ok_identity", 0, 0.0, 1.0)
        return HygieneDecision(False, "no_edits", 0, 0.0, 1.0)

    if word_edits < config.min_word_edits or word_edits > config.max_word_edits:
        return HygieneDecision(False, "word_edits_out_of_range", word_edits, char_ratio, cosine_sim)
    if char_ratio > config.max_char_edit_ratio:
        return HygieneDecision(False, "char_edit_ratio_exceeded", word_edits, char_ratio, cosine_sim)
    if cosine_sim < config.min_cosine_similarity:
        return HygieneDecision(False, "low_cosine_similarity", word_edits, char_ratio, cosine_sim)

    return HygieneDecision(True, "ok", word_edits, char_ratio, cosine_sim)

"""Stage 1 protected-span masking and Stage II-III sentinel conditioning."""

__all__ = [
    "MAX_PROTECTED_SPANS",
    "MaskResult",
    "SpanOverflowError",
    "inject_protected_sentinel",
    "mask_protected_spans",
    "unmask_protected_spans",
]

import random
import re
from dataclasses import dataclass

MAX_PROTECTED_SPANS = 128

# Ordered left-to-right alternation matching SPEC-WG-GEC-001 Stage 1 protected classes:
# inline code, URLs, Windows/POSIX paths, snake_case, camelCase, and ALL_CAPS identifiers.
_PROTECTED_SPAN_RE = re.compile(
    r"`[^`\n]+`"
    r"|https?://[^\s<>\"']+"
    r"|[A-Za-z]:\\(?:[^\s\\/:*?\"<>|]+\\)*[^\s\\/:*?\"<>|]+"
    r"|/(?:[A-Za-z0-9._-]+/)+[A-Za-z0-9._-]+"
    r"|\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b"
    r"|\b[a-z]+[A-Z][A-Za-z0-9]*\b"
    r"|\b[A-Z]{2,}(?:_[A-Z0-9]+)+\b"
)

_SENTINEL_TEMPLATES: tuple[tuple[str, str], ...] = (
    ("In {tok}, ", ""),
    ("See {tok} before ", ""),
    ("Using {tok}, ", ""),
    ("", " (see {tok})"),
    ("", " inside {tok}"),
)


class SpanOverflowError(ValueError):
    """Raised when an input exceeds ``MAX_PROTECTED_SPANS`` (128)."""


@dataclass(frozen=True, slots=True)
class MaskResult:
    """Result of Stage 1 deterministic span masking."""

    masked_text: str
    spans: tuple[str, ...]


def mask_protected_spans(
    text: str,
    *,
    protected_token: str = "<PROTECTED>",
    max_spans: int = MAX_PROTECTED_SPANS,
) -> MaskResult:
    """Replace technical spans left-to-right with an atomic sentinel token.

    Args:
        text: Raw input text.
        protected_token: Atomic sentinel string for Stage 3 input.
        max_spans: Maximum allowed protected spans before raising overflow.

    Returns:
        ``MaskResult`` containing the masked text and ordered ``SpanTable``.

    Raises:
        SpanOverflowError: If more than ``max_spans`` spans are detected.
    """
    spans: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        spans.append(match.group(0))
        if len(spans) > max_spans:
            msg = f"Protected span count exceeded limit ({max_spans})"
            raise SpanOverflowError(msg)
        return protected_token

    masked = _PROTECTED_SPAN_RE.sub(_replace, text)
    return MaskResult(masked_text=masked, spans=tuple(spans))


def unmask_protected_spans(
    masked_text: str,
    spans: tuple[str, ...],
    *,
    protected_token: str = "<PROTECTED>",
) -> str:
    """Restore original protected spans verifying exact sentinel bijection.

    Args:
        masked_text: Text containing ``protected_token`` sentinels.
        spans: Immutable ``SpanTable`` captured during masking.
        protected_token: Atomic sentinel string to restore.

    Returns:
        Restored text with original protected bytes intact.

    Raises:
        ValueError: If sentinel count does not match ``len(spans)``.
    """
    found = masked_text.count(protected_token)
    if found != len(spans):
        msg = f"Sentinel bijection failed: expected {len(spans)}, found {found}"
        raise ValueError(msg)
    restored = masked_text
    for span in spans:
        restored = restored.replace(protected_token, span, 1)
    return restored


def inject_protected_sentinel(
    source: str,
    target: str,
    rng: random.Random,
    *,
    protected_token: str = "<PROTECTED>",
) -> tuple[str, str]:
    """Condition a training pair with an identical ``<PROTECTED>`` sentinel.

    Injects the sentinel identically into both ``source`` and ``target`` so the
    gold alignment forces ``$KEEP`` on ``<PROTECTED>`` and trains the encoder to
    maintain grammatical agreement across masked technical spans.

    Args:
        source: Source sentence string.
        target: Target sentence string.
        rng: Deterministic random number generator.
        protected_token: Atomic sentinel string.

    Returns:
        Tuple of ``(conditioned_source, conditioned_target)``.
    """
    if protected_token in source or protected_token in target:
        return source, target

    prefix_tmpl, suffix_tmpl = rng.choice(_SENTINEL_TEMPLATES)
    if prefix_tmpl:
        prefix = prefix_tmpl.format(tok=protected_token)
        # Lowercase leading word only when sentence starts with a standard capitalized word.
        src_body = _lowercase_leading_word(source)
        tgt_body = _lowercase_leading_word(target)
        return f"{prefix}{src_body}", f"{prefix}{tgt_body}"

    suffix = suffix_tmpl.format(tok=protected_token)
    return _append_before_terminal_punct(source, suffix), _append_before_terminal_punct(
        target, suffix
    )


def _lowercase_leading_word(text: str) -> str:
    """Lowercase the first character if the sentence starts with a normal word."""
    if len(text) < 2:
        return text
    if text[0].isupper() and text[1].islower() and not text.startswith("I "):
        return text[0].lower() + text[1:]
    return text


def _append_before_terminal_punct(text: str, suffix: str) -> str:
    """Insert a clause suffix immediately before terminal punctuation."""
    stripped = text.rstrip()
    if stripped and stripped[-1] in ".!?":
        return f"{stripped[:-1]}{suffix}{stripped[-1]}"
    return f"{stripped}{suffix}"

"""Track A clean-room synthetic error generator for Stage II and Stage III."""

__all__ = [
    "CorruptionResult",
    "corrupt_sentence",
]

import random
from dataclasses import dataclass

import lemminflect

from gec_engine.data.hygiene import tokenize_words

_CONFUSABLE_GROUPS: tuple[tuple[str, ...], ...] = (
    ("their", "there", "they're"),
    ("its", "it's"),
    ("your", "you're"),
    ("affect", "effect"),
    ("then", "than"),
    ("to", "too", "two"),
    ("accept", "except"),
    ("lose", "loose"),
    ("weather", "whether"),
    ("whose", "who's"),
    ("principal", "principle"),
    ("advice", "advise"),
    ("breath", "breathe"),
    ("passed", "past"),
    ("peace", "piece"),
    ("ensure", "insure"),
    ("fewer", "less"),
    ("cite", "site", "sight"),
    ("complement", "compliment"),
    ("stationary", "stationery"),
    ("who", "whom"),
)

_CONFUSABLE_MAP: dict[str, tuple[str, ...]] = {
    word: tuple(alt for alt in group if alt != word)
    for group in _CONFUSABLE_GROUPS
    for word in group
}

_ARTICLE_SWAPS: dict[str, tuple[str, ...]] = {
    "a": ("an", "the"),
    "an": ("a", "the"),
    "the": ("a", ""),
}

_PREPOSITION_SWAPS: dict[str, tuple[str, ...]] = {
    "in": ("on", "at", "into"),
    "on": ("in", "at", "onto"),
    "at": ("in", "on", "to"),
    "to": ("for", "at", "into"),
    "for": ("to", "of", "with"),
    "with": ("by", "from", "for"),
    "by": ("with", "from", "at"),
    "from": ("of", "by", "with"),
    "of": ("for", "from", "in"),
    "about": ("around", "of", "on"),
}

_AUX_VERB_SWAPS: dict[str, tuple[str, ...]] = {
    "is": ("are", "was"),
    "are": ("is", "were"),
    "was": ("were", "is"),
    "were": ("was", "are"),
    "has": ("have", "had"),
    "have": ("has", "had"),
    "does": ("do", "did"),
    "do": ("does", "did"),
}

_QWERTY_NEIGHBORS: dict[str, str] = {
    "a": "qwsz",
    "b": "vghn",
    "c": "xdfv",
    "d": "erfcxs",
    "e": "wsdr",
    "f": "rtgvcd",
    "g": "tyhbvf",
    "h": "yujnbg",
    "i": "ujko",
    "j": "uikmnh",
    "k": "iolmj",
    "l": "opk",
    "m": "njk",
    "n": "bhjm",
    "o": "iklp",
    "p": "ol",
    "q": "wa",
    "r": "edft",
    "s": "wedxza",
    "t": "rfgy",
    "u": "yhji",
    "v": "cfgb",
    "w": "qase",
    "x": "zsdc",
    "y": "tghu",
    "z": "asx",
}

_PHONETIC_SUBS: tuple[tuple[str, str], ...] = (
    ("ie", "ei"),
    ("ei", "ie"),
    ("ph", "f"),
    ("tion", "shun"),
    ("ck", "k"),
    ("ght", "te"),
    ("ance", "ence"),
    ("ence", "ance"),
    ("able", "ible"),
    ("ible", "able"),
)


@dataclass(frozen=True, slots=True)
class CorruptionResult:
    """Output of applying clean-room synthetic corruptions to a clean sentence."""

    corrupted: str
    clean: str
    applied_ops: tuple[str, ...]


def _match_case(original: str, replacement: str) -> str:
    """Match basic capitalization of the original token."""
    if not replacement:
        return replacement
    if original.istitle():
        return replacement.capitalize()
    if original.isupper() and len(original) > 1:
        return replacement.upper()
    return replacement


def _apply_spelling_typo(word: str, rng: random.Random) -> str:
    """Introduce a realistic keyboard or phonetic typo into an alpha word."""
    lower = word.lower()
    for src_pat, dst_pat in _PHONETIC_SUBS:
        if src_pat in lower and rng.random() < 0.45:
            return _match_case(word, lower.replace(src_pat, dst_pat, 1))

    if len(lower) < 4:
        return word

    mode = rng.choice(("transpose", "delete", "duplicate", "qwerty"))
    idx = rng.randint(1, len(lower) - 2)
    if mode == "transpose":
        mutated = lower[:idx] + lower[idx + 1] + lower[idx] + lower[idx + 2 :]
    elif mode == "delete":
        mutated = lower[:idx] + lower[idx + 1 :]
    elif mode == "duplicate":
        mutated = lower[:idx] + lower[idx] + lower[idx:]
    else:
        neighbors = _QWERTY_NEIGHBORS.get(lower[idx], "")
        if not neighbors:
            return word
        mutated = lower[:idx] + rng.choice(neighbors) + lower[idx + 1 :]
    return _match_case(word, mutated)


def _apply_inflection_error(word: str, rng: random.Random) -> str | None:
    """Swap a verb or noun to a conflicting morphological inflection."""
    lower = word.lower()
    if lower in _AUX_VERB_SWAPS:
        return _match_case(word, rng.choice(_AUX_VERB_SWAPS[lower]))

    lemmas = lemminflect.getAllLemmas(lower)
    for pos in ("VERB", "NOUN"):
        if pos not in lemmas:
            continue
        lemma = lemmas[pos][0]
        inflections = lemminflect.getAllInflections(lemma, upos=pos)
        candidates = [
            form
            for forms in inflections.values()
            for form in forms
            if form.lower() != lower
        ]
        if candidates:
            return _match_case(word, rng.choice(candidates))
    return None


def _detokenize(tokens: list[str]) -> str:
    """Reassemble tokens with clean English punctuation spacing."""
    no_space_before = {".", ",", ";", ":", "!", "?", ")", "]", "%"}
    no_space_after = {"(", "["}
    parts: list[str] = []
    for idx, tok in enumerate(tokens):
        if not tok:
            continue
        if idx == 0 or tok in no_space_before or (parts and parts[-1] in no_space_after):
            parts.append(tok)
        else:
            parts.append(" " + tok)
    return "".join(parts)


def _try_corrupt_token(
    token: str,
    rng: random.Random,
    *,
    protected_token: str,
) -> tuple[str, str] | None:
    """Attempt a single corruption on a candidate token."""
    if token == protected_token or not token[0].isalpha():
        return None
    lower = token.lower()

    if lower in _CONFUSABLE_MAP and rng.random() < 0.70:
        return _match_case(token, rng.choice(_CONFUSABLE_MAP[lower])), "confusable"
    if lower in _ARTICLE_SWAPS and rng.random() < 0.55:
        return _match_case(token, rng.choice(_ARTICLE_SWAPS[lower])), "article"
    if lower in _PREPOSITION_SWAPS and rng.random() < 0.50:
        return _match_case(token, rng.choice(_PREPOSITION_SWAPS[lower])), "preposition"

    roll = rng.random()
    if roll < 0.45:
        inflected = _apply_inflection_error(token, rng)
        if inflected is not None and inflected != token:
            return inflected, "inflection"
    if len(token) >= 4:
        typo = _apply_spelling_typo(token, rng)
        if typo != token:
            return typo, "spelling"
    return None


def corrupt_sentence(
    clean_sentence: str,
    rng: random.Random,
    *,
    max_corruptions: int = 3,
    protected_token: str = "<PROTECTED>",
) -> CorruptionResult:
    """Apply 1 to ``max_corruptions`` realistic English errors to a clean sentence.

    Args:
        clean_sentence: Grammatically clean English sentence.
        rng: Deterministic random number generator.
        max_corruptions: Upper bound on edits introduced per sentence.
        protected_token: Sentinel token that must never be modified.

    Returns:
        ``CorruptionResult`` containing the corrupted text, original text, and
        applied corruption categories.
    """
    tokens = tokenize_words(clean_sentence)
    if len(tokens) < 3:
        return CorruptionResult(clean_sentence, clean_sentence, ())

    target_edits = rng.randint(1, max(1, max_corruptions))
    candidate_indices = [
        idx
        for idx, tok in enumerate(tokens)
        if tok != protected_token and tok[0].isalpha()
    ]
    rng.shuffle(candidate_indices)

    mutated = list(tokens)
    ops: list[str] = []
    for idx in candidate_indices:
        if len(ops) >= target_edits:
            break
        outcome = _try_corrupt_token(
            mutated[idx], rng, protected_token=protected_token
        )
        if outcome is None:
            continue
        replacement, op_name = outcome
        mutated[idx] = replacement
        ops.append(op_name)

    if not ops:
        return CorruptionResult(clean_sentence, clean_sentence, ())

    corrupted = _detokenize(mutated)
    return CorruptionResult(corrupted=corrupted, clean=clean_sentence, applied_ops=tuple(ops))

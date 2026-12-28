"""GECToR v1.0.0 directional aligner, Round-Trip Decode Gate, and 5k tag vocabulary."""

from __future__ import annotations

__all__ = [
    "DETECT_EDIT_ID",
    "DETECT_KEEP_ID",
    "IGNORE_INDEX",
    "PINNED_CONFUSABLE_TAGS",
    "RESERVED_INFLECT_MAP",
    "RESERVED_TAGS",
    "START_TOKEN",
    "AlignedSentence",
    "TagVocabulary",
    "TokenizerCheckReport",
    "align_sentence_pair",
    "decode_gec_tag",
    "preserve_query_casing",
    "verify_ettin_tokenizer",
    "verify_round_trip_tag",
]

import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import lemminflect
from rapidfuzz.distance import Levenshtein

from gec_engine.data.hygiene import tokenize_words

if TYPE_CHECKING:
    from collections import Counter
    from pathlib import Path

START_TOKEN = "$START"
IGNORE_INDEX = -100
DETECT_KEEP_ID = 0
DETECT_EDIT_ID = 1

TAG_KEEP = "$KEEP"
TAG_DELETE = "$DELETE"
TAG_SPELL = "$SPELL"
TAG_INFLECT = "$INFLECT"

RESERVED_INFLECT_MAP: dict[str, tuple[str, str]] = {
    "$INFLECT_NN": ("NOUN", "NN"),
    "$INFLECT_NNS": ("NOUN", "NNS"),
    "$INFLECT_VB": ("VERB", "VB"),
    "$INFLECT_VBD": ("VERB", "VBD"),
    "$INFLECT_VBG": ("VERB", "VBG"),
    "$INFLECT_VBN": ("VERB", "VBN"),
    "$INFLECT_VBP": ("VERB", "VBP"),
    "$INFLECT_VBZ": ("VERB", "VBZ"),
    "$INFLECT_JJ": ("ADJ", "JJ"),
    "$INFLECT_JJR": ("ADJ", "JJR"),
    "$INFLECT_JJS": ("ADJ", "JJS"),
}

# Pinned bidirectional confusable & high-value punctuation tags (lowercase, case-inheriting at decode).
PINNED_CONFUSABLE_TAGS: tuple[str, ...] = (
    "$REPLACE_;",
    "$REPLACE_affect",
    "$REPLACE_effect",
    "$REPLACE_complement",
    "$REPLACE_compliment",
    "$REPLACE_principle",
    "$REPLACE_principal",
    "$REPLACE_stationery",
    "$REPLACE_stationary",
    "$REPLACE_whether",
    "$REPLACE_weather",
    "$REPLACE_there",
    "$REPLACE_their",
    "$REPLACE_they're",
    "$REPLACE_elicit",
    "$REPLACE_illicit",
    "$REPLACE_ensure",
    "$REPLACE_insure",
    "$REPLACE_its",
    "$REPLACE_it's",
    "$REPLACE_your",
    "$REPLACE_you're",
    "$REPLACE_then",
    "$REPLACE_than",
    "$REPLACE_to",
    "$REPLACE_too",
    "$REPLACE_two",
    "$REPLACE_accept",
    "$REPLACE_except",
    "$REPLACE_lose",
    "$REPLACE_loose",
    "$REPLACE_whose",
    "$REPLACE_who's",
    "$REPLACE_advice",
    "$REPLACE_advise",
    "$REPLACE_breath",
    "$REPLACE_breathe",
    "$REPLACE_passed",
    "$REPLACE_past",
    "$REPLACE_peace",
    "$REPLACE_piece",
    "$REPLACE_fewer",
    "$REPLACE_less",
    "$REPLACE_cite",
    "$REPLACE_site",
    "$REPLACE_sight",
    "$REPLACE_council",
    "$REPLACE_counsel",
    "$REPLACE_who",
    "$REPLACE_whom",
    "$REPLACE_lay",
    "$REPLACE_lie",
    "$REPLACE_farther",
    "$REPLACE_further",
    "$REPLACE_desert",
    "$REPLACE_dessert",
    "$REPLACE_allusion",
    "$REPLACE_illusion",
    "$REPLACE_discreet",
    "$REPLACE_discrete",
    "$REPLACE_eminent",
    "$REPLACE_imminent",
    "$REPLACE_prescribe",
    "$REPLACE_proscribe",
    "$REPLACE_altar",
    "$REPLACE_alter",
    "$REPLACE_capital",
    "$REPLACE_capitol",
    "$REPLACE_coarse",
    "$REPLACE_course",
    "$REPLACE_everyday",
    "$REPLACE_historic",
    "$REPLACE_historical",
)

RESERVED_TAGS: tuple[str, ...] = (
    TAG_KEEP,
    TAG_DELETE,
    TAG_SPELL,
    TAG_INFLECT,
    "$TRANSFORM_CASE_CAPITAL",
    "$TRANSFORM_CASE_LOWER",
    "$TRANSFORM_CASE_UPPER",
    "$INFLECT_NN",
    "$INFLECT_NNS",
    "$INFLECT_VB",
    "$INFLECT_VBD",
    "$INFLECT_VBG",
    "$INFLECT_VBN",
    "$INFLECT_VBP",
    "$INFLECT_VBZ",
    "$INFLECT_JJ",
    "$INFLECT_JJR",
    "$INFLECT_JJS",
    *PINNED_CONFUSABLE_TAGS,
)

# Standard English words whose sentence-initial Titlecase should fold to lowercase $REPLACE_*.
_PRONOUN_KEEP_UPPER: frozenset[str] = frozenset({"I", "I'm", "I've", "I'll", "I'd"})


@dataclass(frozen=True, slots=True)
class AlignedSentence:
    """Word-level GECToR edit tags aligned to ``[$START, *source_tokens]``."""

    source_tokens: tuple[str, ...]
    tags: tuple[str, ...]
    detect_labels: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class TokenizerCheckReport:
    """Verification report for Ettin-68M tokenizer and ``<PROTECTED>`` alignment."""

    model_name: str
    base_vocab_size: int
    vocab_with_protected: int
    padded_embedding_size: int
    protected_token_id: int
    protected_is_single_token: bool
    typo_unk_count: int
    subword_alignment_ok: bool


def preserve_query_casing(source: str, target: str) -> str:
    """Mirror Rust ``gec_text::preserve_query_casing`` for lowercase ``$REPLACE_*`` tags.

    Args:
        source: Original surface token in the input sentence.
        target: Candidate replacement string.

    Returns:
        Replacement with source casing inherited when ``target`` is all-lowercase.
    """
    if not target or not target.islower():
        return target
    if source.isupper() and len(source) > 1:
        return target.upper()
    if source[:1].isupper() and source[1:].islower():
        return target[:1].upper() + target[1:]
    return target


def _decode_inflect_tag(source_word: str, tag: str) -> str | None:
    """Apply a directional ``$INFLECT_*`` tag using ``lemminflect``."""
    upos, penn_tag = RESERVED_INFLECT_MAP[tag]
    lemmas = lemminflect.getAllLemmas(source_word.lower()).get(upos)
    if not lemmas:
        return None
    forms = lemminflect.getInflection(lemmas[0], tag=penn_tag)
    if not forms:
        return None
    return preserve_query_casing(source_word, forms[0])


def decode_gec_tag(source_word: str, tag: str) -> str | None:
    """Deterministic Python mirror of Rust ``gec_text::decode_gec_tag``.

    Args:
        source_word: Input surface word.
        tag: GECToR edit tag string.

    Returns:
        Decoded target surface string, or ``None`` if the tag cannot be applied.
    """
    result: str | None = None
    if tag == TAG_KEEP:
        result = source_word
    elif tag == TAG_DELETE:
        result = ""
    elif tag.startswith("$REPLACE_"):
        result = preserve_query_casing(source_word, tag.removeprefix("$REPLACE_"))
    elif tag == "$TRANSFORM_CASE_CAPITAL":
        result = source_word[:1].upper() + source_word[1:].lower()
    elif tag == "$TRANSFORM_CASE_LOWER":
        result = source_word.lower()
    elif tag == "$TRANSFORM_CASE_UPPER":
        result = source_word.upper()
    elif tag in RESERVED_INFLECT_MAP:
        result = _decode_inflect_tag(source_word, tag)
    return result


def verify_round_trip_tag(
    source_word: str,
    tag: str,
    expected_target: str,
) -> bool:
    """Verify that applying ``tag`` to ``source_word`` reconstructs ``expected_target``.

    Args:
        source_word: Original surface word.
        tag: Proposed GECToR edit tag.
        expected_target: Ground-truth target word.

    Returns:
        True if the tag round-trips verbatim (or is a deferred ``$SPELL``/``$APPEND_*`` tag).
    """
    if tag in {TAG_SPELL, TAG_INFLECT} or tag.startswith("$APPEND_"):
        return True
    return decode_gec_tag(source_word, tag) == expected_target


def _classify_case_transform(src: str, tgt: str) -> str | None:
    """Return a case g-transformation tag if tokens differ only in casing."""
    if src.lower() != tgt.lower():
        return None
    if tgt.islower():
        return "$TRANSFORM_CASE_LOWER"
    if tgt.isupper():
        return "$TRANSFORM_CASE_UPPER"
    if tgt[0].isupper() and tgt[1:].islower():
        return "$TRANSFORM_CASE_CAPITAL"
    return None


def _classify_inflection_tag(
    src: str,
    tgt: str,
    *,
    preferred_upos: str | None = None,
) -> str | None:
    """Return a verified directional ``$INFLECT_<PENN_TAG>`` label.

    Prioritizes ``VERB`` over ``NOUN`` when ambiguous (unless ``preferred_upos``
    specifies otherwise) and enforces the Round-Trip Decode Gate so tags like
    ``$INFLECT_NNS`` are never emitted on plural-to-singular or verb edits.
    """
    src_l = src.lower()
    tgt_l = tgt.lower()
    if src_l == tgt_l or not src.isalpha() or not tgt.isalpha():
        return None

    pos_order = ("VERB", "NOUN", "ADJ")
    if preferred_upos in pos_order:
        pos_order = (preferred_upos, *(p for p in pos_order if p != preferred_upos))

    lemmas = lemminflect.getAllLemmas(src_l)
    for pos in pos_order:
        lemma_tuple = lemmas.get(pos)
        if not lemma_tuple:
            continue
        inflections = lemminflect.getAllInflections(lemma_tuple[0], upos=pos)
        for penn_tag, forms in inflections.items():
            candidate = f"$INFLECT_{penn_tag}"
            if candidate not in RESERVED_INFLECT_MAP:
                continue
            if tgt_l in (f.lower() for f in forms) and verify_round_trip_tag(
                src, candidate, tgt
            ):
                return candidate
    return None


def _make_replace_tag(src: str, tgt: str) -> str:
    """Emit lowercase ``$REPLACE_<tgt_low>`` when source casing inherits cleanly."""
    if tgt not in _PRONOUN_KEEP_UPPER:
        low_tag = f"$REPLACE_{tgt.lower()}"
        if verify_round_trip_tag(src, low_tag, tgt):
            return low_tag
    return f"$REPLACE_{tgt}"


def _classify_replacement(
    src: str,
    tgt: str,
    *,
    protected_token: str,
    preferred_upos: str | None = None,
) -> str:
    """Map a single-token substitution to a round-trip verified GECToR edit tag."""
    if src in (protected_token, tgt):
        return TAG_KEEP
    case_tag = _classify_case_transform(src, tgt)
    if case_tag is not None and verify_round_trip_tag(src, case_tag, tgt):
        return case_tag
    inflect_tag = _classify_inflection_tag(src, tgt, preferred_upos=preferred_upos)
    if inflect_tag is not None:
        return inflect_tag
    return _make_replace_tag(src, tgt)


def _is_spelling_like_replace(src_tok: str, tag: str) -> bool:
    """Return True when an OOV ``$REPLACE_t`` tag represents a close spelling typo."""
    if not tag.startswith("$REPLACE_"):
        return False
    replacement = tag.removeprefix("$REPLACE_")
    if not src_tok.isalpha() or not replacement.isalpha():
        return False
    max_typo_dist = 2
    return Levenshtein.distance(src_tok.lower(), replacement.lower()) <= max_typo_dist


def align_sentence_pair(
    source: str,
    target: str,
    *,
    protected_token: str = "<PROTECTED>",
    source_upos: list[str] | None = None,
) -> AlignedSentence:
    """Align a ``(source, target)`` pair into verified per-word GECToR edit tags.

    Prepends ``$START`` to the source sequence so leading insertions attach as
    ``$APPEND_<tok>`` on index 0. Protected placeholder tokens are strictly locked
    to ``$KEEP``. Every replacement tag passes the Round-Trip Decode Gate.

    Args:
        source: Source sentence string.
        target: Clean target sentence string.
        protected_token: Atomic placeholder token locked to ``$KEEP``.
        source_upos: Optional per-word UPOS tags aligned to ``tokenize_words(source)``.

    Returns:
        ``AlignedSentence`` with parallel source tokens, edit tags, and binary
        error-detection labels.
    """
    src_words = tokenize_words(source)
    src_tokens = [START_TOKEN, *src_words]
    tgt_tokens = [START_TOKEN, *tokenize_words(target)]
    tags = [TAG_KEEP] * len(src_tokens)

    for op in Levenshtein.opcodes(src_tokens, tgt_tokens):
        if op.tag == "equal":
            continue
        if op.tag == "delete":
            for i in range(op.src_start, op.src_end):
                if src_tokens[i] != protected_token:
                    tags[i] = TAG_DELETE
        elif op.tag == "insert":
            anchor = max(0, op.src_start - 1)
            if src_tokens[anchor] != protected_token:
                tags[anchor] = f"$APPEND_{tgt_tokens[op.dest_start]}"
        elif op.tag == "replace":
            _apply_replace_span(
                (src_tokens, tgt_tokens, tags),
                op=op,
                protected_token=protected_token,
                source_upos=source_upos,
            )

    detect_labels = tuple(
        DETECT_KEEP_ID if tag == TAG_KEEP else DETECT_EDIT_ID for tag in tags
    )
    return AlignedSentence(
        source_tokens=tuple(src_tokens),
        tags=tuple(tags),
        detect_labels=detect_labels,
    )


def _apply_replace_span(
    buffers: tuple[list[str], list[str], list[str]],
    *,
    op: object,
    protected_token: str = "<PROTECTED>",
    source_upos: list[str] | None = None,
) -> None:
    """Populate replacement and trailing deletion tags for one opcode span."""
    src_tokens, tgt_tokens, tags = buffers
    src_start = int(op.src_start)  # type: ignore[attr-defined]
    src_end = int(op.src_end)  # type: ignore[attr-defined]
    dest_start = int(op.dest_start)  # type: ignore[attr-defined]
    dest_end = int(op.dest_end)  # type: ignore[attr-defined]

    paired = min(src_end - src_start, dest_end - dest_start)
    for offset in range(paired):
        s_idx = src_start + offset
        t_idx = dest_start + offset
        upos = (
            source_upos[s_idx - 1]
            if source_upos is not None and 0 < s_idx <= len(source_upos)
            else None
        )
        tags[s_idx] = _classify_replacement(
            src_tokens[s_idx],
            tgt_tokens[t_idx],
            protected_token=protected_token,
            preferred_upos=upos,
        )
    for s_idx in range(src_start + paired, src_end):
        if src_tokens[s_idx] != protected_token:
            tags[s_idx] = TAG_DELETE


class TagVocabulary:
    """Fixed-size 5,000-label GECToR edit-tag vocabulary with ``$SPELL`` routing."""

    def __init__(self, tag_to_id: dict[str, int]) -> None:
        """Initialize from an ordered ``tag -> id`` mapping."""
        if TAG_KEEP not in tag_to_id or TAG_SPELL not in tag_to_id:
            msg = "TagVocabulary must include $KEEP and $SPELL"
            raise ValueError(msg)
        self._tag_to_id = dict(tag_to_id)
        self._id_to_tag = {idx: tag for tag, idx in tag_to_id.items()}

    def __len__(self) -> int:
        """Return vocabulary size."""
        return len(self._tag_to_id)

    def __contains__(self, tag: str) -> bool:
        """Return True if ``tag`` is present in the vocabulary."""
        return tag in self._tag_to_id

    @classmethod
    def build_from_counts(
        cls,
        tag_counts: Counter[str],
        *,
        max_size: int = 5000,
    ) -> TagVocabulary:
        """Construct a bounded vocabulary prioritizing reserved & pinned tags then frequency.

        Args:
            tag_counts: Observed edit-tag frequency counter across training data.
            max_size: Maximum total tag vocabulary size (default 5,000).

        Returns:
            Constructed ``TagVocabulary``.
        """
        tag_to_id: dict[str, int] = {}
        for reserved in RESERVED_TAGS:
            if len(tag_to_id) < max_size and reserved not in tag_to_id:
                tag_to_id[reserved] = len(tag_to_id)

        for tag, _count in tag_counts.most_common():
            if len(tag_to_id) >= max_size:
                break
            if tag not in tag_to_id:
                tag_to_id[tag] = len(tag_to_id)

        return cls(tag_to_id)

    def encode_aligned(self, aligned: AlignedSentence) -> tuple[list[int], list[int]]:
        """Encode aligned tags into integer IDs, delegating OOV typos to ``$SPELL``.

        Args:
            aligned: Word-level aligned sentence.

        Returns:
            Tuple of ``(tag_ids, detect_ids)``.
        """
        keep_id = self._tag_to_id[TAG_KEEP]
        spell_id = self._tag_to_id[TAG_SPELL]
        tag_ids: list[int] = []
        detect_ids: list[int] = []

        for tok, tag in zip(aligned.source_tokens, aligned.tags, strict=True):
            if tag in self._tag_to_id:
                tag_id = self._tag_to_id[tag]
            elif _is_spelling_like_replace(tok, tag):
                tag_id = spell_id
            else:
                tag_id = keep_id
            tag_ids.append(tag_id)
            detect_ids.append(DETECT_KEEP_ID if tag_id == keep_id else DETECT_EDIT_ID)

        return tag_ids, detect_ids

    def decode_id(self, tag_id: int) -> str:
        """Decode an integer tag ID back to its string label."""
        return self._id_to_tag[tag_id]

    def save(self, output_dir: Path) -> Path:
        """Persist ``tag_vocab.json`` and ``detect_vocab.json`` to disk.

        Args:
            output_dir: Destination directory.

        Returns:
            Path to ``tag_vocab.json``.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        tag_path = output_dir / "tag_vocab.json"
        detect_path = output_dir / "detect_vocab.json"
        tag_path.write_text(
            json.dumps(self._tag_to_id, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        detect_path.write_text(
            json.dumps({"KEEP": DETECT_KEEP_ID, "EDIT": DETECT_EDIT_ID}, indent=2)
            + "\n",
            encoding="utf-8",
        )
        return tag_path

    @classmethod
    def load(cls, vocab_path: Path) -> TagVocabulary:
        """Load a persisted ``tag_vocab.json`` file."""
        raw = json.loads(vocab_path.read_text(encoding="utf-8"))
        return cls({str(k): int(v) for k, v in raw.items()})


def verify_ettin_tokenizer(
    model_name: str = "jhu-clsp/ettin-encoder-68m",
    *,
    protected_token: str = "<PROTECTED>",
    pad_multiple: int = 64,
    max_seq_len: int = 128,
) -> TokenizerCheckReport:
    """Verify Ettin-68M tokenization, ``<PROTECTED>`` atomicity, and subword masks.

    Args:
        model_name: Hugging Face model identifier for the Ettin tokenizer.
        protected_token: Atomic placeholder token to register.
        pad_multiple: SIMD embedding alignment multiple (default 64).
        max_seq_len: Maximum sequence length clamp (default 128).

    Returns:
        ``TokenizerCheckReport`` summarizing empirical verification checks.
    """
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    base_vocab_size = len(tokenizer)
    tokenizer.add_special_tokens({"additional_special_tokens": [protected_token]})
    vocab_with_protected = len(tokenizer)
    padded_size = math.ceil(vocab_with_protected / pad_multiple) * pad_multiple

    protected_ids = tokenizer.encode(protected_token, add_special_tokens=False)
    protected_is_single = len(protected_ids) == 1
    protected_id = protected_ids[0] if protected_ids else -1

    severe_typos = [
        "definately recieve accomodate teh wierd phoenetic misspeled wrd",
        "thier are alot of enviroment issues in <PROTECTED> todays",
    ]
    unk_id = tokenizer.unk_token_id
    typo_unk_count = 0
    for sample in severe_typos:
        encoded = tokenizer.encode(sample, add_special_tokens=False)
        if unk_id is not None:
            typo_unk_count += sum(1 for tid in encoded if tid == unk_id)

    words = ["In", protected_token, ",", "thier", "code", "work", "fine", "."]
    batch = tokenizer(
        words,
        is_split_into_words=True,
        truncation=True,
        max_length=max_seq_len,
    )
    word_ids = batch.word_ids()
    seen_words: set[int] = set()
    for wid in word_ids:
        if wid is not None:
            seen_words.add(wid)

    expected_words = set(range(len(words)))
    subword_alignment_ok = seen_words == expected_words and protected_is_single

    return TokenizerCheckReport(
        model_name=model_name,
        base_vocab_size=base_vocab_size,
        vocab_with_protected=vocab_with_protected,
        padded_embedding_size=padded_size,
        protected_token_id=protected_id,
        protected_is_single_token=protected_is_single,
        typo_unk_count=typo_unk_count,
        subword_alignment_ok=subword_alignment_ok,
    )

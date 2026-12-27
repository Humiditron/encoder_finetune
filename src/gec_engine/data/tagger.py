"""GECToR word-level edit alignment, 5k tag vocabulary, and Ettin subword checks."""

__all__ = [
    "DETECT_EDIT_ID",
    "DETECT_KEEP_ID",
    "IGNORE_INDEX",
    "RESERVED_TAGS",
    "START_TOKEN",
    "AlignedSentence",
    "TagVocabulary",
    "TokenizerCheckReport",
    "align_sentence_pair",
    "verify_ettin_tokenizer",
]

import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import lemminflect
from rapidfuzz.distance import Levenshtein

from gec_engine.data.hygiene import tokenize_words

START_TOKEN = "$START"
IGNORE_INDEX = -100
DETECT_KEEP_ID = 0
DETECT_EDIT_ID = 1

TAG_KEEP = "$KEEP"
TAG_DELETE = "$DELETE"
TAG_SPELL = "$SPELL"
TAG_INFLECT = "$INFLECT"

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
)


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


def _classify_inflection_tag(src: str, tgt: str) -> str | None:
    """Return an ``$INFLECT_<PENN_TAG>`` label if ``tgt`` is an inflection of ``src``."""
    src_l = src.lower()
    tgt_l = tgt.lower()
    if src_l == tgt_l or not src.isalpha() or not tgt.isalpha():
        return None
    lemmas = lemminflect.getAllLemmas(src_l)
    for pos, lemma_tuple in lemmas.items():
        if pos not in {"VERB", "NOUN", "ADJ"}:
            continue
        inflections = lemminflect.getAllInflections(lemma_tuple[0], upos=pos)
        for penn_tag, forms in inflections.items():
            if tgt_l in (f.lower() for f in forms):
                candidate = f"$INFLECT_{penn_tag}"
                return candidate if candidate in RESERVED_TAGS else TAG_INFLECT
    return None


def _classify_replacement(src: str, tgt: str, *, protected_token: str) -> str:
    """Map a single-token substitution to its GECToR edit tag."""
    if src == protected_token or src == tgt:
        return TAG_KEEP
    case_tag = _classify_case_transform(src, tgt)
    if case_tag is not None:
        return case_tag
    inflect_tag = _classify_inflection_tag(src, tgt)
    if inflect_tag is not None:
        return inflect_tag
    return f"$REPLACE_{tgt}"


def _is_spelling_like_replace(src_tok: str, tag: str) -> bool:
    """Return True when an OOV ``$REPLACE_t`` tag represents a close spelling typo."""
    if not tag.startswith("$REPLACE_"):
        return False
    replacement = tag.removeprefix("$REPLACE_")
    if not src_tok.isalpha() or not replacement.isalpha():
        return False
    return Levenshtein.distance(src_tok.lower(), replacement.lower()) <= 2


def align_sentence_pair(
    source: str,
    target: str,
    *,
    protected_token: str = "<PROTECTED>",
) -> AlignedSentence:
    """Align a ``(source, target)`` pair into per-word GECToR edit and detect tags.

    Prepends ``$START`` to the source sequence so leading insertions attach as
    ``$APPEND_<tok>`` on index 0. Protected sentinel tokens are strictly locked
    to ``$KEEP``.

    Args:
        source: Source sentence string.
        target: Clean target sentence string.
        protected_token: Atomic sentinel token locked to ``$KEEP``.

    Returns:
        ``AlignedSentence`` with parallel source tokens, edit tags, and binary
        error-detection labels.
    """
    src_tokens = [START_TOKEN, *tokenize_words(source)]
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
                inserted = tgt_tokens[op.dest_start]
                tags[anchor] = f"$APPEND_{inserted}"
        elif op.tag == "replace":
            span_src = op.src_end - op.src_start
            span_tgt = op.dest_end - op.dest_start
            paired = min(span_src, span_tgt)
            for offset in range(paired):
                s_idx = op.src_start + offset
                t_idx = op.dest_start + offset
                tags[s_idx] = _classify_replacement(
                    src_tokens[s_idx],
                    tgt_tokens[t_idx],
                    protected_token=protected_token,
                )
            for s_idx in range(op.src_start + paired, op.src_end):
                if src_tokens[s_idx] != protected_token:
                    tags[s_idx] = TAG_DELETE

    detect_labels = tuple(
        DETECT_KEEP_ID if tag == TAG_KEEP else DETECT_EDIT_ID for tag in tags
    )
    return AlignedSentence(
        source_tokens=tuple(src_tokens),
        tags=tuple(tags),
        detect_labels=detect_labels,
    )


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

    @classmethod
    def build_from_counts(
        cls,
        tag_counts: Counter[str],
        *,
        max_size: int = 5000,
    ) -> TagVocabulary:
        """Construct a bounded vocabulary prioritizing reserved tags then frequency.

        Args:
            tag_counts: Observed edit-tag frequency counter across training data.
            max_size: Maximum total tag vocabulary size (default 5,000).

        Returns:
            Constructed ``TagVocabulary``.
        """
        tag_to_id: dict[str, int] = {}
        for reserved in RESERVED_TAGS:
            if len(tag_to_id) < max_size:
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
        protected_token: Atomic sentinel token to register.
        pad_multiple: SIMD embedding alignment multiple (default 64).
        max_seq_len: Maximum sequence length clamp (default 128).

    Returns:
        ``TokenizerCheckReport`` summarizing empirical verification checks.
    """
    from transformers import AutoTokenizer  # noqa: PLC0415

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
    first_subword_mask: list[int] = []
    for wid in word_ids:
        if wid is None or wid in seen_words:
            first_subword_mask.append(IGNORE_INDEX)
        else:
            seen_words.add(wid)
            first_subword_mask.append(wid)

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

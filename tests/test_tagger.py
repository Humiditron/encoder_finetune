from collections import Counter

from gec_engine.data.tagger import (
    TAG_DELETE,
    TAG_KEEP,
    TAG_SPELL,
    TagVocabulary,
    align_sentence_pair,
)


def test_align_sentence_pair_inflect_and_protected_lock() -> None:
    aligned = align_sentence_pair(
        "In <PROTECTED>, the server run fast.",
        "In <PROTECTED>, the server runs fast.",
    )
    prot_idx = aligned.source_tokens.index("<PROTECTED>")
    assert aligned.tags[prot_idx] == TAG_KEEP
    run_idx = aligned.source_tokens.index("run")
    assert aligned.tags[run_idx].startswith("$INFLECT")


def test_align_sentence_pair_delete_and_append() -> None:
    aligned = align_sentence_pair("The the cat sat.", "The cat sat.")
    assert TAG_DELETE in aligned.tags

    aligned_ins = align_sentence_pair("Cat sat down.", "The cat sat down.")
    assert any(t.startswith("$APPEND_") for t in aligned_ins.tags)


def test_vocab_routes_oov_typo_to_spell() -> None:
    vocab = TagVocabulary.build_from_counts(Counter({"$REPLACE_the": 10}), max_size=32)
    aligned = align_sentence_pair(
        "She recieve the package.",
        "She receive the package.",
    )
    tag_ids, detect_ids = vocab.encode_aligned(aligned)
    recieve_idx = aligned.source_tokens.index("recieve")
    assert vocab.decode_id(tag_ids[recieve_idx]) == TAG_SPELL
    assert detect_ids[recieve_idx] == 1

import json
import random
from collections import Counter
from pathlib import Path

from gec_engine.config import PipelineConfig
from gec_engine.data.gemini_batch import (
    BatchPrepareOptions,
    ingest_batch_output_jsonl,
    prepare_batch_requests,
)
from gec_engine.data.structural_v1 import (
    ParsedToken,
    corrupt_comma_splice_f4,
    corrupt_long_sva_f1,
    corrupt_participle_f3,
    is_parenthetical_hard_negative,
)
from gec_engine.data.tagger import (
    PINNED_CONFUSABLE_TAGS,
    TagVocabulary,
    align_sentence_pair,
    decode_gec_tag,
    verify_round_trip_tag,
)


def test_shared_golden_tag_decode_vectors() -> None:
    fixture = Path("tests/fixtures/tag_decode_vectors.json")
    vectors = json.loads(fixture.read_text(encoding="utf-8"))
    assert len(vectors) >= 40
    for item in vectors:
        src = item["source"]
        tag = item["tag"]
        expected = item["expected"]
        assert decode_gec_tag(src, tag) == expected, f"Failed on {item}"
        assert verify_round_trip_tag(src, tag, expected)


def test_directional_inflect_fixes_v030_nns_bug() -> None:
    # v0.3.0 bug: "helps -> help" and "kinds -> kind" emitted $INFLECT_NNS.
    a1 = align_sentence_pair("The guide helps users.", "The guide help users.")
    help_idx = a1.source_tokens.index("helps")
    assert a1.tags[help_idx] in {"$INFLECT_VBP", "$INFLECT_VB"}
    assert a1.tags[help_idx] != "$INFLECT_NNS"
    assert decode_gec_tag("helps", a1.tags[help_idx]) == "help"

    a2 = align_sentence_pair("Many kinds exist.", "Many kind exist.", source_upos=["ADJ", "NOUN", "VERB", "PUNCT"])
    kind_idx = a2.source_tokens.index("kinds")
    assert a2.tags[kind_idx] == "$INFLECT_NN"
    assert decode_gec_tag("kinds", a2.tags[kind_idx]) == "kind"

    # Verb agreement: "run -> runs" must emit $INFLECT_VBZ (not $INFLECT_NNS).
    a3 = align_sentence_pair("The server run fast.", "The server runs fast.")
    run_idx = a3.source_tokens.index("run")
    assert a3.tags[run_idx] == "$INFLECT_VBZ"
    assert decode_gec_tag("run", a3.tags[run_idx]) == "runs"


def test_lowercase_replace_folding_and_pinned_confusables() -> None:
    aligned = align_sentence_pair(
        "Their going to the park.",
        "They're going to the park.",
    )
    their_idx = aligned.source_tokens.index("Their")
    # Folds to lowercase $REPLACE_they're because decode inherits Titlecase.
    assert aligned.tags[their_idx] == "$REPLACE_they're"
    assert decode_gec_tag("Their", aligned.tags[their_idx]) == "They're"

    vocab = TagVocabulary.build_from_counts(Counter(), max_size=5000)
    for tag in PINNED_CONFUSABLE_TAGS:
        assert tag in vocab


def test_structural_v1_f1_f3_f4_and_parenthetical_guard() -> None:
    # F3 with intervening adverb ("had already driven")
    f3_toks = [
        ParsedToken("She", "PRP", "she", "nsubj", 3),
        ParsedToken("had", "VBD", "have", "aux", 3, is_finite_verb=True),
        ParsedToken("already", "RB", "already", "advmod", 3),
        ParsedToken("driven", "VBN", "drive", "ROOT", 3),
        ParsedToken("across", "IN", "across", "prep", 3),
        ParsedToken("the", "DT", "the", "det", 6),
        ParsedToken("entire", "JJ", "entire", "amod", 7),
        ParsedToken("country", "NN", "country", "pobj", 4),
    ]
    res_f3 = corrupt_participle_f3(f3_toks)
    assert res_f3 is not None
    assert "drove" in res_f3.corrupted

    # F4 finite-clause guard: accepts two finite clauses, rejects parenthetical
    f4_toks = [
        ParsedToken("The", "DT", "the", "det", 1),
        ParsedToken("build", "NN", "build", "nsubj", 2),
        ParsedToken("passed", "VBD", "pass", "ROOT", 2, is_finite_verb=True),
        ParsedToken(";", ":", ";", "punct", 2),
        ParsedToken("however", "RB", "however", "advmod", 6),
        ParsedToken("tests", "NNS", "test", "nsubj", 6),
        ParsedToken("failed", "VBD", "fail", "parataxis", 2, is_finite_verb=True),
        ParsedToken("later", "RB", "later", "advmod", 6),
    ]
    res_f4 = corrupt_comma_splice_f4(f4_toks)
    assert res_f4 is not None
    assert ", however" in res_f4.corrupted

    paren_toks = [
        ParsedToken("The", "DT", "the", "det", 1),
        ParsedToken("model", "NN", "model", "nsubj", 5),
        ParsedToken(",", ",", ",", "punct", 5),
        ParsedToken("however", "RB", "however", "advmod", 5),
        ParsedToken(",", ",", ",", "punct", 5),
        ParsedToken("ran", "VBD", "run", "ROOT", 5, is_finite_verb=True),
        ParsedToken("very", "RB", "very", "advmod", 7),
        ParsedToken("well", "RB", "well", "advmod", 5),
    ]
    assert is_parenthetical_hard_negative(paren_toks)
    assert corrupt_comma_splice_f4(paren_toks) is None

    # F1 long-distance SVA (distance >= 3)
    f1_toks = [
        ParsedToken("The", "DT", "the", "det", 1),
        ParsedToken("list", "NN", "list", "nsubj", 5),
        ParsedToken("of", "IN", "of", "prep", 1),
        ParsedToken("new", "JJ", "new", "amod", 4),
        ParsedToken("items", "NNS", "item", "pobj", 2),
        ParsedToken("is", "VBZ", "be", "ROOT", 5, is_finite_verb=True),
        ParsedToken("ready", "JJ", "ready", "acomp", 5),
        ParsedToken("now", "RB", "now", "advmod", 5),
    ]
    res_f1 = corrupt_long_sva_f1(f1_toks)
    assert res_f1 is not None
    assert "are ready" in res_f1.corrupted


def test_gemini_batch_prepare_and_ingest_roundtrip(tmp_path: Path) -> None:
    sents = [
        "this is all lowercase junk that must be filtered out.",
        "THIS IS ALL CAPS JUNK THAT MUST BE FILTERED OUT.",
        'Literal \\"escaped\\" quote junk must be filtered out.',
        "The team of engineers are deploying the local engine today.",
        "Their going to review the benchmark numbers in the morning.",
    ]
    prep = prepare_batch_requests(
        sents,
        tmp_path / "batch",
        options=BatchPrepareOptions(
            stream="stream1a_distill",
            target_sentences=2,
            items_per_request=2,
            protected_rate=0.0,
        ),
    )
    assert prep.sentence_count == 2
    assert prep.request_count == 1
    first_req = json.loads(
        (tmp_path / "batch" / "stream1a_distill_requests.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )
    gen_cfg = first_req["request"]["generationConfig"]
    assert gen_cfg["thinkingConfig"]["thinkingLevel"] == "MINIMAL"
    assert gen_cfg["maxOutputTokens"] == 4096
    assert "temperature" not in gen_cfg

    # Simulate Gemini Batch output JSONL
    out_jsonl = tmp_path / "batch" / "out.jsonl"
    fake_resp = {
        "key": "stream1a_distill_000000",
        "response": {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "text": json.dumps(
                                    [
                                        "The team of engineers is deploying the local engine today.",
                                        "They're going to review the benchmark numbers in the morning.",
                                    ]
                                )
                            }
                        ]
                    }
                }
            ]
        },
    }
    out_jsonl.write_text(json.dumps(fake_resp) + "\n", encoding="utf-8")

    ing = ingest_batch_output_jsonl(
        out_jsonl,
        tmp_path / "batch" / "stream1a_distill_index.jsonl",
        output_parquet=tmp_path / "distilled.parquet",
        config=PipelineConfig(),
        stream="stream1a_distill",
    )
    assert ing.accepted_pairs == 2
    assert ing.rejected_pairs == 0
    assert (tmp_path / "distilled.parquet").is_file()

    # Deterministic RNG sanity check
    rng = random.Random(42)
    assert rng.randint(0, 1) in {0, 1}


def test_submit_gemini_batch_validates_key_file(tmp_path: Path) -> None:
    import pytest

    from gec_engine.data.gemini_batch import submit_gemini_batch

    req = tmp_path / "req.jsonl"
    req.write_text("{}\n", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="API key file not found"):
        submit_gemini_batch(req, key_file=tmp_path / "missing.key")

    empty_key = tmp_path / "empty.key"
    empty_key.write_text("   \n", encoding="utf-8")
    with pytest.raises(ValueError, match="API key file is empty"):
        submit_gemini_batch(req, key_file=empty_key)

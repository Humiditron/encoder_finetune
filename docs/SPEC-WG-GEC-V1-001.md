# Ettin-68M GEC Track A v1.0.0 — Full Upgrade, Distillation & Cross-Language Parity Specification

| Field | Value |
| :--- | :--- |
| Document ID | `SPEC-WG-GEC-V1-001` |
| Version | `1.0.0` |
| Status | `DRAFT` |
| Effective Date | `2026-12-27` |
| Audience | Designers |

## Preface

This specification defines the complete end-to-end engineering upgrade from `ettin-gec-int8` Revision `0.3.0` to Revision `1.0.0` across both repositories (`encoder_finetune` for data/training/export and `word-gremlin` for Rust host/worker decoding). It consolidates all empirically measured `v0.3.0` baseline results (including the CoNLL-2014 and `UNIT_TEST_SPELLING_GRAMMAR.md` root-cause diagnostic), specifies every required Python and Rust fix, replaces rule-only synthetic training and tail-slot vocabulary patches with a clean-room LLM-distilled + `spaCy` structural curriculum and a ground-up `tag_vocab.json` v2 rebuild, and separates guaranteed hardware/contract invariants from explicitly labeled unverified quality hypotheses.

## Revision History

| Rev | Date | Author | Summary |
| :--- | :--- | :--- | :--- |
| 1.0.0 | 2026-12-27 | Engine Team | Consolidated `SPEC-META-001` upgrade blueprint superseding `SPEC-WG-GEC-DATA-001` tail-slot shortcuts with clean `tag_vocab.json` v2, mandatory Round-Trip Decode Gate, hybrid LLM-distilled + `spaCy` Stage II/III curriculum, and Rust decoder parity requirements. |

---

## 1. Plain-Language Summary & Scope

Revision `0.3.0` proved that `jhu-clsp/ettin-encoder-68m` + 5,000-tag `GECToR` in Selective-INT8 ONNX satisfies every hardware and latency constraint (`99.94 MB` full bundle, `51.37 ms` P95 at `128 tokens` on Ryzen 5 5600G, `0 MiB` VRAM, `70.38%` zero-shot precision on CoNLL-2014). However, empirical diagnostics revealed that `v0.3.0` recall on real human errors (`10.24%` on CoNLL-2014; `2/12` on complex syntax; `5/8` on contextual confusables) is bottlenecked by three root causes: (1) a directional `$INFLECT_NNS` labeling defect in the Python aligner, (2) missing confusable tags and ~500–800 wasted duplicate capitalized slots in `tag_vocab.json`, and (3) overfitting to a simple word-level synthetic corruptor rather than real human error distributions.

This specification defines the complete `v1.0.0` remediation across Python (`encoder_finetune`) and Rust (`word-gremlin`): rebuilding `tag_vocab.json` cleanly with lowercase non-proper `$REPLACE_*` folding, enforcing a deterministic Round-Trip Decode Gate shared via golden JSON test vectors between Python and Rust, generating a 350k minimal-edit LLM-distilled corpus blended with 150k `spaCy` structural syntax pairs and 100k general typo/`<PROTECTED>` pairs, enabling latency-gated 2-pass inference in Rust, and executing one clean Stage 0–III retrain with post-quantization calibration.

---

## 2. Measured `v0.3.0` Baseline & Root-Cause Diagnostic

All figures below are empirically measured on the deployed `artifacts/release_v0.3.0/ettin_gec_int8.onnx` binary (`Ryzen 5 5600G`, `4` CPU threads, `CPUExecutionProvider`):

| Benchmark / Metric | Measured `v0.3.0` Result | Engineering Interpretation |
| :--- | :--- | :--- |
| **Bundle Disk Footprint** | `99.94 MB` (`96.39 MB` ONNX, `21` FP32 nodes) | **Solved.** `100.06 MB` under the `200 MB` hard cap; `0` non-finite outputs. |
| **5600G Latency (`32 / 64 / 128 / 256` tok P95)** | `15.99 / 28.52 / 51.37 / 100.39 ms` | **Solved.** `4.9x` under `250 ms` at `128 tokens`; `15.70 ms` P50 in Rust worker. |
| **`SPEC-WG-EVAL-001` Locked Test (`3,000` rows)** | Auto `P = 100.00% / R = 53.10%`; Suggest `P = 99.65% / R = 86.40%` (`T_cal = 2.0023`) | **Calibration Solved.** Zero clean-prose false positives on synthetic eval. |
| **CoNLL-2014 (1-pass, calibrated `T=2.0023, tau=0.40`)** | `P = 0.6826`, `R = 0.0947`, `F0.5 = 0.3044` (`284` edits) | Baseline single-pass real L2 prose recall. |
| **CoNLL-2014 (1-pass, raw `tag_logits` ungated)** | `F0.5 = 0.3055` (`285` edits) | **Exonerates `detect_proj` / `T_cal` / `tau_suggest`.** Only `1` edit differed across `1,312` sentences. |
| **CoNLL-2014 (2-pass, `max_passes = 2`)** | `P = 0.7115`, `R = 0.1024`, `F0.5 = 0.3249` (`+39` edits; peak `0.3262`) | **Proves gated 2-pass raises both P and R** (`+2.05 F0.5`). |
| **`UNIT_TEST_SPELLING_GRAMMAR.md` (Test 2 / 3 / 5)** | `5/8` confusables, `2/12` syntax/agreement, `3/4` mixed | Missed `complement`, `stationery`, `elicit` (absent from vocab) and `helps -> help` (dropped `$INFLECT_NNS`). |
| **Silent `$INFLECT_NNS` Decoder Drops** | `27` CoNLL-2014 predictions (`kinds -> kind`) + `helps -> help` | **Confirmed Aligner Defect:** `tagger.py` emitted `$INFLECT_NNS` on verbs and plural-to-singular edits. |

---

## 3. Principles, Assumptions & Non-Goals

- **Core Constraints:**
  - **Commercial Clean-Room Provenance (Track A):** Every training and calibration sentence `MUST` originate from commercially clean sources (`C4_200M`, `FineWeb-EDU`, permissive-licensed MIT/Apache/BSD GitHub commits, or legally cleared batch-distilled outputs). Non-commercial academic corpora (`NUCLE`, `W&I+LOCNESS`, `FCE`, `Lang-8`, `CoEdIT`) `MUST NOT` enter any training, validation, or calibration split.
  - **Commercial LLM Distillation Legal Gate:** Before executing batch distillation with a hosted LLM (e.g., Gemini Batch API), the operator `MUST` verify that the governing paid API / Vertex AI commercial agreement permits training a deployable downstream model on batch outputs. If restricted, the exact same batch prompt and pipeline `MUST` run against a permissive open-weights teacher (Apache-2.0 / MIT, e.g., `Qwen2.5-32B` or `Mistral`) instead.
  - **Zero Train/Serve Decoder Drift:** Every non-`$KEEP` tag emitted during dataset construction `MUST` pass a deterministic **Round-Trip Decode Gate** (`decode_gec_tag(src_tok, tag) == tgt_tok`) whose behavior is verified against shared cross-language golden test vectors in both Python (`encoder_finetune`) and Rust (`word-gremlin`).
  - **Unchanged Runtime Envelope:** `v1.0.0` `MUST` preserve the `<= 200 MB` bundle cap (target `<= 105 MB`), `0 MiB` VRAM, `21` FP32-preserved ONNX nodes, `reduce_range=True` `QUInt8`, and unmodified passthrough on all faults.
- **OUT-OF-SCOPE:**
  - **Tail-Slot Vocabulary Surgery (`4950..4999`):** Superseded in `v1.0.0` by a clean `tag_vocab.json` v2 rebuild from Stage 0 so Stage I (`5M` rows) is also purged of `$INFLECT_NNS` noise and duplicate capitalized `$REPLACE_*` slots.
  - **Dangling Modifiers & Full-Clause Rewrites:** Non-taggable structural discourse rewrites remain assigned to Tier 3 Deep Pass (LLM).
  - **32M Backbone Reduction:** Deferred until `68M` `v1.0.0` quality targets are empirically measured.

---

## 4. System / Signal / Data-Flow Architecture

```mermaid
flowchart LR
    A["Stage I: 5M C4_200M<br/>Re-aligned Locally<br/>(Directional + RT Gate)"] --> E["Clean tag_vocab.json v2<br/>5,000 Tags (Lowercase Fold<br/>+ 40 Pinned Confusables)"]
    B["Batch Teacher Distillation<br/>200k Minimal-Edit Fixes<br/>+ 150k Realistic Human Errors"] --> E
    C["spaCy Structural Corruptor<br/>150k F1-F5 Syntax & Confusables<br/>+ 40% F0_HARD_NEG"] --> E
    D["Permissive Real Typos<br/>100k GitHub/General +<br/><PROTECTED> Technical Prose"] --> E
    E --> F["Stage 0 -> I -> II -> III<br/>Colab L4 (~5.4 hr, BF16)"]
    F --> G["Phase C-E: ONNX Opset 18<br/>AVX2 Selective-INT8 (21 FP32)<br/>SPEC-WG-EVAL-002 (4k/4k)"]
    G --> H["Rust Host & wg-gec-worker.exe<br/>Shared Golden Vectors +<br/>Gated 2-Pass (< 110 ms)"]
```

---

## 5. Exact Engineering Changes Required (Python & Rust)

### 5.1 Python Repository (`encoder_finetune`) — Required Changes

#### A. Directional `$INFLECT_*` Aligner & Round-Trip Decode Gate (`src/gec_engine/data/tagger.py`)
1. **Fix `_classify_inflection_tag`:** Accept optional `spaCy` UPOS (`VERB` / `NOUN` / `ADJ`) when available, and enforce strict directional mapping:
   - Stripping `-s` / plural -> singular noun `MUST` emit `$INFLECT_NN`, never `$INFLECT_NNS`.
   - Stripping `-s` / 3sg -> base/plural verb (`helps -> help`, `runs -> run`) `MUST` emit `$INFLECT_VBP` or `$INFLECT_VB`, never `$INFLECT_NNS`.
   - Adding `-s` to a verb (`run -> runs`, `help -> helps`) `MUST` emit `$INFLECT_VBZ` when context is verbal and `$INFLECT_NNS` only when nominal.
   - Active/passive past participles (`drove -> driven`, `compile -> compiled`) `MUST` emit `$INFLECT_VBN`.
2. **Enforce Round-Trip Decode Gate:** Implement `decode_gec_tag(src_word: str, tag: str) -> str | None` mirroring Rust's `gec_text.rs::decode_gec_tag` identically (including `preserve_query_casing` and `lemminflect` lookup). Before accepting any aligned `(src_tok, tag, tgt_tok)` triple:
   - If `tag` is `$INFLECT_*` or `$TRANSFORM_CASE_*` or `$REPLACE_*`, assert `decode_gec_tag(src_tok, tag) == tgt_tok`.
   - If the assertion fails, fall back cleanly to case-folded `$REPLACE_<tgt_low>` (or `$SPELL` if OOV typo); if still unrepresentable, reject the pair at data-build time.

#### B. Clean `tag_vocab.json` v2 Builder (`src/gec_engine/data/tagger.py`)
1. **Lowercase Non-Proper `$REPLACE_*` Folding:** When `tgt` is not an explicit proper noun/acronym (i.e., `tgt` is lowercase or sentence-initial Titlecase whose lowercase form is a standard English word), emit lowercase `$REPLACE_<tgt.lower()>`. Retain exact casing only for proper nouns/acronyms (e.g., `$REPLACE_Monday`, `$REPLACE_I`, `$REPLACE_English`). This reclaims an estimated `500–800` vocabulary slots and doubles sample density per common replacement tag.
2. **Pin Confusables in `RESERVED_TAGS`:** Reserve all `35–50` bidirectional confusable `$REPLACE_<word>` tags (including `complement`/`compliment`, `stationery`/`stationary`, `elicit`/`illicit`, `ensure`/`insure`, `principal`/`principle`, `affect`/`effect`, `whether`/`weather`, `their`/`there`/`they're`, `its`/`it's`, `your`/`you're`, `lose`/`loose`, `passed`/`past`, `advice`/`advise`, `breath`/`breathe`, `cite`/`site`/`sight`) directly in `RESERVED_TAGS` before filling remaining slots up to `5,000` by frequency.

#### C. Stage I Local Re-Alignment (`src/gec_engine/data/pipeline.py`)
- Re-align the existing local `data/staged/stage1/` (`5,000,000` filtered `C4_200M` rows; zero re-download required) through the fixed directional aligner, Round-Trip Decode Gate, and `tag_vocab.json` v2 (~3–5 min locally on Ryzen 5 5600G).

#### D. Stage II (`600,000` rows) & Stage III (`120,000` rows) Hybrid Clean-Room Curriculum

| Data Stream | Role & Target Volume | Content & Hygiene Invariants |
| :--- | :--- | :--- |
| **Stream 1A: Minimal-Edit Teacher Distillation** | Stage II: `200,000` rows · Stage III: `36,000` rows | Noisy real-world English (`C4_200M` unfiltered inputs + noisy web/forum prose) corrected by batch LLM teacher under strict minimal-edit prompt ("fix only genuine spelling, grammar, punctuation, and word-choice errors with minimal edits; preserve style, meaning, and `<PROTECTED>`"). Filtered to `1–3` edits, `R_edit <= 0.25`, cosine `>= 0.50`, Round-Trip Gate `100%`. |
| **Stream 1B: Realistic Human Error Synthesis** | Stage II: `150,000` rows · Stage III: `18,000` rows | Clean `FineWeb-EDU` sentences (`8–64` words) corrupted by batch LLM teacher with `1–3` realistic L1/L2 errors (articles, prepositions, tense consistency, noun number, collocations, redundant words, natural typos). |
| **Stream 2: `spaCy` Structural Syntax (`F1–F5`)** | Stage II: `150,000` rows · Stage III: `18,000` rows | Dependency-parsed `FineWeb-EDU` shard `000`: long-distance SVA (`d_sv >= 3`), `neither...nor`/gerund SVA, active/passive participles + `0..=2` adverbs, finite-clause-guarded `; <adv>` comma splices, and `35–50` bidirectional confusables. |
| **Stream 3: General Typos & `<PROTECTED>` Prose** | Stage II: `100,000` rows · Stage III: `0` *(folded into Streams 1–2)* | Permissive-licensed (MIT/Apache-2.0/BSD) English technical typos + keyboard/phonetic `$SPELL` errors + `<PROTECTED>` code/URL/path adjacency (`15%` across all Stage II/III streams). |
| **Stream 4: Clean Hard Negatives (`F0_HARD_NEG`)** | Stage II: `0%` · Stage III: **`48,000` rows (`40%`)** | `100% $KEEP` clean sentences; `>= 50%` hard negatives matching valid parenthetical `, however,` / `, therefore,`, valid confusables (`stationary`, `compliment`, `principal`), valid long-distance SVA, singular `they/their`, and `<PROTECTED>` technical prose. |

#### E. Expanded Disjoint Calibration & Locked Test (`SPEC-WG-EVAL-002`)
- Build `8,000` rows (`4,000` `cal_val.parquet` / `4,000` `locked_test.parquet`, SHA-256 frozen) from disjoint `FineWeb-EDU` shard `001` stratified across all error streams (`Stream 1–3`) plus `F0_HARD_NEG`.
- Fit `T_cal`, `keep_bias`, `min_error_probability`, `tau_auto`, and `tau_suggest` strictly on exported `v1.0.0` Selective-INT8 ONNX logits.

---

### 5.2 Rust Application Repository (`word-gremlin`) — Required Changes

| File / Component | Required Change | Status |
| :--- | :--- | :--- |
| `crates/gremlin-app/src/proofread/gec_text.rs::decode_gec_tag` | **1. Case-Inheriting `$REPLACE_*`:** Apply `preserve_query_casing(word, target)` on all-lowercase `$REPLACE_<target>` tags; apply uppercase/mixed-case tags verbatim. | **DONE** *(verified green in `v0.3.0`)* |
| `crates/gremlin-app/src/proofread/gec_text.rs::decode_gec_tag` | **2. Directional `$INFLECT_*` Parity & Irregular Table Audit:** Verify every tag in `$INFLECT_{NN,NNS,VB,VBD,VBG,VBN,VBP,VBZ,JJ,JJR,JJS}` produces identical output to Python's `lemminflect` across regular and irregular paradigms (`drove -> driven`, `wrote -> written`, `went -> gone`, `helps -> help`, `kinds -> kind`, `run -> runs`). | **REQUIRED** |
| `tests/fixtures/tag_decode_vectors.json` *(shared)* | **3. Cross-Language Golden Vector Contract:** Export `>= 100` `(src_word, tag, expected_output)` JSON test vectors covering all 18 reserved tags + lowercase/proper `$REPLACE_*` + `$APPEND_*` + irregular `$INFLECT_*`; execute in both `pytest` (`encoder_finetune`) and `cargo test` (`word-gremlin`). | **REQUIRED** |
| `crates/gremlin-app/src/proofread/ranker.rs` & `wg-gec-worker.exe` | **4. Latency-Gated Adaptive 2-Pass:** Enable `max_passes = 2` strictly when: (a) Pass 1 predicted `>= 1` edit, (b) Pass 1 elapsed `< 110 ms`, (c) Pass 2 output does not revert to Pass 0 (`no A -> B -> A` oscillation), and (d) cumulative `R_edit <= 0.25`. | **REQUIRED** |
| `assets/ranker_models/ettin-gec-int8/` | **5. Drop-In `v1.0.0` Bundle Swap:** Replace the 4 bundle files + `SHA256SUMS.json` (`ettin_gec_int8.onnx`, `tokenizer.json`, `tag_vocab.json`, `calibration_lock.json`); zero ONNX tensor-schema or IPC-framing changes. | **AFTER TRAINING** |

---

## 6. Consolidated Parameter, Tolerance & Ratings Table (`v1.0.0`)

| Parameter (Symbol) | `v1.0.0` Nominal | Min-Max (Unit) | Basis / Risk if Exceeded |
| :--- | :---: | :---: | :--- |
| `BUNDLE_TOTAL_SIZE` (`S_bundle`) | `<= 105` | `45 to 200 MB` | Guaranteed by unchanged `Ettin-68M` + 5k-tag Selective-INT8 (`21` FP32 nodes). |
| `LATENCY_P95_128_1PASS` (`t_p95_1`) | `<= 65` | `40 to 110 ms` | Unchanged ONNX graph; measured `51.37 ms` on Ryzen 5 5600G. |
| `LATENCY_P95_128_2PASS` (`t_p95_2`) | `<= 130` | `80 to 250 ms` | Triggered only when Pass 1 makes edits and `< 110 ms`; hard deadline `250 ms`. |
| `STAGE1_ROWS` (`N_s1`) | `5,000,000` | `5,000,000 rows` | Re-aligned locally with directional `$INFLECT_*` + Round-Trip Decode Gate. |
| `STAGE2_ROWS` (`N_s2`) | `600,000` | `500,000 to 800,000 rows` | `350k` LLM-distilled + `150k` `spaCy` structural + `100k` typos/`<PROTECTED>`. |
| `STAGE3_ROWS` (`N_s3`) | `120,000` | `100,000 to 160,000 rows` | `60%` distilled/structural edits + `40%` clean hard negatives (`F0_HARD_NEG`). |
| `TAG_VOCAB_SIZE` (`V_tag`) | `5,000` | `5,000 tags` | Clean rebuild: lowercase non-proper `$REPLACE_*` folding + `35–50` pinned confusables. |
| `ROUND_TRIP_DECODE_PASS_RATE` | `1.0000` | `1.0000 (100%)` | Hard build-time gate: zero rows written if `decode_gec_tag(src, tag) != tgt`. |
| `MAX_ITER_PASSES` (`K_iter`) | `2` *(adaptive)* | `1 to 2 passes` | Pass 2 disabled on clean text or if Pass 1 `>= 110 ms`. |
| `PASS2_LATENCY_GATE_MS` (`t_gate2`) | `110` | `80 to 120 ms` | Guarantees 2-pass total stays inside `250 ms` timeout. |
| `EVAL_CAL_VAL` / `EVAL_LOCKED_TEST` | `4,000` / `4,000` | `3,000 to 5,000 rows` | Disjoint `FineWeb-EDU` shard `001` covering all streams + `F0_HARD_NEG`. |
| `TARGET_CLEAN_FP_RATE` | `<= 0.03` | `0.00 to 0.05 (rate)` | Enforced via `F0_HARD_NEG` and post-quantization `tau_auto` / `tau_suggest`. |

### Expected Quality Targets *(Explicitly Labeled Unverified Hypotheses Until Measured)*

| Evaluation Suite | `v0.3.0` Measured | `v1.0.0` Target *(Unverified Hypothesis)* | Primary Mechanism |
| :--- | :---: | :---: | :--- |
| **CoNLL-2014 Recall (2-pass INT8)** | `10.24%` | `35% to 50%+` | `350k` minimal-edit LLM-distilled pairs + directional `$INFLECT_*` + lowercase vocab compaction. |
| **CoNLL-2014 Precision (2-pass INT8)** | `71.15%` | `65% to 72%` | Maintained via `40%` `F0_HARD_NEG` + post-quantization NLL calibration. |
| **CoNLL-2014 `F0.5` (2-pass INT8)** | `0.3249` | `0.55 to 0.65+` | Grounded in published BEA-2023 / Tarnavskyi (2022) GECToR distillation gains. |
| **`UNIT_TEST` Test 2 (Confusables)** | `5 / 8` | `8 / 8` | Missing confusables pinned in `RESERVED_TAGS` + contrastive hard negatives. |
| **`UNIT_TEST` Test 3 (Syntax/Agreement)** | `2 / 12` | `>= 9 / 12` | `150k` `spaCy` `F1–F4` pairs + directional `$INFLECT_*` + Rust parity vectors. |
| **`UNIT_TEST` Test 5 (Mixed)** | `3 / 4` | `4 / 4` | Combined lexical + confusable + syntax coverage + gated 2-pass. |

---

## 7. Annotated Reference Implementation (Round-Trip Decode Gate & Batch Prompt Contract)

The Python reference below defines the mandatory build-time Round-Trip Decode Gate (`verify_round_trip_tag`) that prevents train/serve tag-decoding drift before any row is written to Parquet:

```python
from __future__ import annotations

import lemminflect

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


def preserve_query_casing(source: str, target: str) -> str:
    """Mirror Rust `gec_text::preserve_query_casing` for lowercase `$REPLACE_*` tags."""
    if not target or not target.islower():
        return target
    if source.isupper() and len(source) > 1:
        return target.upper()
    if source[:1].isupper() and source[1:].islower():
        return target[:1].upper() + target[1:]
    return target


def decode_gec_tag(source_word: str, tag: str) -> str | None:
    """Deterministic Python mirror of Rust `decode_gec_tag`."""
    if tag == "$KEEP":
        return source_word
    if tag == "$DELETE":
        return ""
    if tag.startswith("$REPLACE_"):
        raw_target = tag.removeprefix("$REPLACE_")
        return preserve_query_casing(source_word, raw_target)
    if tag == "$TRANSFORM_CASE_CAPITAL":
        return source_word[:1].upper() + source_word[1:].lower()
    if tag == "$TRANSFORM_CASE_LOWER":
        return source_word.lower()
    if tag == "$TRANSFORM_CASE_UPPER":
        return source_word.upper()
    if tag in RESERVED_INFLECT_MAP:
        upos, penn_tag = RESERVED_INFLECT_MAP[tag]
        lemmas = lemminflect.getAllLemmas(source_word.lower()).get(upos)
        if not lemmas:
            return None
        forms = lemminflect.getInflection(lemmas[0], tag=penn_tag)
        if not forms:
            return None
        return preserve_query_casing(source_word, forms[0])
    return None


def verify_round_trip_tag(source_word: str, tag: str, expected_target: str) -> bool:
    """Hard build-time invariant: reject any tag that fails exact target reconstruction."""
    if tag in {"$SPELL", "$INFLECT"} or tag.startswith("$APPEND_"):
        return True
    decoded = decode_gec_tag(source_word, tag)
    return decoded == expected_target
```

### Batch LLM Minimal-Edit Teacher Prompt Contract (Stream 1A)

```text
System: You are a strict minimal-edit English grammatical error correction annotator.
Rules:
1. Fix ONLY genuine spelling, grammar, punctuation, article, preposition, verb-form, or confusable-word errors.
2. Make the fewest possible word-level edits (1 to 3 edits max). Do NOT paraphrase, reword style, or alter meaning.
3. Preserve every `<PROTECTED>` token verbatim in its exact position.
4. If the sentence is already grammatically acceptable English, return it unchanged.
5. Output ONLY the corrected sentence with no explanation or quotes.
```

---

## 8. Operating Envelope, Failure Modes & Promotion Gates

- **Failure Modes & Safe States:** Unchanged from `SPEC-WG-GEC-IMPL-001` Section 7 (all faults, timeouts `> 250 ms`, placeholder count mismatches, or `R_edit > 0.25` return raw text unmodified).
- **Pass-2 Oscillation Guard:** If Pass 2 predicts a sentence equal to the original Pass 0 input (`proposed_2 == raw`), discard Pass 2 and emit Pass 1's output.
- **Unverified / `TBD` Disclosures:**
  - Actual `v1.0.0` CoNLL-2014 `P`/`R`/`F0.5`, `UNIT_TEST_SPELLING_GRAMMAR.md` pass counts, `ACTIVE_WORKER_RAM`, and `COLD_WORKER_SPAWN_MS` remain `TBD` until the `v1.0.0` model is trained, quantized, calibrated, and benchmarked on the physical Ryzen 5 5600G host.

---

## 9. Appendices

### Normative References
- [SPEC-WG-GEC-001.md](SPEC-WG-GEC-001.md) — System Architecture, Track A/B Licensing & Consolidated Ratings (`Rev 0.3.0`).
- [SPEC-WG-GEC-IMPL-001.md](SPEC-WG-GEC-IMPL-001.md) — Release Bundle Formats, ONNX Opset 18 Tensor Contract & Worker IPC (`Rev 0.3.0`).
- Tarnavskyi et al. (ACL 2022): *Ensembling and Knowledge Distilling of Large Sequence Taggers for Grammatical Error Correction*.
- BEA 2023: *Training for Grammatical Error Correction Without Human-Annotated Data* (`C4_200M` minimal-edit teacher rebuild).

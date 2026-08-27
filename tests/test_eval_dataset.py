"""The golden dataset: schema invariants, integrity checks and verification.

The verification functions are the reason the dataset can be called golden, so they get
the same scrutiny as production code — including the cases where they must *reject*.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from mishkat.schemas import Chunk, Language, Locator, LocatorKind, SourceKind
from mishkat_eval.dataset import (
    GoldenDataset,
    GoldenRecord,
    QuestionKind,
    check_integrity,
)
from mishkat_eval.generate import (
    Candidate,
    answer_overlap,
    keyword_coverage,
    longest_shared_run,
    parse_candidates,
    verify,
    verify_unanswerable,
)

ATTENTION = (
    "Scaled dot-product attention computes the softmax of Q times K transpose divided by "
    "the square root of d_k. Without that division the dot products grow with dimension "
    "and the softmax saturates."
)
ADAM = (
    "Adam keeps a first-moment estimate with decay beta-1 of 0.9 and a second-moment "
    "estimate with decay beta-2 of 0.999. Its default learning rate is 0.001."
)
ARABIC = (
    "تقسم خوارزمية المتوسطات-ك البيانات إلى ك عنقودا بتكرار خطوتي الإسناد وتحديث المراكز. "
    "وهي مضمونة التقارب إلى نهاية صغرى محلية لا عالمية."
)


def make_chunk(index: int, text: str, language: Language = Language.ENGLISH) -> Chunk:
    return Chunk(
        chunk_id=f"doc:{index:04d}",
        doc_id=f"doc-{index}",
        source_path=f"sample_docs/lecture{index}.md",
        title="Lecture",
        source_kind=SourceKind.MARKDOWN,
        text=text,
        normalized_text=text.lower(),
        locator=Locator(kind=LocatorKind.PAGE, number=index),
        language=language,
    )


def make_record(index: int, language: str = "en", **overrides: object) -> GoldenRecord:
    payload: dict[str, object] = {
        "question_id": f"q-{index:03d}",
        "question": f"Question number {index}?",
        "language": language,
        "kind": QuestionKind.FACTUAL,
        "gold_chunk_id": f"doc:{index:04d}",
        "gold_doc_id": f"doc-{index}",
        "gold_source_path": f"sample_docs/lecture{index}.md",
        "gold_locator": f"p. {index}",
        "gold_span": ATTENTION,
        "reference_answer": "An answer.",
        "answer_keywords": ["softmax", "attention"],
    }
    payload.update(overrides)
    return GoldenRecord.model_validate(payload)


# --------------------------------------------------------------------- schema


def test_an_answerable_record_needs_a_gold_chunk_and_span() -> None:
    with pytest.raises(ValidationError, match="needs a gold chunk"):
        make_record(1, gold_chunk_id="")
    with pytest.raises(ValidationError, match="needs a gold span"):
        make_record(1, gold_span="  ")


def test_an_unanswerable_record_must_not_have_a_gold_chunk() -> None:
    with pytest.raises(ValidationError, match="must not have a gold chunk"):
        make_record(1, kind=QuestionKind.UNANSWERABLE)

    record = GoldenRecord(
        question_id="u-001",
        question="What is the exam date?",
        language="en",
        kind=QuestionKind.UNANSWERABLE,
    )
    assert record.is_answerable is False


def test_language_must_be_ar_or_en() -> None:
    with pytest.raises(ValidationError):
        make_record(1, language="fr")


def test_dataset_counts_and_partitions() -> None:
    dataset = GoldenDataset(
        name="test",
        corpus_dir="sample_docs",
        records=[
            make_record(1, "en"),
            make_record(2, "ar"),
            GoldenRecord(
                question_id="u-001", question="?", language="en", kind=QuestionKind.UNANSWERABLE
            ),
        ],
    )
    counts = dataset.counts()
    assert counts["total"] == 3
    assert counts["answerable"] == 2
    assert counts["unanswerable"] == 1
    assert counts["ar"] == 1
    assert len(dataset.by_language("en")) == 2


def test_dataset_round_trips_through_disk(tmp_path: Path) -> None:
    dataset = GoldenDataset(
        name="test", corpus_dir="sample_docs", records=[make_record(1), make_record(2, "ar")]
    )
    path = dataset.save(tmp_path / "d.json")
    restored = GoldenDataset.load(path)
    assert restored.records[0].question == dataset.records[0].question
    assert restored.counts() == dataset.counts()


def test_loading_a_missing_dataset_explains_how_to_make_one(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="build-dataset"):
        GoldenDataset.load(tmp_path / "absent.json")


def test_arabic_survives_the_json_round_trip(tmp_path: Path) -> None:
    record = make_record(1, "ar", question="ما هي خوارزمية المتوسطات-ك؟", gold_span=ARABIC)
    dataset = GoldenDataset(name="t", corpus_dir="c", records=[record])
    path = dataset.save(tmp_path / "d.json")
    assert "المتوسطات" in path.read_text(encoding="utf-8")  # not \u-escaped
    assert GoldenDataset.load(path).records[0].question == record.question


def test_mean_ambiguity() -> None:
    dataset = GoldenDataset(
        name="t",
        corpus_dir="c",
        records=[make_record(1, gold_ambiguity=1), make_record(2, gold_ambiguity=3)],
    )
    assert dataset.mean_ambiguity == 2.0
    assert GoldenDataset(name="t", corpus_dir="c").mean_ambiguity == 0.0


# ------------------------------------------------------------------ integrity


def build_dataset(answerable: int, unanswerable: int, arabic_share: float = 0.5) -> GoldenDataset:
    records: list[GoldenRecord] = []
    arabic_count = int(answerable * arabic_share)
    for index in range(answerable):
        records.append(
            make_record(
                index + 1,
                "ar" if index < arabic_count else "en",
                question=f"Distinct question {index}?",
                gold_doc_id=f"doc-{index % 10}",
            )
        )
    for index in range(unanswerable):
        records.append(
            GoldenRecord(
                question_id=f"u-{index:03d}",
                question=f"Unanswerable {index}?",
                language="en" if index % 2 else "ar",
                kind=QuestionKind.UNANSWERABLE,
            )
        )
    return GoldenDataset(name="t", corpus_dir="c", records=records)


def test_a_conforming_dataset_has_no_problems() -> None:
    assert check_integrity(build_dataset(60, 10)) == []


def test_integrity_flags_too_few_questions() -> None:
    problems = check_integrity(build_dataset(20, 10))
    assert any("answerable questions" in problem for problem in problems)


def test_integrity_flags_too_few_unanswerables() -> None:
    problems = check_integrity(build_dataset(60, 3))
    assert any("unanswerable" in problem for problem in problems)


def test_integrity_flags_language_skew() -> None:
    problems = check_integrity(build_dataset(60, 10, arabic_share=0.9))
    assert any("roughly balanced" in problem for problem in problems)


def test_integrity_flags_duplicate_questions() -> None:
    dataset = build_dataset(60, 10)
    dataset.records[1] = dataset.records[1].model_copy(
        update={"question": dataset.records[0].question}
    )
    assert any("duplicate question text" in problem for problem in check_integrity(dataset))


def test_integrity_flags_a_narrow_document_spread() -> None:
    dataset = build_dataset(60, 10)
    dataset.records = [
        record.model_copy(update={"gold_doc_id": "doc-only"}) for record in dataset.records
    ]
    assert any("only 1 document" in problem for problem in check_integrity(dataset))


def test_integrity_flags_widespread_ambiguity() -> None:
    dataset = build_dataset(60, 10)
    dataset.records = [
        record.model_copy(update={"gold_ambiguity": 5}) if record.is_answerable else record
        for record in dataset.records
    ]
    assert any("more than two chunks" in problem for problem in check_integrity(dataset))


# ---------------------------------------------------------------- generation


def test_parse_candidates_extracts_json_from_prose() -> None:
    raw = (
        'Sure! Here you go:\n[{"question": "What is d_k?", "answer": "The key dimension.", '
        '"keywords": ["key", "dimension"], "kind": "factual"}]\nHope that helps.'
    )
    candidates = parse_candidates(raw, make_chunk(1, ATTENTION))
    assert len(candidates) == 1
    assert candidates[0].question == "What is d_k?"
    assert candidates[0].kind == "factual"


def test_parse_candidates_survives_garbage() -> None:
    chunk = make_chunk(1, ATTENTION)
    assert parse_candidates("I cannot help with that.", chunk) == []
    assert parse_candidates("[not json", chunk) == []
    assert parse_candidates('{"question": "x"}', chunk) == []


def test_parse_candidates_normalises_an_unknown_kind() -> None:
    raw = '[{"question": "q", "answer": "a", "keywords": ["k"], "kind": "philosophical"}]'
    assert parse_candidates(raw, make_chunk(1, ATTENTION))[0].kind == "factual"


def test_keyword_coverage_tolerates_arabic_affixes() -> None:
    assert keyword_coverage(["التطبيع"], "يجب تطبيع النص قبل الفهرسة") == 1.0
    assert keyword_coverage(["الفهرسة"], "يجب تطبيع النص قبل الفهرسة") == 1.0
    assert keyword_coverage(["الاستدعاء"], "يجب تطبيع النص قبل الفهرسة") == 0.0


def test_keyword_coverage_partial_and_empty() -> None:
    assert keyword_coverage(["softmax", "chloroplast"], ATTENTION) == 0.5
    assert keyword_coverage([], ATTENTION) == 0.0


def test_longest_shared_run_distinguishes_terms_from_phrases() -> None:
    """Shared terminology is fine; a lifted phrase is not."""
    terminology = "What does the discount factor gamma control?"
    lifted = "Without that division the dot products grow with dimension and the softmax saturates"
    assert longest_shared_run(terminology, ATTENTION) < 3
    assert longest_shared_run(lifted, ATTENTION) >= 6
    assert longest_shared_run("", ATTENTION) == 0


def test_answer_overlap() -> None:
    assert answer_overlap(ATTENTION, ATTENTION) == 1.0
    assert answer_overlap("chloroplast photosynthesis", ATTENTION) == 0.0
    assert answer_overlap("", ATTENTION) == 0.0


# -------------------------------------------------------------- verification


def corpus() -> list[Chunk]:
    return [
        make_chunk(1, ATTENTION),
        make_chunk(2, ADAM),
        make_chunk(3, ARABIC, Language.ARABIC),
    ]


def candidate(**overrides: object) -> Candidate:
    payload: dict[str, object] = {
        "question": "Why is the dot product scaled before the softmax?",
        "answer": "Because otherwise the dot products grow with dimension and saturate.",
        "keywords": ["dot", "products", "dimension", "saturates"],
        "kind": "conceptual",
        "chunk": make_chunk(1, ATTENTION),
    }
    payload.update(overrides)
    return Candidate(**payload)  # type: ignore[arg-type]


def test_verify_accepts_a_well_formed_candidate() -> None:
    ok, reason, ambiguity = verify(candidate(), corpus())
    assert ok is True
    assert "entailed" in reason
    assert ambiguity == 1


def test_verify_rejects_too_few_keywords() -> None:
    ok, reason, _ = verify(candidate(keywords=["dot", "products"]), corpus())
    assert ok is False
    assert "usable keywords" in reason


def test_verify_rejects_an_answer_not_in_the_span() -> None:
    """The entailment gate — the whole reason the dataset can be trusted."""
    ok, reason, _ = verify(
        candidate(keywords=["chloroplast", "photosynthesis", "stomata"]), corpus()
    )
    assert ok is False
    assert "not entailed" in reason


def test_verify_rejects_a_question_that_lifts_a_phrase() -> None:
    ok, reason, _ = verify(
        candidate(
            question=(
                "Without that division the dot products grow with dimension and the "
                "softmax saturates, correct?"
            )
        ),
        corpus(),
    )
    assert ok is False
    assert "lifts a" in reason


def test_verify_rejects_when_another_chunk_matches_better() -> None:
    """Two chunks contain the answer; the one the answer was copied from must win."""
    duplicated = [make_chunk(1, ATTENTION), make_chunk(2, ATTENTION + " Extra tail sentence.")]
    ok, reason, _ = verify(
        candidate(
            chunk=duplicated[0],
            answer=(
                "Without that division the dot products grow with dimension and the softmax "
                "saturates. Extra tail sentence."
            ),
        ),
        duplicated,
    )
    assert ok is False
    assert "matches the answer better" in reason


def test_verify_works_in_arabic() -> None:
    ok, _, _ = verify(
        candidate(
            question="ما الذي تضمنه الخوارزمية بشأن التقارب؟",
            answer="مضمونة التقارب إلى نهاية صغرى محلية لا عالمية.",
            keywords=["التقارب", "نهاية", "صغرى", "محلية"],
            chunk=make_chunk(3, ARABIC, Language.ARABIC),
        ),
        corpus(),
    )
    assert ok is True


def test_verify_unanswerable_accepts_an_off_corpus_question() -> None:
    ok, reason = verify_unanswerable("What is the exam date for this course?", corpus())
    assert ok is True
    assert "no chunk" in reason


def test_verify_unanswerable_rejects_a_question_the_corpus_answers() -> None:
    """The check that stops the refusal metric from being a free win."""
    ok, reason = verify_unanswerable(
        "What is the default learning rate decay beta-1 estimate in Adam?", corpus()
    )
    assert ok is False
    assert "overlaps" in reason


def test_verify_unanswerable_rejects_a_contentless_question() -> None:
    ok, reason = verify_unanswerable("what is it?", corpus())
    assert ok is False
    assert "no content words" in reason


# ------------------------------------------------------- supplementary passes


def test_question_counts_by_chunk_ignores_unanswerables() -> None:
    dataset = GoldenDataset(
        name="t",
        corpus_dir="c",
        records=[
            make_record(1, gold_chunk_id="doc:0001"),
            make_record(2, gold_chunk_id="doc:0001", question="Another question?"),
            make_record(3, gold_chunk_id="doc:0002", question="A third question?"),
            GoldenRecord(
                question_id="u-001", question="?", language="en", kind=QuestionKind.UNANSWERABLE
            ),
        ],
    )
    assert dataset.question_counts_by_chunk() == {"doc:0001": 2, "doc:0002": 1}


def test_merge_appends_and_renumbers_sequentially() -> None:
    base = GoldenDataset(
        name="t",
        corpus_dir="c",
        records=[
            make_record(1, question="First?"),
            GoldenRecord(
                question_id="u-001",
                question="Unanswerable?",
                language="en",
                kind=QuestionKind.UNANSWERABLE,
            ),
        ],
    )
    merged = base.merge([make_record(2, "ar", question="Second?")])

    assert [record.question_id for record in merged.records] == ["q-001", "u-001", "q-002"]
    assert merged.counts()["answerable"] == 2
    assert merged.counts()["ar"] == 1


def test_merge_drops_duplicates_on_normalised_question_text() -> None:
    """A second pass over the same corpus will legitimately re-propose old questions."""
    base = GoldenDataset(
        name="t", corpus_dir="c", records=[make_record(1, question="ما هو الطالب؟")]
    )
    merged = base.merge(
        [
            make_record(2, "ar", question="ما هو الطَّالِبُ؟"),  # same question, diacritics
            make_record(3, "ar", question="A genuinely new question?"),
        ]
    )
    assert len(merged.records) == 2
    assert merged.records[-1].question == "A genuinely new question?"


def test_merge_of_nothing_is_a_no_op() -> None:
    base = GoldenDataset(name="t", corpus_dir="c", records=[make_record(1)])
    assert base.merge([]).counts() == base.counts()


def test_merge_preserves_the_original_records() -> None:
    base = GoldenDataset(name="t", corpus_dir="c", records=[make_record(1, question="Keep me?")])
    merged = base.merge([make_record(2, question="And me?")])
    assert merged.records[0].question == "Keep me?"
    assert merged.records[0].gold_span == base.records[0].gold_span

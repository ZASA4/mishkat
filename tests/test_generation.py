"""Generation: prompts, citation resolution, refusal and the answer engine.

The engine tests run against the deterministic `EchoProvider` and the hashing embedder,
so they assert on the parts Mishkat owns — language pinning, marker parsing, span
resolution, refusal — rather than on what a 7B model happens to say today.
"""

from __future__ import annotations

import pytest

from mishkat.config import Settings
from mishkat.generation.answer import (
    AnswerEngine,
    foreign_script_ratio,
    has_script_contamination,
    looks_like_refusal,
)
from mishkat.generation.citations import (
    ATTRIBUTION_THRESHOLD,
    attribute_uncited,
    build_citations,
    cited_numbers,
    claim_before,
    find_markers,
    renumber_to_used,
    resolve_span,
    strip_markers,
)
from mishkat.generation.prompts import (
    REFUSAL_AR,
    REFUSAL_EN,
    build_messages,
    detect_question_language,
    format_passage,
    refusal_text,
    select_passages,
)
from mishkat.index.embeddings import HashingEmbedder
from mishkat.llm.echo import EchoProvider
from mishkat.retrieval.hybrid import HybridRetriever, RetrievalMode
from mishkat.schemas import (
    Chunk,
    Language,
    Locator,
    LocatorKind,
    RetrievedChunk,
    ScoreBreakdown,
    SourceKind,
)

ATTENTION_TEXT = (
    "Scaled dot-product attention computes the softmax of Q times K transpose divided "
    "by the square root of d_k. Without that division the dot products grow with "
    "dimension and the softmax saturates. Multi-head attention runs eight heads in "
    "parallel over sixty-four dimensions each."
)
ADAM_TEXT = (
    "Adam keeps a first-moment estimate with decay beta-1 of 0.9. Its default learning "
    "rate is 0.001. Epsilon is 1e-8 for numerical stability."
)


def make_hit(
    number: int,
    text: str,
    *,
    title: str = "Transformers",
    language: Language = Language.ENGLISH,
    char_start: int = 100,
) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id=f"doc:{number:04d}",
        doc_id="doc",
        source_path="sample_docs/lecture.md",
        title=title,
        source_kind=SourceKind.MARKDOWN,
        text=text,
        normalized_text=text.lower(),
        locator=Locator(kind=LocatorKind.PAGE, number=number),
        heading_path=["Attention"],
        language=language,
        char_start=char_start,
        char_end=char_start + len(text),
    )
    return RetrievedChunk(chunk=chunk, rank=number, scores=ScoreBreakdown(rerank=1.0 / number))


# ------------------------------------------------------------------------ prompts


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("What is self-attention?", Language.ENGLISH),
        ("ما هو الانتباه الذاتي؟", Language.ARABIC),
        ("ما هو self-attention؟", Language.ARABIC),
        ("", Language.ENGLISH),
    ],
)
def test_detect_question_language(question: str, expected: Language) -> None:
    assert detect_question_language(question) == expected


def test_refusal_text_matches_the_language() -> None:
    assert refusal_text(Language.ARABIC) == REFUSAL_AR
    assert refusal_text(Language.ENGLISH) == REFUSAL_EN


def test_english_prompt_pins_english_and_supplies_the_refusal_sentence() -> None:
    messages, _ = build_messages("What is attention?", [make_hit(1, ATTENTION_TEXT)])
    system = messages[0].content
    assert "Answer in ENGLISH" in system
    assert REFUSAL_EN in system
    assert "FORMAT EXAMPLE" in system


def test_arabic_prompt_is_written_in_arabic() -> None:
    """A 7B model asked in Arabic under an English system prompt drifts language."""
    messages, _ = build_messages("ما هو الانتباه؟", [make_hit(1, ATTENTION_TEXT)])
    system = messages[0].content
    assert "أجب باللغة العربية" in system
    assert REFUSAL_AR in system
    assert "السؤال:" in messages[1].content


def test_prompt_forbids_other_writing_systems() -> None:
    english, _ = build_messages("What is attention?", [make_hit(1, ATTENTION_TEXT)])
    arabic, _ = build_messages("ما هو الانتباه؟", [make_hit(1, ATTENTION_TEXT)])
    assert "Cyrillic" in english[0].content
    assert "السيريلية" in arabic[0].content


def test_passages_are_numbered_from_one_with_their_source() -> None:
    hits = [make_hit(1, ATTENTION_TEXT), make_hit(2, ADAM_TEXT)]
    _, passages = build_messages("What is attention?", hits)
    assert len(passages) == 2
    rendered = format_passage(1, hits[0], language=Language.ENGLISH)
    assert rendered.startswith("[1] Transformers — p. 1")
    assert "Attention" in rendered


def test_arabic_passages_use_arabic_locator_labels() -> None:
    rendered = format_passage(1, make_hit(3, ATTENTION_TEXT), language=Language.ARABIC)
    assert "ص 3" in rendered


def test_select_passages_respects_the_token_budget() -> None:
    hits = [make_hit(index, ATTENTION_TEXT * 3) for index in range(1, 9)]
    selected = select_passages(hits, language=Language.ENGLISH, token_budget=300)
    assert 0 < len(selected) < len(hits)


def test_select_passages_always_keeps_at_least_one() -> None:
    """Even a passage larger than the whole budget beats sending no context at all."""
    huge = [make_hit(1, ATTENTION_TEXT * 50)]
    assert len(select_passages(huge, language=Language.ENGLISH, token_budget=10)) == 1


def test_prompt_with_no_hits_says_so_explicitly() -> None:
    messages, passages = build_messages("What is attention?", [])
    assert passages == []
    assert "(none)" in messages[1].content


# ---------------------------------------------------------------------- markers


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Claim. [1]", [1]),
        ("Claim. [1][3]", [1, 3]),
        ("Claim. [1, 3]", [1, 3]),
        ("Claim. [1، 3]", [1, 3]),
        ("ادّعاء. [٢]", [2]),
        ("No markers here.", []),
        ("Claim [2] and again [2].", [2]),
    ],
)
def test_find_markers_handles_every_shape_models_emit(text: str, expected: list[int]) -> None:
    assert cited_numbers(text) == expected


def test_markers_record_their_position() -> None:
    markers = find_markers("First claim. [1] Second claim. [2]")
    assert [m.number for m in markers] == [1, 2]
    assert markers[0].start < markers[1].start


def test_claim_before_returns_the_sentence_the_marker_follows() -> None:
    text = "Attention scales by root d_k. [1] Adam defaults to 0.001. [2]"
    markers = find_markers(text)
    assert "root d_k" in claim_before(text, markers[0].start)
    assert "0.001" in claim_before(text, markers[1].start)


def test_claim_before_at_the_start_of_a_text() -> None:
    assert claim_before("[1] leading marker", 0) == ""


def test_strip_markers() -> None:
    assert strip_markers("Claim one. [1] Claim two. [2][3]") == "Claim one. Claim two."


# ------------------------------------------------------------------ span resolution


def test_resolve_span_picks_the_supporting_sentence() -> None:
    chunk = make_hit(1, ATTENTION_TEXT).chunk
    quote, start, end = resolve_span(chunk, "The dot products grow with dimension and saturate.")
    assert "grow with dimension" in quote
    assert chunk.char_start <= start < end <= chunk.char_end


def test_resolved_span_offsets_slice_the_chunk_back() -> None:
    chunk = make_hit(1, ATTENTION_TEXT).chunk
    quote, start, end = resolve_span(chunk, "eight heads in parallel")
    local_start = start - chunk.char_start
    local_end = end - chunk.char_start
    assert chunk.text[local_start:local_end].strip() == quote


def test_resolve_span_falls_back_to_the_whole_chunk() -> None:
    chunk = make_hit(1, ATTENTION_TEXT).chunk
    quote, start, end = resolve_span(chunk, "completely unrelated botany terminology")
    assert quote == chunk.text
    assert (start, end) == (chunk.char_start, chunk.char_end)


def test_resolve_span_works_in_arabic() -> None:
    text = (
        "الانتباه الذاتي يربط كل رمز بكل رمز آخر. القسمة على جذر بعد المفتاح تمنع تشبع "
        "دالة سوفت-ماكس. الرؤوس المتعددة ثمانية في النموذج الأساس."
    )
    chunk = make_hit(1, text, language=Language.ARABIC).chunk
    quote, _, _ = resolve_span(chunk, "لماذا القسمة على جذر بعد المفتاح؟")
    assert "جذر بعد المفتاح" in quote


# --------------------------------------------------------------------- citations


def test_build_citations_maps_markers_to_the_supplied_passages() -> None:
    hits = [make_hit(1, ATTENTION_TEXT), make_hit(2, ADAM_TEXT)]
    citations = build_citations("Attention scales by root d_k. [1] Adam uses 0.001. [2]", hits)
    assert [c.marker for c in citations] == [1, 2]
    assert citations[0].chunk_id == "doc:0001"
    assert citations[1].chunk_id == "doc:0002"
    assert all(c.derived is False for c in citations)


def test_build_citations_drops_out_of_range_markers() -> None:
    """A model that invents [7] when three passages were supplied must not crash it."""
    citations = build_citations("Claim. [7]", [make_hit(1, ATTENTION_TEXT)])
    assert citations == []


def test_build_citations_deduplicates_repeated_markers() -> None:
    hits = [make_hit(1, ATTENTION_TEXT)]
    citations = build_citations("One. [1] Two. [1] Three. [1]", hits)
    assert len(citations) == 1


def test_renumber_to_used_makes_markers_contiguous() -> None:
    hits = [make_hit(index, ATTENTION_TEXT) for index in range(1, 6)]
    answer = "First claim. [2] Second claim. [5]"
    citations = build_citations(answer, hits)
    text, renumbered = renumber_to_used(answer, citations)
    assert "[1]" in text and "[2]" in text
    assert "[5]" not in text
    assert [c.marker for c in renumbered] == [1, 2]
    assert renumbered[0].chunk_id == "doc:0002"


def test_renumber_is_a_no_op_without_citations() -> None:
    assert renumber_to_used("no markers", []) == ("no markers", [])


# ------------------------------------------------------------------- attribution


def test_attribute_uncited_recovers_markers_by_span_matching() -> None:
    hits = [make_hit(1, ATTENTION_TEXT), make_hit(2, ADAM_TEXT)]
    answer = "The default learning rate is 0.001 and epsilon is 1e-8 for numerical stability."
    marked, citations = attribute_uncited(answer, hits)
    assert "[2]" in marked
    assert len(citations) == 1
    assert citations[0].derived is True
    assert citations[0].chunk_id == "doc:0002"


def test_attribute_uncited_leaves_unsupported_sentences_alone() -> None:
    hits = [make_hit(1, ATTENTION_TEXT)]
    marked, citations = attribute_uncited("Photosynthesis happens in chloroplasts.", hits)
    assert marked == "Photosynthesis happens in chloroplasts."
    assert citations == []


def test_attribute_uncited_works_in_arabic() -> None:
    text = "القسمة على الجذر التربيعي لبعد المفتاح تمنع تشبع دالة سوفت-ماكس وتلاشي التدرج."
    hits = [make_hit(1, text, language=Language.ARABIC)]
    marked, citations = attribute_uncited(
        "القسمة على الجذر التربيعي لبعد المفتاح تمنع تشبع دالة سوفت-ماكس.", hits
    )
    assert "[1]" in marked
    assert citations[0].derived is True


def test_attribute_uncited_handles_no_passages() -> None:
    assert attribute_uncited("anything", []) == ("anything", [])


def test_attribution_threshold_is_documented_and_sane() -> None:
    assert 0.3 < ATTRIBUTION_THRESHOLD < 0.6


# -------------------------------------------------------------- refusal & scripts


def test_looks_like_refusal_in_both_languages() -> None:
    assert looks_like_refusal(REFUSAL_EN, Language.ENGLISH)
    assert looks_like_refusal(REFUSAL_AR, Language.ARABIC)
    assert not looks_like_refusal("Attention scales by root d_k.", Language.ENGLISH)
    assert not looks_like_refusal("", Language.ENGLISH)


def test_refusal_detection_survives_arabic_orthography() -> None:
    """Normalisation means a stray diacritic cannot hide a refusal from the metric."""
    decorated = "لا تحتوي المَوادّ الدراسية المتاحة على معلومات كافية للإجابة عن هذا السؤال."
    assert looks_like_refusal(decorated, Language.ARABIC)


def test_refusal_detection_ignores_markers() -> None:
    assert looks_like_refusal(f"{REFUSAL_EN} [1]", Language.ENGLISH)


@pytest.mark.parametrize(
    ("text", "contaminated"),
    [
        ("A perfectly normal English answer.", False),
        ("إجابة عربية سليمة تمامًا.", False),
        ("The answer is 我们对键向量进行缩放 which means scaling.", True),
        ("قص التدرّج للградIENTS عند 1.0", True),
        ("", False),
    ],
)
def test_script_contamination_detection(text: str, contaminated: bool) -> None:
    assert has_script_contamination(text) is contaminated


def test_foreign_script_ratio_is_a_fraction() -> None:
    assert foreign_script_ratio("абвг") == 1.0
    assert foreign_script_ratio("abcd") == 0.0


# ------------------------------------------------------------------ answer engine


@pytest.fixture
def engine(indexed: Settings) -> AnswerEngine:
    retriever = HybridRetriever(indexed, embedder=HashingEmbedder())
    return AnswerEngine(indexed, retriever=retriever, llm=EchoProvider(indexed))


async def test_engine_answers_with_a_resolving_citation(engine: AnswerEngine) -> None:
    answer = await engine.answer("what are the beta values in Adam", mode=RetrievalMode.HYBRID)
    assert answer.refused is False
    assert answer.citations
    citation = answer.citations[0]
    assert citation.marker == 1
    assert citation.quote
    assert citation.char_end > citation.char_start
    assert citation.source_path.endswith(".md")


async def test_engine_answers_in_arabic(engine: AnswerEngine) -> None:
    answer = await engine.answer("ما هي خوارزمية المتوسطات-ك؟", mode=RetrievalMode.HYBRID)
    assert answer.language is Language.ARABIC
    assert answer.refused is False
    assert answer.citations


async def test_engine_refuses_an_unanswerable_question(engine: AnswerEngine) -> None:
    answer = await engine.answer("what is the atomic mass of ununoctium", mode=RetrievalMode.HYBRID)
    assert answer.refused is True
    assert answer.text == REFUSAL_EN
    assert answer.citations == []


async def test_engine_refuses_in_arabic(engine: AnswerEngine) -> None:
    answer = await engine.answer("من فاز بكأس العالم عام 1998؟", mode=RetrievalMode.HYBRID)
    assert answer.refused is True
    assert answer.text == REFUSAL_AR


async def test_engine_reports_usage(engine: AnswerEngine) -> None:
    answer = await engine.answer("what is Adam", mode=RetrievalMode.HYBRID)
    assert answer.usage.completion_tokens > 0
    assert answer.usage.generation_ms > 0


async def test_engine_stream_emits_events_in_the_documented_order(
    engine: AnswerEngine,
) -> None:
    kinds = [event.kind async for event in engine.stream("what is Adam", mode=RetrievalMode.HYBRID)]
    assert kinds[0] == "sources"
    assert "token" in kinds
    assert kinds[-1] == "done"


async def test_engine_stream_text_matches_the_final_answer(engine: AnswerEngine) -> None:
    streamed: list[str] = []
    final = ""
    async for event in engine.stream("what is Adam", mode=RetrievalMode.HYBRID):
        if event.kind == "token":
            streamed.append(event.text)
        elif event.kind == "done":
            final = event.text
    assert strip_markers("".join(streamed)) in strip_markers(final) or strip_markers(
        final
    ) in strip_markers("".join(streamed))


async def test_engine_stream_refusal_path(engine: AnswerEngine) -> None:
    events = [
        event
        async for event in engine.stream("atomic mass of ununoctium", mode=RetrievalMode.HYBRID)
    ]
    assert events[-1].kind == "done"
    assert events[-1].refused is True


async def test_engine_keeps_the_retrieved_passages_for_inspection(
    engine: AnswerEngine,
) -> None:
    answer = await engine.answer("what is Adam", mode=RetrievalMode.HYBRID)
    assert answer.retrieved
    assert answer.retrieved[0].rank == 1

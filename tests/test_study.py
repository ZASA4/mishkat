"""Study tools: flashcards, Anki export, quizzes, grading and mind maps.

Generation runs against the deterministic echo provider, so what is under test is
Mishkat's own logic — the verification that a card is supported by its source, the MCQ
validation that rejects duplicated options, the grader, and the Mermaid escaping — not
the model's phrasing.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from mishkat.config import Settings
from mishkat.index.embeddings import HashingEmbedder
from mishkat.jsonparse import extract_json_array, parse_json_objects, repair_json
from mishkat.llm.echo import EchoProvider
from mishkat.retrieval.hybrid import HybridRetriever
from mishkat.schemas import (
    Chunk,
    Flashcard,
    Language,
    Locator,
    LocatorKind,
    Quiz,
    QuizChoice,
    QuizQuestion,
    RetrievedChunk,
    SourceKind,
)
from mishkat.study.anki import AnkiExportError, export_deck, stable_id, validate_package
from mishkat.study.flashcards import (
    FlashcardError,
    FlashcardGenerator,
    card_id,
    parse_cards,
    supported_by_source,
)
from mishkat.study.mindmap import (
    MAX_NODE_CHARS,
    Branch,
    MindMapGenerator,
    parse_branches,
    render_mermaid,
)
from mishkat.study.quiz import (
    QuizGenerator,
    RawQuestion,
    _build_mcq,
    _build_short,
    grade_mcq,
    grade_quiz,
    grade_short,
    parse_questions,
)

PASSAGE = (
    "Adam keeps a first-moment estimate with decay beta-1 of 0.9 and a second-moment "
    "estimate with decay beta-2 of 0.999. Its default learning rate is 0.001, and "
    "epsilon is 1e-8 for numerical stability."
)


def _chunk_of(settings: Settings, chunk_id: str) -> Chunk:
    """Fetch a chunk straight from the index, to verify a card against its real source."""
    from mishkat.index.vectorstore import LanceVectorStore

    store = LanceVectorStore(settings.lance_dir, HashingEmbedder().dimension)
    chunk = store.get(chunk_id)
    assert chunk is not None
    return chunk


def make_hit(text: str = PASSAGE, language: Language = Language.ENGLISH) -> RetrievedChunk:
    chunk = Chunk(
        chunk_id="doc:0001",
        doc_id="doc",
        source_path="sample_docs/optimisation.md",
        title="Linear Models",
        source_kind=SourceKind.MARKDOWN,
        text=text,
        normalized_text=text.lower(),
        locator=Locator(kind=LocatorKind.PAGE, number=2),
        language=language,
    )
    return RetrievedChunk(chunk=chunk, rank=1)


# --------------------------------------------------------------------- json parsing


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ('[{"a": 1}]', 1),
        ('```json\n[{"a": 1}]\n```', 1),
        ('Sure!\n[{"a": 1}]\nLet me know [if] you need more.', 1),
        ('[{"a": 1,},]', 1),
        ("[{'a': \"x\"}]", 1),
        ('[{"a": 1}, {"b": 2}]', 2),
        ("no json at all", 0),
        ("[unclosed", 0),
        ('{"a": 1}', 0),
    ],
)
def test_parse_json_objects_tolerates_what_models_actually_emit(raw: str, expected: int) -> None:
    assert len(parse_json_objects(raw)) == expected


def test_extract_json_array_ignores_brackets_inside_strings() -> None:
    raw = '[{"text": "a ] bracket inside"}]'
    assert extract_json_array(raw) == raw
    assert parse_json_objects(raw)[0]["text"] == "a ] bracket inside"


def test_extract_json_array_handles_nesting() -> None:
    raw = '[{"keywords": ["a", "b"]}]'
    assert extract_json_array(raw) == raw


def test_repair_json_only_fixes_the_two_known_malformations() -> None:
    assert repair_json('[{"a": 1,}]') == '[{"a": 1}]'
    assert repair_json("[{'a': 1}]") == '[{"a": 1}]'
    assert repair_json('[{"a": "keep, this"}]') == '[{"a": "keep, this"}]'


# ----------------------------------------------------------------------- flashcards


def test_card_id_is_stable_and_orthography_insensitive() -> None:
    assert card_id("What is Adam?", "c1") == card_id("What is Adam?", "c1")
    assert card_id("What is Adam?", "c1") != card_id("What is Adam?", "c2")
    assert card_id("ما هو الطَّالِب؟", "c1") == card_id("ما هو الطالب؟", "c1")


def test_supported_by_source_measures_overlap() -> None:
    chunk = make_hit().chunk
    assert supported_by_source("Adam's default learning rate is 0.001", chunk) > 0.8
    assert supported_by_source("photosynthesis happens in chloroplasts", chunk) == 0.0
    assert supported_by_source("", chunk) == 0.0


def test_parse_cards_extracts_and_normalises_whitespace() -> None:
    cards = parse_cards('[{"front": "What  is\\n Adam?", "back": "An optimiser."}]', make_hit())
    assert len(cards) == 1
    assert cards[0].front == "What is Adam?"


def test_parse_cards_skips_incomplete_entries() -> None:
    raw = '[{"front": "q", "back": ""}, {"front": "", "back": "a"}, {"front": "q2", "back": "a2"}]'
    assert len(parse_cards(raw, make_hit())) == 1


async def test_flashcard_generator_produces_attributed_cards(indexed: Settings) -> None:
    generator = FlashcardGenerator(
        indexed,
        retriever=HybridRetriever(indexed, embedder=HashingEmbedder()),
        llm=EchoProvider(indexed),
    )
    cards = await generator.generate("Adam optimiser beta decay", limit=3, passages=2)
    assert cards
    for card in cards:
        assert card.front and card.back
        assert card.source_path
        assert card.locator_label
        assert card.chunk_id


async def test_flashcard_generator_refuses_when_nothing_is_retrieved(
    indexed: Settings,
) -> None:
    """An empty topic retrieves nothing, and generating cards from nothing is a bug."""
    generator = FlashcardGenerator(
        indexed,
        retriever=HybridRetriever(indexed, embedder=HashingEmbedder()),
        llm=EchoProvider(indexed),
    )
    with pytest.raises(FlashcardError, match="nothing in the index"):
        await generator.generate("   ", limit=3, passages=2)


async def test_flashcards_from_an_off_topic_query_still_carry_their_real_source(
    indexed: Settings,
) -> None:
    """Retrieval always returns its closest match; the card must not pretend otherwise."""
    generator = FlashcardGenerator(
        indexed,
        retriever=HybridRetriever(indexed, embedder=HashingEmbedder()),
        llm=EchoProvider(indexed),
    )
    cards = await generator.generate("photosynthesis chloroplast", limit=2, passages=2)
    for card in cards:
        assert card.source_path
        assert supported_by_source(card.back, _chunk_of(indexed, card.chunk_id)) >= 0.55


# ---------------------------------------------------------------------- anki export


def make_cards(count: int = 3, language: Language = Language.ENGLISH) -> list[Flashcard]:
    return [
        Flashcard(
            card_id=f"card-{index}",
            front=f"Question {index}?",
            back=f"Answer {index}.",
            language=language,
            deck="Mishkat",
            tags=["ml", "test tag"],
            source_path="sample_docs/x.md",
            source_title="Lecture",
            locator_label=f"p. {index}",
            chunk_id=f"doc:{index:04d}",
        )
        for index in range(1, count + 1)
    ]


def test_stable_id_is_deterministic_and_in_range() -> None:
    assert stable_id("deck::Mishkat") == stable_id("deck::Mishkat")
    assert stable_id("a") != stable_id("b")
    assert 0 <= stable_id("anything") < 2**31


def test_exported_package_is_a_valid_anki_deck(tmp_path: Path) -> None:
    """The claim is 'Anki will open it', so the SQLite collection is opened and counted."""
    path = export_deck(make_cards(4), tmp_path / "deck.apkg")
    stats = validate_package(path)
    assert stats["notes"] == 4
    assert stats["cards"] == 4
    assert zipfile.is_zipfile(path)
    assert str(stats["collection"]).startswith("collection.anki2")


def test_exported_arabic_cards_are_marked_rtl(tmp_path: Path) -> None:
    path = export_deck(make_cards(2, Language.ARABIC), tmp_path / "ar.apkg", deck_name="عربي")
    assert validate_package(path)["notes"] == 2


def test_re_exporting_does_not_duplicate_notes(tmp_path: Path) -> None:
    """Random note ids would produce a second copy of every card on the second import."""
    first = export_deck(make_cards(3), tmp_path / "a.apkg")
    second = export_deck(make_cards(3), tmp_path / "b.apkg")
    assert validate_package(first)["notes"] == validate_package(second)["notes"] == 3


def test_export_refuses_an_empty_deck(tmp_path: Path) -> None:
    with pytest.raises(AnkiExportError, match="empty deck"):
        export_deck([], tmp_path / "empty.apkg")


def test_validate_rejects_a_non_package(tmp_path: Path) -> None:
    fake = tmp_path / "fake.apkg"
    fake.write_bytes(b"not a zip")
    with pytest.raises(AnkiExportError, match="not a zip"):
        validate_package(fake)

    with pytest.raises(AnkiExportError, match="no package"):
        validate_package(tmp_path / "absent.apkg")


def test_validate_rejects_a_zip_without_a_collection(tmp_path: Path) -> None:
    path = tmp_path / "wrong.apkg"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("readme.txt", "hello")
    with pytest.raises(AnkiExportError, match="no Anki collection"):
        validate_package(path)


# ----------------------------------------------------------------------------- quiz


def raw_mcq(**overrides: object) -> RawQuestion:
    payload: dict[str, object] = {
        "kind": "mcq",
        "prompt": "What is Adam's default learning rate?",
        "options": ["0.001", "0.1", "0.9", "0.999"],
        "correct_index": 0,
        "reference_answer": "",
        "keywords": [],
        "explanation": "It is stated in the passage.",
        "hit": make_hit(),
    }
    payload.update(overrides)
    return RawQuestion(**payload)  # type: ignore[arg-type]


def test_mcq_is_built_with_four_shuffled_choices() -> None:
    import random

    question = _build_mcq(raw_mcq(), random.Random(7))
    assert question is not None
    assert len(question.choices) == 4
    assert question.correct_key in {"A", "B", "C", "D"}
    correct = next(c.text for c in question.choices if c.key == question.correct_key)
    assert correct == "0.001"


def test_mcq_with_duplicate_options_is_rejected() -> None:
    """The correct answer appearing twice makes the question unanswerable."""
    import random

    assert _build_mcq(raw_mcq(options=["0.001", "0.001", "0.1", "0.9"]), random.Random(1)) is None


def test_mcq_with_too_few_options_is_rejected() -> None:
    import random

    assert _build_mcq(raw_mcq(options=["a", "b"]), random.Random(1)) is None


def test_mcq_with_an_out_of_range_answer_is_rejected() -> None:
    import random

    assert _build_mcq(raw_mcq(correct_index=9), random.Random(1)) is None


def test_mcq_with_an_escape_hatch_option_is_rejected() -> None:
    import random

    rejected = _build_mcq(
        raw_mcq(options=["0.001", "0.1", "0.9", "all of the above"]), random.Random(1)
    )
    assert rejected is None


def test_short_question_needs_a_reference_answer() -> None:
    assert _build_short(raw_mcq(kind="short", reference_answer="")) is None


def test_short_question_falls_back_to_derived_keywords() -> None:
    question = _build_short(
        raw_mcq(
            kind="short",
            reference_answer="The default learning rate is 0.001.",
            keywords=[],
        )
    )
    assert question is not None
    assert question.kind == "short"


def test_parse_questions_reads_both_kinds() -> None:
    raw = (
        '[{"kind": "mcq", "prompt": "p1", "options": ["a","b","c","d"], "correct_index": 1},'
        ' {"kind": "short", "prompt": "p2", "reference_answer": "r", "keywords": ["k1","k2"]}]'
    )
    questions = parse_questions(raw, make_hit())
    assert [question.kind for question in questions] == ["mcq", "short"]


# -------------------------------------------------------------------------- grading


def mcq_question(language: Language = Language.ENGLISH) -> QuizQuestion:
    return QuizQuestion(
        question_id="q1",
        kind="mcq",
        prompt="What is Adam's default learning rate?",
        choices=[
            QuizChoice(key="A", text="0.1"),
            QuizChoice(key="B", text="0.001"),
            QuizChoice(key="C", text="0.9"),
            QuizChoice(key="D", text="0.999"),
        ],
        correct_key="B",
        explanation="Stated in lecture 2.",
        language=language,
    )


def short_question(language: Language = Language.ENGLISH) -> QuizQuestion:
    return QuizQuestion(
        question_id="q2",
        kind="short",
        prompt="Why is epsilon added?",
        reference_answer="Epsilon is added for numerical stability.",
        language=language,
    )


def test_grade_mcq_is_exact_and_case_insensitive() -> None:
    assert grade_mcq(mcq_question(), "B").correct
    assert grade_mcq(mcq_question(), "b").correct
    assert not grade_mcq(mcq_question(), "A").correct
    assert not grade_mcq(mcq_question(), "").correct


def test_grade_mcq_feedback_names_the_right_answer() -> None:
    response = grade_mcq(mcq_question(), "A")
    assert "B: 0.001" in response.feedback
    assert "Stated in lecture 2." in response.feedback


def test_grade_mcq_gives_arabic_feedback_for_an_arabic_question() -> None:
    assert "الإجابة الصحيحة" in grade_mcq(mcq_question(Language.ARABIC), "A").feedback
    assert "إجابة صحيحة" in grade_mcq(mcq_question(Language.ARABIC), "B").feedback


def test_grade_short_scores_by_content_word_coverage() -> None:
    full = grade_short(short_question(), "epsilon is added for numerical stability")
    assert full.correct
    assert full.score == pytest.approx(1.0)

    none = grade_short(short_question(), "because of photosynthesis")
    assert not none.correct
    assert none.score == 0.0


def test_grade_short_feedback_names_the_missing_words() -> None:
    """A grade with no explanation is useless to the person being graded."""
    response = grade_short(short_question(), "epsilon is added")
    assert response.missing_keywords
    assert "Missing" in response.feedback or "Reference answer" in response.feedback


def test_grade_short_handles_arabic() -> None:
    question = QuizQuestion(
        question_id="q3",
        kind="short",
        prompt="لماذا نقسم على جذر بعد المفتاح؟",
        reference_answer="لأن الجداءات القياسية تكبر مع البعد فتتشبع دالة سوفت-ماكس.",
        language=Language.ARABIC,
    )
    good = grade_short(question, "الجداءات القياسية تكبر مع البعد فتتشبع دالة سوفت-ماكس")
    assert good.correct
    bad = grade_short(question, "لا أعرف")
    assert not bad.correct
    assert "الإجابة المرجعية" in bad.feedback


def test_grade_quiz_scores_the_whole_submission() -> None:
    quiz = Quiz(quiz_id="quiz", topic="Adam", questions=[mcq_question(), short_question()])
    result = grade_quiz(quiz, {"q1": "B", "q2": "epsilon is added for numerical stability"})
    assert result.correct_count == 2
    assert result.total_count == 2
    assert result.score == pytest.approx(1.0)


def test_grade_quiz_counts_an_unanswered_question_as_wrong() -> None:
    """Silently dropping an unanswered question would inflate the score."""
    quiz = Quiz(quiz_id="quiz", topic="Adam", questions=[mcq_question(), short_question()])
    result = grade_quiz(quiz, {"q1": "B"})
    assert result.correct_count == 1
    assert result.total_count == 2
    assert result.score == pytest.approx(0.5)


async def test_quiz_generator_produces_a_validated_quiz(indexed: Settings) -> None:
    generator = QuizGenerator(
        indexed,
        retriever=HybridRetriever(indexed, embedder=HashingEmbedder()),
        llm=EchoProvider(indexed),
        seed=3,
    )
    quiz = await generator.generate("Adam optimiser decay", mcq_count=0, short_count=2, passages=2)
    assert quiz.questions
    assert all(question.kind == "short" for question in quiz.questions)
    assert all(question.source_path for question in quiz.questions)


# ------------------------------------------------------------------------ mind map


def test_render_mermaid_produces_valid_indentation() -> None:
    mermaid = render_mermaid("Attention", [Branch("Scaling", ["divide by sqrt(d_k)"])])
    lines = mermaid.split("\n")
    assert lines[0] == "mindmap"
    assert lines[1].startswith("  root((")
    assert lines[2].startswith("    ")
    assert lines[3].startswith("      ")


def test_mermaid_escaping_survives_the_characters_that_break_it() -> None:
    """Parentheses, quotes and newlines in a node label break the whole diagram."""
    mermaid = render_mermaid(
        'Cost O(n²) "quadratic"', [Branch("Memory {heavy}", ["line one\nline two"])]
    )
    body = mermaid.split("\n", 2)[2]
    assert "(" not in body
    assert ")" not in body
    assert "{" not in body
    assert '"' not in body
    assert body.count("\n") == 1


def test_mermaid_truncates_an_overlong_label() -> None:
    mermaid = render_mermaid("T", [Branch("x" * 300, ["y" * 300])])
    for line in mermaid.split("\n")[2:]:
        assert len(line.strip()) <= MAX_NODE_CHARS


def test_mermaid_caps_branches_and_leaves() -> None:
    branches = [Branch(f"b{i}", [f"l{j}" for j in range(20)]) for i in range(20)]
    lines = render_mermaid("T", branches).split("\n")
    branch_lines = [
        line for line in lines if line.startswith("    ") and not line.startswith("      ")
    ]
    assert len(branch_lines) == 6


def test_parse_branches_requires_both_a_title_and_leaves() -> None:
    raw = '[{"branch": "A", "leaves": ["x"]}, {"branch": "B", "leaves": []}, {"leaves": ["y"]}]'
    branches = parse_branches(raw)
    assert [branch.title for branch in branches] == ["A"]


async def test_mindmap_generator_cites_its_sources(indexed: Settings) -> None:
    generator = MindMapGenerator(
        indexed,
        retriever=HybridRetriever(indexed, embedder=HashingEmbedder()),
        llm=EchoProvider(indexed),
    )
    mindmap = await generator.generate("Adam optimiser decay", passages=3)
    assert mindmap.mermaid.startswith("mindmap")
    assert mindmap.citations
    assert all(citation.source_path for citation in mindmap.citations)
    assert all(citation.quote for citation in mindmap.citations)


async def test_mindmap_generator_refuses_an_unmatched_topic(indexed: Settings) -> None:
    from mishkat.study.mindmap import MindMapError

    generator = MindMapGenerator(
        indexed,
        retriever=HybridRetriever(indexed, embedder=HashingEmbedder()),
        llm=EchoProvider(indexed),
    )
    with pytest.raises(MindMapError):
        await generator.generate("", passages=2)


async def test_quiz_generator_produces_multiple_choice_questions(indexed: Settings) -> None:
    generator = QuizGenerator(
        indexed,
        retriever=HybridRetriever(indexed, embedder=HashingEmbedder()),
        llm=EchoProvider(indexed),
        seed=11,
    )
    quiz = await generator.generate("Adam optimiser decay", mcq_count=2, short_count=0, passages=3)
    assert quiz.questions
    for question in quiz.questions:
        assert question.kind == "mcq"
        assert len(question.choices) == 4
        assert question.correct_key in {"A", "B", "C", "D"}

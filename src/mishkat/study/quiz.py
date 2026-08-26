"""Quiz generation and auto-grading.

Two question types, because they test different things. An MCQ tests recognition and can
be graded exactly; a short-answer question tests recall and has to be graded on content.

The grader is deliberately **lexical, not an LLM**. Asking a 7B model to grade a
student's answer produces a number that changes between runs and cannot be explained
back to the student. Content-word overlap against the reference answer is cruder and it
is reproducible, explainable ("you missed: stability, retrievability") and instant —
which is what a study tool actually needs. The feedback names the missing keywords, so
the grade is never a bare verdict.

Distractors are the part every naive quiz generator gets wrong. A model asked for three
wrong answers produces three obviously wrong answers, and the question tests nothing.
The prompt therefore demands distractors drawn from the same passage, and generation is
rejected if a distractor duplicates the correct answer.
"""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass

from mishkat.arabic import analyze, normalize_for_index
from mishkat.config import Settings, get_settings
from mishkat.jsonparse import parse_json_objects
from mishkat.llm.base import LLMError, LLMProvider, Message
from mishkat.llm.factory import build_llm
from mishkat.observability import get_logger, stage
from mishkat.retrieval.hybrid import HybridRetriever, RetrievalMode
from mishkat.schemas import (
    GradedResponse,
    Language,
    Quiz,
    QuizChoice,
    QuizQuestion,
    QuizResult,
    RetrievedChunk,
)

log = get_logger(__name__)

CHOICE_KEYS = ("A", "B", "C", "D")

#: A short answer scoring at or above this is marked correct.
SHORT_ANSWER_PASS = 0.6
#: …and below this it is marked wrong with no partial credit shown as "close".
SHORT_ANSWER_PARTIAL = 0.35

QUIZ_PROMPT_EN = """Write {mcq} multiple-choice questions and {short} short-answer questions from the passage below.

Rules for the multiple-choice questions:
- Exactly four options. Exactly one is correct.
- Every wrong option must be plausible and drawn from the same passage — a different number, a neighbouring concept, a related method. Never write a joke option.
- No "all of the above" and no "none of the above".

Rules for the short-answer questions:
- The reference answer is one sentence taken from the passage.
- "keywords" lists 3 to 5 content words a correct answer must contain.

Reply with a JSON array only, no prose and no markdown fence.

Format:
[{{"kind": "mcq", "prompt": "...", "options": ["...", "...", "...", "..."], "correct_index": 0, "explanation": "..."}},
 {{"kind": "short", "prompt": "...", "reference_answer": "...", "keywords": ["...", "..."], "explanation": "..."}}]

PASSAGE ({title} — {locator}):
{text}"""

QUIZ_PROMPT_AR = """اكتب {mcq} من أسئلة الاختيار من متعدّد و{short} من أسئلة الإجابة القصيرة من المقطع أدناه.

قواعد أسئلة الاختيار من متعدّد:
- أربعة خيارات بالضبط، واحد منها فقط صحيح.
- كلّ خيار خاطئ يجب أن يكون معقولًا ومأخوذًا من المقطع نفسه: رقم آخر، أو مفهوم مجاور، أو طريقة قريبة. لا تكتب خيارًا هزليًّا.
- لا تكتب «كلّ ما سبق» ولا «لا شيء ممّا سبق».

قواعد أسئلة الإجابة القصيرة:
- الإجابة المرجعية جملة واحدة مأخوذة من المقطع.
- الحقل "keywords" يضمّ من ثلاث إلى خمس كلمات محتوى لا بدّ لأيّ إجابة صحيحة من ذكرها.

أسماء الحقول بالإنجليزية كما هي أدناه، ومحتواها بالعربية. أجب بمصفوفة JSON فقط.

الصيغة:
[{{"kind": "mcq", "prompt": "...", "options": ["...", "...", "...", "..."], "correct_index": 0, "explanation": "..."}},
 {{"kind": "short", "prompt": "...", "reference_answer": "...", "keywords": ["...", "..."], "explanation": "..."}}]

المقطع ({title} — {locator}):
{text}"""


class QuizError(RuntimeError):
    """A quiz could not be generated."""


@dataclass(slots=True)
class RawQuestion:
    """A generated question before validation."""

    kind: str
    prompt: str
    options: list[str]
    correct_index: int
    reference_answer: str
    keywords: list[str]
    explanation: str
    hit: RetrievedChunk


def question_id(prompt: str, chunk_id: str) -> str:
    digest = hashlib.sha256(f"{normalize_for_index(prompt)}|{chunk_id}".encode()).hexdigest()
    return f"qz-{digest[:16]}"


def parse_questions(raw: str, hit: RetrievedChunk) -> list[RawQuestion]:
    """Extract questions from a model response."""
    questions: list[RawQuestion] = []
    for item in parse_json_objects(raw):
        prompt = re.sub(r"\s+", " ", str(item.get("prompt", ""))).strip()
        if not prompt:
            continue
        questions.append(
            RawQuestion(
                kind=str(item.get("kind", "")).strip().lower(),
                prompt=prompt,
                options=[
                    str(option).strip() for option in item.get("options", []) if str(option).strip()
                ],
                correct_index=int(item.get("correct_index", 0) or 0),
                reference_answer=re.sub(r"\s+", " ", str(item.get("reference_answer", ""))).strip(),
                keywords=[
                    str(word).strip() for word in item.get("keywords", []) if str(word).strip()
                ],
                explanation=re.sub(r"\s+", " ", str(item.get("explanation", ""))).strip(),
                hit=hit,
            )
        )
    return questions


def _build_mcq(raw: RawQuestion, rng: random.Random) -> QuizQuestion | None:
    """Validate and shuffle a multiple-choice question.

    Rejects the failure modes that make an MCQ worthless: fewer than four options,
    duplicated options (the "correct" answer appearing twice), an out-of-range correct
    index, and the escape-hatch options the prompt already forbids.
    """
    options = raw.options
    if len(options) < 4 or not 0 <= raw.correct_index < len(options):
        return None

    normalized = [normalize_for_index(option) for option in options]
    if len(set(normalized)) != len(normalized):
        return None
    banned = {"all of the above", "none of the above", "كل ما سبق", "لا شيء مما سبق"}
    if any(normalize_for_index(option) in banned for option in options):
        return None

    correct_text = options[raw.correct_index]
    shuffled = options[:4] if raw.correct_index < 4 else [correct_text, *options[:3]]
    rng.shuffle(shuffled)
    correct_position = shuffled.index(correct_text)

    chunk = raw.hit.chunk
    return QuizQuestion(
        question_id=question_id(raw.prompt, chunk.chunk_id),
        kind="mcq",
        prompt=raw.prompt,
        choices=[
            QuizChoice(key=CHOICE_KEYS[index], text=text) for index, text in enumerate(shuffled)
        ],
        correct_key=CHOICE_KEYS[correct_position],
        reference_answer=correct_text,
        explanation=raw.explanation,
        language=chunk.language,
        source_path=chunk.source_path,
        source_title=chunk.title,
        locator_label=chunk.locator.label,
        chunk_id=chunk.chunk_id,
    )


def _build_short(raw: RawQuestion) -> QuizQuestion | None:
    """Validate a short-answer question."""
    if not raw.reference_answer:
        return None
    keywords = raw.keywords or analyze(raw.reference_answer)[:5]
    if len(keywords) < 2:
        return None

    chunk = raw.hit.chunk
    return QuizQuestion(
        question_id=question_id(raw.prompt, chunk.chunk_id),
        kind="short",
        prompt=raw.prompt,
        reference_answer=raw.reference_answer,
        explanation=raw.explanation or "; ".join(keywords),
        language=chunk.language,
        source_path=chunk.source_path,
        source_title=chunk.title,
        locator_label=chunk.locator.label,
        chunk_id=chunk.chunk_id,
    )


# ------------------------------------------------------------------------- grading


def _feedback_language(question: QuizQuestion) -> bool:
    return question.language is Language.ARABIC


def grade_mcq(question: QuizQuestion, submitted: str) -> GradedResponse:
    """Grade a multiple-choice answer. Exact, so the feedback can be definite."""
    chosen = submitted.strip().upper()[:1]
    correct = chosen == question.correct_key
    arabic = _feedback_language(question)

    if correct:
        message = "إجابة صحيحة." if arabic else "Correct."
    else:
        answer = next(
            (choice.text for choice in question.choices if choice.key == question.correct_key), ""
        )
        message = (
            f"الإجابة الصحيحة هي {question.correct_key}: {answer}"
            if arabic
            else f"The correct answer is {question.correct_key}: {answer}"
        )
    if question.explanation:
        message = f"{message} {question.explanation}"

    return GradedResponse(
        question_id=question.question_id,
        correct=correct,
        score=1.0 if correct else 0.0,
        feedback=message.strip(),
        expected=question.correct_key or "",
        submitted=chosen,
    )


def grade_short(question: QuizQuestion, submitted: str) -> GradedResponse:
    """Grade a short answer by content-word coverage of the reference answer.

    The score is the share of the reference answer's content words the student used.
    Crude, reproducible, and — because the missing words are named in the feedback —
    actually useful to the person being graded.
    """
    expected_tokens = analyze(question.reference_answer)
    submitted_tokens = set(analyze(submitted))
    arabic = _feedback_language(question)

    if not expected_tokens:
        return GradedResponse(
            question_id=question.question_id,
            correct=False,
            score=0.0,
            feedback="لا توجد إجابة مرجعية." if arabic else "No reference answer available.",
            expected=question.reference_answer,
            submitted=submitted,
        )

    matched = [token for token in dict.fromkeys(expected_tokens) if token in submitted_tokens]
    missing = [token for token in dict.fromkeys(expected_tokens) if token not in submitted_tokens]
    score = len(matched) / len(set(expected_tokens))
    correct = score >= SHORT_ANSWER_PASS

    if correct:
        message = "إجابة صحيحة." if arabic else "Correct."
    elif score >= SHORT_ANSWER_PARTIAL:
        message = (
            f"قريبة. الكلمات الناقصة: {'، '.join(missing[:4])}."
            if arabic
            else f"Close. Missing: {', '.join(missing[:4])}."
        )
    else:
        message = (
            f"إجابة غير كافية. الإجابة المرجعية: {question.reference_answer}"
            if arabic
            else f"Not enough. Reference answer: {question.reference_answer}"
        )

    return GradedResponse(
        question_id=question.question_id,
        correct=correct,
        score=round(score, 3),
        feedback=message,
        expected=question.reference_answer,
        submitted=submitted,
        matched_keywords=matched[:8],
        missing_keywords=missing[:8],
    )


def grade_quiz(quiz: Quiz, submissions: dict[str, str]) -> QuizResult:
    """Grade a whole submission. Unanswered questions score zero rather than vanish."""
    responses: list[GradedResponse] = []
    for question in quiz.questions:
        submitted = submissions.get(question.question_id, "")
        grader = grade_mcq if question.kind == "mcq" else grade_short
        responses.append(grader(question, submitted))

    correct = sum(1 for response in responses if response.correct)
    total = len(responses) or 1
    return QuizResult(
        quiz_id=quiz.quiz_id,
        responses=responses,
        score=round(sum(response.score for response in responses) / total, 3),
        correct_count=correct,
        total_count=len(responses),
    )


# ---------------------------------------------------------------------- generation


class QuizGenerator:
    """Turns a topic into a validated quiz."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        retriever: HybridRetriever | None = None,
        llm: LLMProvider | None = None,
        seed: int | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._retriever = retriever or HybridRetriever(self._settings)
        self._llm = llm
        self._rng = random.Random(seed)

    @property
    def llm(self) -> LLMProvider:
        if self._llm is None:
            self._llm = build_llm(self._settings)
        return self._llm

    async def _questions_for(self, hit: RetrievedChunk, mcq: int, short: int) -> list[RawQuestion]:
        chunk = hit.chunk
        template = QUIZ_PROMPT_AR if chunk.language is Language.ARABIC else QUIZ_PROMPT_EN
        prompt = template.format(
            mcq=mcq,
            short=short,
            title=chunk.title,
            locator=chunk.locator.label,
            text=chunk.text,
        )
        try:
            completion = await self.llm.complete(
                [Message("user", prompt)], temperature=0.4, max_tokens=1100
            )
        except LLMError as exc:
            log.warning("quiz.generation_failed", chunk_id=chunk.chunk_id, error=str(exc))
            return []
        return parse_questions(completion.text, hit)

    async def generate(
        self,
        topic: str,
        *,
        mcq_count: int = 4,
        short_count: int = 2,
        passages: int = 4,
        language: str | None = None,
    ) -> Quiz:
        """Generate a validated quiz about ``topic``."""
        with stage(None, "quiz.retrieve", topic=topic) as meta:
            hits = self._retriever.search(
                topic, top_k=passages, mode=RetrievalMode.HYBRID_RERANK, language=language
            )
            meta["passages"] = len(hits)

        if not hits:
            raise QuizError(f"nothing in the index matches {topic!r}")

        mcqs: list[QuizQuestion] = []
        shorts: list[QuizQuestion] = []
        seen: set[str] = set()

        for hit in hits:
            wanted_mcq = max(mcq_count - len(mcqs), 0)
            wanted_short = max(short_count - len(shorts), 0)
            if not wanted_mcq and not wanted_short:
                break

            for raw in await self._questions_for(hit, min(wanted_mcq, 2), min(wanted_short, 1)):
                built = _build_mcq(raw, self._rng) if raw.kind == "mcq" else _build_short(raw)
                if built is None or built.question_id in seen:
                    continue
                seen.add(built.question_id)
                target = mcqs if built.kind == "mcq" else shorts
                limit = mcq_count if built.kind == "mcq" else short_count
                if len(target) < limit:
                    target.append(built)

        questions = mcqs + shorts
        if not questions:
            raise QuizError(f"no valid question could be generated for {topic!r}")

        language_counts = [question.language for question in questions]
        quiz_language = max(set(language_counts), key=language_counts.count)
        log.info("quiz.generated", topic=topic, mcq=len(mcqs), short=len(shorts))
        return Quiz(
            quiz_id=question_id(topic, "quiz"),
            topic=topic,
            language=quiz_language,
            questions=questions,
        )

    async def aclose(self) -> None:
        if self._llm is not None:
            await self._llm.aclose()

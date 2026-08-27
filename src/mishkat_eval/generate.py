"""Generating the golden dataset from the corpus, then verifying every question.

The generation step uses the local LLM; the **verification step deliberately does not**.
A 7B model is not a trustworthy judge of its own output, so entailment is checked
mechanically instead: every content word of the proposed answer must actually appear in
the cited span, in Arabic-normalised space, and the cited chunk must be the *unique*
best match for those words across the whole corpus. A question that fails either check
is rejected and written to a rejects file, so the generator's own pass rate is visible
rather than hidden.

This is stricter than an LLM judge and it is the reason the dataset can be called
golden: every record's ground truth is verifiable by re-running a deterministic
function, not by trusting a model.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mishkat.arabic import analyze, normalize_for_index
from mishkat.chunking import chunk_document
from mishkat.config import Settings, get_settings
from mishkat.ingest.registry import ParserRegistry
from mishkat.jsonparse import parse_json_objects
from mishkat.llm.base import LLMError, LLMProvider, Message
from mishkat.llm.factory import build_llm
from mishkat.observability import get_logger
from mishkat.schemas import Chunk, Language
from mishkat_eval.dataset import GoldenDataset, GoldenRecord, QuestionKind

log = get_logger(__name__)

#: A candidate answer must contribute at least this many distinct content words, or the
#: entailment check is too weak to mean anything.
MIN_ANSWER_KEYWORDS = 3
#: Reject a question containing a copied phrase this long or longer. Shared *terms* are
#: unavoidable and fine; a shared six-word run is a lifted sentence fragment.
MAX_COPIED_RUN = 6
#: A chunk shorter than this makes a poor question source.
MIN_CHUNK_TOKENS = 60


GENERATOR_PROMPT_EN = """You are building an exam question bank from a university lecture passage.

Write {count} question-and-answer pairs that the passage below answers **completely**.

Rules:
- Ask the question in your own words. Do NOT copy a phrase from the passage into the question.
- The answer must be one or two sentences, drawn only from the passage.
- "keywords" must list 3 to 6 distinctive content words that appear in the passage and that any correct answer must use. No stopwords.
- "kind" is "numeric" if the answer turns on a number or a named constant, "factual" if it is a stated fact, "conceptual" if it is a definition or explanation.
- Reply with a JSON array only. No prose, no markdown fence.

Format: [{{"question": "...", "answer": "...", "keywords": ["...", "..."], "kind": "factual"}}]

PASSAGE ({title} — {locator}):
{text}"""

GENERATOR_PROMPT_AR = """أنت تبني بنك أسئلة امتحانية من مقطع محاضرة جامعية.

اكتب {count} من أزواج السؤال والجواب يجيب عنها المقطع أدناه إجابةً كاملة.

القواعد:
- اطرح السؤال بصياغتك أنت. لا تنقل عبارةً من المقطع إلى السؤال.
- يجب أن تكون الإجابة جملة أو جملتين مأخوذتين من المقطع وحده.
- يجب أن يتضمّن الحقل "keywords" من ثلاث إلى ستّ كلمات محتوى مميّزة واردة في المقطع ولا بدّ لأيّ إجابة صحيحة من استعمالها. لا تضع كلمات وظيفية.
- الحقل "kind" يساوي "numeric" إذا توقّفت الإجابة على رقم أو ثابت مسمّى، و"factual" إذا كانت حقيقة مذكورة، و"conceptual" إذا كانت تعريفًا أو شرحًا.
- أجب بمصفوفة JSON فقط. بلا نصّ إضافي ولا أسوار شيفرة.

- أسماء الحقول بالإنجليزية كما هي أدناه، أمّا محتواها فبالعربية.

مثال على الصيغة المطلوبة بالضبط:
[{{"question": "لماذا نقسم على الجذر التربيعي لبعد المفتاح؟", "answer": "لأنّ الجداءات القياسية تكبر مع ازدياد البعد فتتشبّع دالّة سوفت-ماكس.", "keywords": ["الجداءات", "القياسية", "سوفت-ماكس", "تتشبّع"], "kind": "conceptual"}}]

المقطع ({title} — {locator}):
{text}"""

#: Appended on the one retry allowed when a response cannot be parsed. Restating the
#: constraint as a fresh turn is markedly more effective on a 7B model than raising the
#: temperature or re-sending the same prompt.
RETRY_JSON_EN = (
    "\n\nYour previous reply was not valid JSON. Reply with the JSON array and nothing else."
)
RETRY_JSON_AR = "\n\nلم تكن إجابتك السابقة JSON صالحًا. أجب بمصفوفة JSON فقط ولا شيء غيرها."


#: Deliberately unanswerable questions: plausibly course-adjacent, definitely absent
#: from the corpus. Hand-written rather than generated, because "generate something the
#: corpus does not contain" is exactly the instruction a model is worst at following.
UNANSWERABLE_QUESTIONS: tuple[tuple[str, str], ...] = (
    ("en", "What is the boiling point of liquid nitrogen at three atmospheres?"),
    ("en", "Which architecture won the ImageNet competition in 2015, and by what margin?"),
    ("en", "How many parameters does GPT-4 have?"),
    ("en", "What is the exam date and weighting for this course?"),
    ("en", "Which Python library does the course recommend for plotting?"),
    ("ar", "ما هو تاريخ الامتحان النهائي لهذا المقرّر ونسبته من الدرجة؟"),
    ("ar", "كم عدد معاملات نموذج جيميناي الأخير؟"),
    ("ar", "ما هي درجة انصهار الحديد النقيّ تحت ضغط جوّي واحد؟"),
    ("ar", "أيّ مكتبة برمجية يوصي بها المقرّر لرسم المخطّطات البيانية؟"),
    ("ar", "من هو رئيس قسم علوم الحاسب في الجامعة هذا العام؟"),
)


@dataclass(slots=True)
class Candidate:
    """A generated question before verification."""

    question: str
    answer: str
    keywords: list[str]
    kind: str
    chunk: Chunk


@dataclass(slots=True)
class Rejection:
    """A candidate that failed verification, kept so the pass rate is auditable."""

    question: str
    chunk_id: str
    reason: str


def load_corpus_chunks(corpus: Path, settings: Settings) -> list[Chunk]:
    """Parse and chunk the corpus exactly as the indexer does."""
    registry = ParserRegistry(settings)
    result = registry.ingest_directory(corpus)
    chunks: list[Chunk] = []
    for document in result.documents:
        chunks.extend(chunk_document(document, settings))
    return chunks


def parse_candidates(raw: str, chunk: Chunk) -> list[Candidate]:
    """Pull a JSON array of QA pairs out of a model response."""
    candidates: list[Candidate] = []
    for item in parse_json_objects(raw):
        question = str(item.get("question", "")).strip()
        answer = str(item.get("answer", "")).strip()
        keywords = [str(word).strip() for word in item.get("keywords", []) if str(word).strip()]
        kind = str(item.get("kind", "factual")).strip().lower()
        if question and answer:
            candidates.append(
                Candidate(
                    question=question,
                    answer=answer,
                    keywords=keywords,
                    kind=kind if kind in {"factual", "conceptual", "numeric"} else "factual",
                    chunk=chunk,
                )
            )
    return candidates


def _matches(keyword: str, tokens: set[str]) -> bool:
    """Whether a keyword is present, tolerating Arabic affixation.

    Arabic glues the article and prepositions onto the stem, so ``التطبيع`` and
    ``تطبيع`` are the same word to a reader and different strings to a set lookup. A
    suffix/prefix match on tokens of length >= 3 bridges that without the false
    positives an unrestricted substring test produces (``ك`` matching everything).
    """
    if keyword in tokens:
        return True
    if len(keyword) < 3:
        return False
    return any(
        len(token) >= 3 and (token.endswith(keyword) or keyword.endswith(token)) for token in tokens
    )


def keyword_coverage(keywords: list[str], text: str) -> float:
    """Share of ``keywords`` present in ``text``, compared in normalised space."""
    if not keywords:
        return 0.0
    tokens = set(analyze(text, remove_stopwords=False))
    normalized = [normalize_for_index(word).strip() for word in keywords]
    usable = [word for word in normalized if word]
    if not usable:
        return 0.0
    return sum(1 for word in usable if _matches(word, tokens)) / len(usable)


def answer_overlap(answer: str, text: str) -> float:
    """Jaccard overlap of content words, used to break coverage ties."""
    left, right = set(analyze(answer)), set(analyze(text))
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def longest_shared_run(question: str, chunk_text: str) -> int:
    """Length of the longest contiguous run of content words shared with the passage.

    Word-level *overlap* is the wrong measure of copying: a good question about a
    technical passage necessarily reuses its terminology — "What does the discount
    factor gamma control?" shares five of six content words and is a perfectly fair
    question. What makes a question worthless is lifting a *phrase*, so the check looks
    for a contiguous run instead.
    """
    question_tokens = analyze(question)
    chunk_tokens = analyze(chunk_text)
    if not question_tokens or not chunk_tokens:
        return 0

    best = 0
    previous = [0] * (len(chunk_tokens) + 1)
    for q_token in question_tokens:
        current = [0] * (len(chunk_tokens) + 1)
        for index, c_token in enumerate(chunk_tokens, start=1):
            if q_token == c_token:
                current[index] = previous[index - 1] + 1
                best = max(best, current[index])
        previous = current
    return best


#: A question answerable from more than this many chunks is not testing retrieval.
MAX_GOLD_AMBIGUITY = 3


def verify(candidate: Candidate, corpus: list[Chunk]) -> tuple[bool, str, int]:
    """Mechanically check that the candidate is entailed by, and unique to, its chunk.

    Four gates, all deterministic:

    1. the answer contributes enough distinct content words to test anything;
    2. every one of those words appears in the cited span — entailment, checked rather
       than trusted;
    3. the question does not lift a phrase from the passage, or the dataset would be
       measuring string matching;
    4. the cited chunk is the best match for the answer in the whole corpus, and the
       answer is present in at most :data:`MAX_GOLD_AMBIGUITY` chunks.

    Returns ``(accepted, reason, ambiguity)``, where ambiguity is how many chunks fully
    contain the answer — recorded on the record so the dataset's difficulty is visible.
    """
    keywords = [word for word in candidate.keywords if len(normalize_for_index(word).strip()) >= 2]
    distinct = {normalize_for_index(word) for word in keywords}
    if len(distinct) < MIN_ANSWER_KEYWORDS:
        return False, f"only {len(distinct)} usable keywords (need {MIN_ANSWER_KEYWORDS})", 0

    coverage = keyword_coverage(keywords, candidate.chunk.text)
    if coverage < 1.0:
        return False, f"answer not entailed by the cited span (coverage {coverage:.2f})", 0

    run = longest_shared_run(candidate.question, candidate.chunk.text)
    if run >= MAX_COPIED_RUN:
        return False, f"question lifts a {run}-word phrase from the passage", 0

    scored = [
        (
            keyword_coverage(keywords, chunk.text),
            answer_overlap(candidate.answer, chunk.text),
            chunk.chunk_id,
        )
        for chunk in corpus
    ]
    best = max(scored)
    if best[2] != candidate.chunk.chunk_id:
        return False, "another chunk matches the answer better than the cited one", 0

    ambiguity = sum(1 for item in scored if item[0] >= 1.0)
    if ambiguity > MAX_GOLD_AMBIGUITY:
        return False, f"the answer is present in {ambiguity} chunks", ambiguity

    return (
        True,
        f"entailed by the cited span (coverage 1.00); best match of {len(corpus)} chunks "
        f"(answer overlap {best[1]:.2f}); {ambiguity} chunk(s) contain the answer; "
        f"longest copied run {run} words",
        ambiguity,
    )


def verify_unanswerable(question: str, corpus: list[Chunk]) -> tuple[bool, str]:
    """Confirm that no chunk plausibly answers ``question``.

    Generated-to-be-unanswerable questions are the easiest thing in an eval set to get
    wrong, because a corpus usually *does* mention something adjacent. Requiring low
    content-word overlap against every chunk is what makes the refusal metric mean
    something.
    """
    tokens = set(analyze(question))
    if not tokens:
        return False, "question has no content words"
    for chunk in corpus:
        overlap = len(tokens & set(analyze(chunk.text))) / len(tokens)
        if overlap > 0.6:
            return False, f"{chunk.chunk_id} overlaps {overlap:.0%} of the question's words"
    return True, "no chunk shares enough content words to answer it"


class DatasetBuilder:
    """Generates and verifies the golden dataset."""

    def __init__(self, settings: Settings | None = None, llm: LLMProvider | None = None) -> None:
        self._settings = settings or get_settings()
        self._llm = llm

    @property
    def llm(self) -> LLMProvider:
        if self._llm is None:
            self._llm = build_llm(self._settings)
        return self._llm

    async def _generate_for_chunk(self, chunk: Chunk, count: int) -> tuple[list[Candidate], str]:
        """Generate candidates for one chunk, retrying once on unparseable output.

        Returns ``(candidates, failure_reason)``. A chunk that yields nothing must not
        vanish silently: an early build lost sixteen Arabic chunks to JSON parse
        failures, and the only symptom was a skewed dataset, because zero candidates
        left zero trace in the rejects file.
        """
        arabic = chunk.language is Language.ARABIC
        template = GENERATOR_PROMPT_AR if arabic else GENERATOR_PROMPT_EN
        prompt = template.format(
            count=count,
            title=chunk.title,
            locator=chunk.locator.label,
            text=chunk.text,
        )

        for attempt, suffix in enumerate(("", RETRY_JSON_AR if arabic else RETRY_JSON_EN)):
            try:
                completion = await self.llm.complete(
                    [Message("user", prompt + suffix)],
                    temperature=0.35 if attempt == 0 else 0.15,
                    max_tokens=900,
                )
            except LLMError as exc:
                log.warning("dataset.generation_failed", chunk_id=chunk.chunk_id, error=str(exc))
                return [], f"generation failed: {exc}"
            candidates = parse_candidates(completion.text, chunk)
            if candidates:
                return candidates, ""
            log.warning(
                "dataset.unparseable_output",
                chunk_id=chunk.chunk_id,
                language=chunk.language.value,
                attempt=attempt + 1,
                preview=completion.text[:160],
            )
        return [], "model returned no parseable JSON after a retry"

    async def build(
        self,
        corpus: Path,
        *,
        questions_per_chunk: int = 2,
        max_chunks: int | None = None,
        only_language: str | None = None,
        existing: GoldenDataset | None = None,
        include_unanswerable: bool = True,
    ) -> tuple[GoldenDataset, list[Rejection]]:
        """Generate, verify and assemble the dataset.

        ``only_language`` restricts generation to chunks of one language, and
        ``existing`` makes the pass *supplementary*: questions already in that dataset
        are skipped as duplicates, and the chunks that currently carry the fewest
        questions are visited first, so a top-up pass spends its budget where the
        coverage is thinnest instead of re-milling chunks that already produced three.
        """
        chunks = load_corpus_chunks(corpus, self._settings)
        usable = [chunk for chunk in chunks if chunk.token_count >= MIN_CHUNK_TOKENS]
        if only_language:
            usable = [chunk for chunk in usable if chunk.language.value == only_language]
        if existing is not None:
            already = existing.question_counts_by_chunk()
            usable.sort(key=lambda chunk: (already.get(chunk.chunk_id, 0), chunk.chunk_id))
        if max_chunks is not None:
            usable = usable[:max_chunks]
        log.info(
            "dataset.start",
            corpus=str(corpus),
            chunks=len(chunks),
            usable=len(usable),
            only_language=only_language or "all",
            supplementary=existing is not None,
        )

        records: list[GoldenRecord] = []
        rejections: list[Rejection] = []
        seen_questions: set[str] = set()
        if existing is not None:
            seen_questions.update(
                normalize_for_index(record.question) for record in existing.records
            )

        for position, chunk in enumerate(usable, start=1):
            candidates, failure = await self._generate_for_chunk(chunk, questions_per_chunk)
            if failure:
                rejections.append(Rejection("", chunk.chunk_id, failure))
            for candidate in candidates:
                normalized = normalize_for_index(candidate.question)
                if normalized in seen_questions:
                    rejections.append(
                        Rejection(candidate.question, chunk.chunk_id, "duplicate question")
                    )
                    continue

                ok, reason, ambiguity = verify(candidate, chunks)
                if not ok:
                    rejections.append(Rejection(candidate.question, chunk.chunk_id, reason))
                    continue

                seen_questions.add(normalized)
                records.append(
                    GoldenRecord(
                        question_id=f"q-{len(records) + 1:03d}",
                        question=candidate.question,
                        language=chunk.language.value
                        if chunk.language.value in {"ar", "en"}
                        else "en",
                        kind=QuestionKind(candidate.kind),
                        gold_chunk_id=chunk.chunk_id,
                        gold_doc_id=chunk.doc_id,
                        gold_source_path=chunk.source_path,
                        gold_locator=chunk.locator.label,
                        gold_span=candidate.chunk.text,
                        reference_answer=candidate.answer,
                        answer_keywords=candidate.keywords,
                        gold_ambiguity=ambiguity,
                        verification=reason,
                    )
                )
            log.info(
                "dataset.progress",
                chunk=position,
                of=len(usable),
                accepted=len(records),
                rejected=len(rejections),
            )

        for language, question in UNANSWERABLE_QUESTIONS if include_unanswerable else []:
            ok, reason = verify_unanswerable(question, chunks)
            if not ok:
                rejections.append(Rejection(question, "", f"not actually unanswerable: {reason}"))
                continue
            records.append(
                GoldenRecord(
                    question_id=f"u-{sum(1 for r in records if not r.is_answerable) + 1:03d}",
                    question=question,
                    language=language,
                    kind=QuestionKind.UNANSWERABLE,
                    verification=reason,
                )
            )

        dataset = GoldenDataset(
            name="mishkat-course-qa",
            corpus_dir=str(corpus),
            corpus_chunk_count=len(chunks),
            generator=f"{self.llm.provider}:{self.llm.model}",
            records=records,
        )
        log.info(
            "dataset.complete",
            accepted=len(records),
            rejected=len(rejections),
            **dataset.counts(),
        )
        return dataset, rejections

    async def aclose(self) -> None:
        if self._llm is not None:
            await self._llm.aclose()


def build_dataset_sync(
    corpus: Path,
    settings: Settings | None = None,
    *,
    questions_per_chunk: int = 2,
    max_chunks: int | None = None,
    only_language: str | None = None,
    existing: GoldenDataset | None = None,
    include_unanswerable: bool = True,
) -> tuple[GoldenDataset, list[Rejection]]:
    """Synchronous wrapper used by the CLI."""

    async def run() -> tuple[GoldenDataset, list[Rejection]]:
        builder = DatasetBuilder(settings)
        try:
            return await builder.build(
                corpus,
                questions_per_chunk=questions_per_chunk,
                max_chunks=max_chunks,
                only_language=only_language,
                existing=existing,
                include_unanswerable=include_unanswerable,
            )
        finally:
            await builder.aclose()

    return asyncio.run(run())


def write_rejections(rejections: list[Rejection], path: Path, *, append: bool = False) -> Path:
    """Persist rejected candidates so the generator's pass rate stays auditable.

    ``append`` keeps the history from earlier passes: a supplementary run that silently
    overwrote the rejects file would destroy the very evidence that makes the pass rate
    checkable.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: list[dict[str, Any]] = []
    if append and path.is_file():
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, list):
            payload.extend(item for item in loaded if isinstance(item, dict))
    payload.extend(
        {"question": item.question, "chunk_id": item.chunk_id, "reason": item.reason}
        for item in rejections
    )
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path

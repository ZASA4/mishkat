"""The golden dataset: schema, loading, and integrity checks.

A dataset is only "golden" if it is versioned, machine-checkable and honest about how
it was made. Every record therefore records the chunk it was generated from, the exact
source span it is entailed by, and the verification verdict that let it into the set.
Questions that failed verification are not silently dropped — they are kept in a
rejected file, so the pass rate of the generator is itself auditable.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Self

from pydantic import BaseModel, Field, model_validator

#: Bump when the record schema changes in a way that invalidates old results.
DATASET_SCHEMA_VERSION = "1.0"


class QuestionKind(StrEnum):
    """What a question is testing."""

    #: A fact stated explicitly in one passage.
    FACTUAL = "factual"
    #: A definition or explanation spanning a passage.
    CONCEPTUAL = "conceptual"
    #: A number, hyperparameter or named constant — where BM25 should shine.
    NUMERIC = "numeric"
    #: Deliberately unanswerable from the corpus; the correct behaviour is refusal.
    UNANSWERABLE = "unanswerable"


class GoldenRecord(BaseModel):
    """One evaluated question."""

    question_id: str
    question: str
    language: str = Field(pattern="^(ar|en)$")
    kind: QuestionKind
    #: The chunk that answers it. Empty for unanswerable questions.
    gold_chunk_id: str = ""
    gold_doc_id: str = ""
    gold_source_path: str = ""
    gold_locator: str = ""
    #: The exact span of the source that entails the answer.
    gold_span: str = ""
    #: A short reference answer, used for answer-quality scoring.
    reference_answer: str = ""
    #: Content words that a correct answer must contain.
    answer_keywords: list[str] = Field(default_factory=list)
    #: How many chunks in the corpus fully contain this answer's keywords. 1 means the
    #: gold chunk is the only place the answer lives; higher means the retrieval metrics
    #: are conservative for this question, because a "wrong" chunk may also be correct.
    #: Recorded rather than hidden so the dataset's own difficulty is inspectable.
    gold_ambiguity: int = 1
    #: How the record was verified, kept for auditability.
    verification: str = ""

    @model_validator(mode="after")
    def _check_shape(self) -> Self:
        if self.kind is QuestionKind.UNANSWERABLE:
            if self.gold_chunk_id:
                raise ValueError("an unanswerable question must not have a gold chunk")
            return self
        if not self.gold_chunk_id:
            raise ValueError(f"{self.question_id}: an answerable question needs a gold chunk")
        if not self.gold_span.strip():
            raise ValueError(f"{self.question_id}: an answerable question needs a gold span")
        return self

    @property
    def is_answerable(self) -> bool:
        return self.kind is not QuestionKind.UNANSWERABLE


class GoldenDataset(BaseModel):
    """A versioned question set over one corpus."""

    schema_version: str = DATASET_SCHEMA_VERSION
    name: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    corpus_dir: str
    corpus_chunk_count: int = 0
    generator: str = ""
    records: list[GoldenRecord] = Field(default_factory=list)

    # ------------------------------------------------------------------ accessors

    @property
    def answerable(self) -> list[GoldenRecord]:
        return [record for record in self.records if record.is_answerable]

    @property
    def unanswerable(self) -> list[GoldenRecord]:
        return [record for record in self.records if not record.is_answerable]

    def by_language(self, language: str) -> list[GoldenRecord]:
        return [record for record in self.records if record.language == language]

    @property
    def mean_ambiguity(self) -> float:
        """Average number of chunks that could answer an answerable question."""
        answerable = self.answerable
        if not answerable:
            return 0.0
        return round(sum(record.gold_ambiguity for record in answerable) / len(answerable), 3)

    def counts(self) -> dict[str, int]:
        """A summary used in the README and by the integrity check."""
        return {
            "total": len(self.records),
            "answerable": len(self.answerable),
            "unanswerable": len(self.unanswerable),
            "ar": len(self.by_language("ar")),
            "en": len(self.by_language("en")),
            **{
                f"kind:{kind.value}": sum(1 for r in self.records if r.kind is kind)
                for kind in QuestionKind
            },
        }

    def question_counts_by_chunk(self) -> dict[str, int]:
        """How many answerable questions each gold chunk already carries.

        Used by a supplementary generation pass to spend its budget on the chunks that
        are currently under-represented rather than re-milling the ones that already
        produced three questions.
        """
        counts: dict[str, int] = {}
        for record in self.answerable:
            counts[record.gold_chunk_id] = counts.get(record.gold_chunk_id, 0) + 1
        return counts

    def merge(self, additions: list[GoldenRecord]) -> GoldenDataset:
        """Append ``additions``, dropping duplicates and renumbering ids sequentially.

        Duplicates are detected on normalised question text, not on id, because a second
        generation pass over the same corpus will legitimately re-propose questions it
        already made.
        """
        from mishkat.arabic import normalize_for_index

        seen = {normalize_for_index(record.question) for record in self.records}
        combined = list(self.records)
        for record in additions:
            key = normalize_for_index(record.question)
            if key in seen:
                continue
            seen.add(key)
            combined.append(record)

        answerable = 0
        unanswerable = 0
        renumbered: list[GoldenRecord] = []
        for record in combined:
            if record.is_answerable:
                answerable += 1
                renumbered.append(record.model_copy(update={"question_id": f"q-{answerable:03d}"}))
            else:
                unanswerable += 1
                renumbered.append(
                    record.model_copy(update={"question_id": f"u-{unanswerable:03d}"})
                )

        return self.model_copy(update={"records": renumbered})

    # ---------------------------------------------------------------------- io

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return path

    @classmethod
    def load(cls, path: Path) -> GoldenDataset:
        if not path.is_file():
            raise FileNotFoundError(
                f"no dataset at {path}; generate one with `mishkat-eval build-dataset`"
            )
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


class DatasetIntegrityError(ValueError):
    """The dataset does not meet the standard the project claims for it."""


def check_integrity(
    dataset: GoldenDataset,
    *,
    min_total: int = 60,
    min_unanswerable: int = 10,
    max_language_skew: float = 0.60,
) -> list[str]:
    """Return the ways ``dataset`` falls short of the documented standard.

    The claims in the README — at least 60 questions, roughly half in each language,
    at least 10 unanswerable — are checked here rather than trusted, so the README
    cannot drift away from the file.
    """
    problems: list[str] = []
    counts = dataset.counts()

    if counts["answerable"] < min_total:
        problems.append(
            f"only {counts['answerable']} answerable questions; at least {min_total} claimed"
        )
    if counts["unanswerable"] < min_unanswerable:
        problems.append(
            f"only {counts['unanswerable']} unanswerable questions; "
            f"at least {min_unanswerable} claimed"
        )

    answerable_total = counts["answerable"] or 1
    for language in ("ar", "en"):
        share = (
            sum(1 for record in dataset.answerable if record.language == language)
            / answerable_total
        )
        if share > max_language_skew:
            problems.append(
                f"{language} is {share:.0%} of the answerable questions; "
                f"the set claims to be roughly balanced"
            )

    ids = [record.question_id for record in dataset.records]
    if len(ids) != len(set(ids)):
        problems.append("duplicate question ids")

    questions = [record.question.strip() for record in dataset.records]
    if len(questions) != len(set(questions)):
        problems.append("duplicate question text")

    ambiguous = [record for record in dataset.answerable if record.gold_ambiguity > 2]
    if len(ambiguous) > len(dataset.answerable) * 0.25:
        problems.append(
            f"{len(ambiguous)} of {len(dataset.answerable)} answerable questions could be "
            "answered by more than two chunks; the retrieval metrics would be measuring "
            "the dataset rather than the retriever"
        )

    documents = {record.gold_doc_id for record in dataset.answerable}
    if len(documents) < 8:
        problems.append(
            f"answerable questions cover only {len(documents)} documents; "
            "a set concentrated on a few files does not measure retrieval"
        )

    return problems

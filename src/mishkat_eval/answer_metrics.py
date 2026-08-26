"""Answer metrics: groundedness, citation precision and refusal accuracy.

Every one of these is computed **without an LLM judge**. That is a deliberate
constraint, not a limitation of the environment: the only model available offline is
the same 7B that produced the answers, and a system grading its own output is not
evidence. Lexical entailment against the cited span is weaker in principle and far more
trustworthy in practice — it is reproducible, it costs nothing, and anyone can re-derive
a score by hand from the JSON.

* **Groundedness** — of the content words in the answer, what share appear in the
  passages that were actually retrieved? An answer inventing facts scores low even when
  it is fluent.
* **Citation precision** — of the citations the answer emitted, what share point at a
  span that really does contain the claim attached to them? This is what catches the
  common failure where a model answers correctly but cites the neighbouring passage.
* **Citation recall** — did the answer cite the gold chunk at all?
* **Refusal accuracy** — over questions the corpus cannot answer, how often did the
  system decline instead of inventing something? Reported with its two error kinds
  separated, because a false refusal and a hallucination are not the same failure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean

from mishkat.arabic import analyze
from mishkat.generation.citations import claim_before, find_markers
from mishkat.schemas import Answer

#: A cited span must contain at least this share of its claim's content words to count
#: as supporting it. Chosen to match the dataset generator's attribution threshold so
#: the two halves of the harness agree on what "supported" means.
CLAIM_SUPPORT_THRESHOLD = 0.40


def content_words(text: str) -> set[str]:
    return set(analyze(text))


def groundedness(answer_text: str, context_texts: list[str]) -> float:
    """Share of the answer's content words that appear in the retrieved context."""
    answer_tokens = content_words(answer_text)
    if not answer_tokens:
        return 0.0
    context_tokens: set[str] = set()
    for text in context_texts:
        context_tokens |= content_words(text)
    if not context_tokens:
        return 0.0
    return len(answer_tokens & context_tokens) / len(answer_tokens)


def citation_supported(claim: str, quote: str) -> bool:
    """Whether a cited span really contains the claim attached to it."""
    claim_tokens = content_words(claim)
    if not claim_tokens:
        return False
    overlap = len(claim_tokens & content_words(quote)) / len(claim_tokens)
    return overlap >= CLAIM_SUPPORT_THRESHOLD


def citation_precision(answer: Answer) -> float:
    """Share of emitted citations whose span supports the claim they are attached to.

    Every marker is scored against the *sentence it follows*, which is what makes this
    "are the cited spans the ones actually used?" rather than the much weaker "does the
    corpus contain this somewhere?".
    """
    if not answer.citations:
        return 0.0
    by_marker = {citation.marker: citation for citation in answer.citations}
    markers = find_markers(answer.text)
    if not markers:
        return 0.0

    verdicts: list[bool] = []
    for marker in markers:
        citation = by_marker.get(marker.number)
        if citation is None:
            verdicts.append(False)
            continue
        verdicts.append(citation_supported(claim_before(answer.text, marker.start), citation.quote))
    return sum(verdicts) / len(verdicts)


def cited_gold(answer: Answer, gold_chunk_id: str) -> bool:
    """Whether the answer cited the chunk the dataset says holds the answer."""
    return any(citation.chunk_id == gold_chunk_id for citation in answer.citations)


@dataclass(slots=True)
class AnswerOutcome:
    """One scored answer."""

    question_id: str
    language: str
    answerable: bool
    refused: bool
    groundedness: float = 0.0
    citation_precision: float = 0.0
    cited_gold: bool = False
    derived_citations: int = 0
    total_citations: int = 0
    keyword_recall: float = 0.0
    latency_ms: float = 0.0
    completion_tokens: int = 0
    tokens_per_second: float = 0.0


def keyword_recall(answer_text: str, keywords: list[str]) -> float:
    """Share of the reference answer's content words that the answer actually used."""
    if not keywords:
        return 0.0
    tokens = content_words(answer_text)
    normalized = [word for word in (analyze(keyword) for keyword in keywords) if word]
    if not normalized:
        return 0.0
    hits = sum(1 for group in normalized if any(word in tokens for word in group))
    return hits / len(normalized)


@dataclass(slots=True)
class AnswerReport:
    """Every answer-quality number for one configuration."""

    answered: int = 0
    groundedness: float = 0.0
    citation_precision: float = 0.0
    citation_recall: float = 0.0
    keyword_recall: float = 0.0
    derived_citation_share: float = 0.0
    false_refusals: int = 0
    false_refusal_rate: float = 0.0
    unanswerable_total: int = 0
    correct_refusals: int = 0
    refusal_accuracy: float = 0.0
    hallucinations: int = 0
    latency_ms: dict[str, float] = field(default_factory=dict)
    tokens_per_second: float = 0.0
    by_language: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "answered": self.answered,
            "groundedness": self.groundedness,
            "citation_precision": self.citation_precision,
            "citation_recall": self.citation_recall,
            "keyword_recall": self.keyword_recall,
            "derived_citation_share": self.derived_citation_share,
            "false_refusals": self.false_refusals,
            "false_refusal_rate": self.false_refusal_rate,
            "unanswerable_total": self.unanswerable_total,
            "correct_refusals": self.correct_refusals,
            "refusal_accuracy": self.refusal_accuracy,
            "hallucinations": self.hallucinations,
            "latency_ms": self.latency_ms,
            "tokens_per_second": self.tokens_per_second,
            "by_language": self.by_language,
        }


def _mean(values: list[float]) -> float:
    return round(mean(values), 4) if values else 0.0


def score_answers(outcomes: list[AnswerOutcome]) -> AnswerReport:
    """Aggregate scored answers into the report, overall and per language."""
    from mishkat_eval.retrieval_metrics import latency_percentiles

    answerable = [outcome for outcome in outcomes if outcome.answerable]
    unanswerable = [outcome for outcome in outcomes if not outcome.answerable]
    responded = [outcome for outcome in answerable if not outcome.refused]
    false_refusals = [outcome for outcome in answerable if outcome.refused]
    correct_refusals = [outcome for outcome in unanswerable if outcome.refused]

    total_citations = sum(outcome.total_citations for outcome in responded)
    derived = sum(outcome.derived_citations for outcome in responded)

    report = AnswerReport(
        answered=len(responded),
        groundedness=_mean([outcome.groundedness for outcome in responded]),
        citation_precision=_mean([outcome.citation_precision for outcome in responded]),
        citation_recall=_mean([float(outcome.cited_gold) for outcome in responded]),
        keyword_recall=_mean([outcome.keyword_recall for outcome in responded]),
        derived_citation_share=round(derived / total_citations, 4) if total_citations else 0.0,
        false_refusals=len(false_refusals),
        false_refusal_rate=round(len(false_refusals) / len(answerable), 4) if answerable else 0.0,
        unanswerable_total=len(unanswerable),
        correct_refusals=len(correct_refusals),
        refusal_accuracy=(
            round(len(correct_refusals) / len(unanswerable), 4) if unanswerable else 0.0
        ),
        hallucinations=len(unanswerable) - len(correct_refusals),
        latency_ms=latency_percentiles([outcome.latency_ms for outcome in outcomes]),
        tokens_per_second=_mean(
            [outcome.tokens_per_second for outcome in responded if outcome.tokens_per_second > 0]
        ),
    )

    for language in sorted({outcome.language for outcome in outcomes}):
        subset = [outcome for outcome in responded if outcome.language == language]
        unanswerable_subset = [outcome for outcome in unanswerable if outcome.language == language]
        report.by_language[language] = {
            "answered": float(len(subset)),
            "groundedness": _mean([outcome.groundedness for outcome in subset]),
            "citation_precision": _mean([outcome.citation_precision for outcome in subset]),
            "citation_recall": _mean([float(outcome.cited_gold) for outcome in subset]),
            "refusal_accuracy": (
                round(
                    sum(1 for outcome in unanswerable_subset if outcome.refused)
                    / len(unanswerable_subset),
                    4,
                )
                if unanswerable_subset
                else 0.0
            ),
        }
    return report

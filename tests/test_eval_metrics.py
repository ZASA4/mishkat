"""Evaluation metrics, checked against values you can verify by hand.

Every assertion here uses a number a reader can recompute — 1/log2(3) for a hit at
rank 2, 0.5 for MRR on a rank-2 hit — because a metric implementation nobody can check
by hand is a metric nobody should trust.
"""

from __future__ import annotations

import math

import pytest

from mishkat.schemas import (
    Answer,
    Citation,
    Language,
    Locator,
    LocatorKind,
    SourceKind,
)
from mishkat_eval.answer_metrics import (
    AnswerOutcome,
    citation_precision,
    citation_supported,
    cited_gold,
    groundedness,
    keyword_recall,
    score_answers,
)
from mishkat_eval.retrieval_metrics import (
    QueryOutcome,
    latency_percentiles,
    mean_reciprocal_rank,
    ndcg_at_k,
    recall_at_k,
    score_retrieval,
)


def outcome(
    rank: int | None, *, language: str = "en", question_id: str = "q", latency: float = 10.0
) -> QueryOutcome:
    """A query whose gold chunk sits at ``rank`` (1-based), or is missing."""
    retrieved = [f"chunk-{index}" for index in range(1, 11)]
    gold = retrieved[rank - 1] if rank is not None else "chunk-missing"
    return QueryOutcome(
        question_id=question_id,
        language=language,
        gold_chunk_id=gold,
        retrieved_chunk_ids=retrieved,
        latency_ms=latency,
    )


# ------------------------------------------------------------------------- rank


def test_rank_is_one_based_and_none_when_missing() -> None:
    assert outcome(1).rank == 1
    assert outcome(7).rank == 7
    assert outcome(None).rank is None


# ----------------------------------------------------------------------- recall


@pytest.mark.parametrize(("k", "expected"), [(1, 0.5), (3, 0.5), (5, 1.0), (10, 1.0)])
def test_recall_at_k(k: int, expected: float) -> None:
    """One gold at rank 1 and one at rank 5."""
    assert recall_at_k([outcome(1), outcome(5)], k) == expected


def test_recall_counts_a_miss_as_zero() -> None:
    assert recall_at_k([outcome(None)], 10) == 0.0


def test_recall_of_nothing_is_zero() -> None:
    assert recall_at_k([], 10) == 0.0


# -------------------------------------------------------------------------- MRR


def test_mrr_is_the_mean_reciprocal_rank() -> None:
    assert mean_reciprocal_rank([outcome(1)]) == 1.0
    assert mean_reciprocal_rank([outcome(2)]) == 0.5
    assert mean_reciprocal_rank([outcome(4)]) == 0.25
    assert mean_reciprocal_rank([outcome(1), outcome(4)]) == pytest.approx(0.625)


def test_mrr_treats_a_miss_as_zero() -> None:
    assert mean_reciprocal_rank([outcome(1), outcome(None)]) == 0.5
    assert mean_reciprocal_rank([]) == 0.0


# ------------------------------------------------------------------------- nDCG


def test_ndcg_of_a_perfect_ranking_is_one() -> None:
    assert ndcg_at_k([outcome(1), outcome(1)]) == 1.0


def test_ndcg_matches_the_closed_form() -> None:
    """With one relevant document, ideal DCG is 1, so nDCG = 1/log2(1+rank)."""
    assert ndcg_at_k([outcome(2)]) == pytest.approx(1 / math.log2(3))
    assert ndcg_at_k([outcome(5)]) == pytest.approx(1 / math.log2(6))


def test_ndcg_ignores_hits_past_the_cutoff() -> None:
    assert ndcg_at_k([outcome(9)], k=5) == 0.0
    assert ndcg_at_k([outcome(9)], k=10) > 0.0


def test_ndcg_of_a_miss_is_zero() -> None:
    assert ndcg_at_k([outcome(None)]) == 0.0
    assert ndcg_at_k([]) == 0.0


def test_ndcg_is_monotonic_in_rank() -> None:
    scores = [ndcg_at_k([outcome(rank)]) for rank in range(1, 11)]
    assert scores == sorted(scores, reverse=True)


# --------------------------------------------------------------------- latency


def test_latency_percentiles() -> None:
    stats = latency_percentiles([float(value) for value in range(1, 101)])
    assert stats["p50"] == pytest.approx(50.0, abs=1.0)
    assert stats["p95"] == pytest.approx(95.0, abs=1.0)
    assert stats["mean"] == pytest.approx(50.5)


def test_latency_percentiles_of_nothing() -> None:
    assert latency_percentiles([]) == {"p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0}


def test_latency_percentiles_of_one_sample() -> None:
    stats = latency_percentiles([42.0])
    assert stats["p50"] == stats["p95"] == stats["p99"] == 42.0


# ------------------------------------------------------------------ full report


def test_retrieval_report_breaks_down_by_language() -> None:
    outcomes = [
        outcome(1, language="en", question_id="e1"),
        outcome(3, language="en", question_id="e2"),
        outcome(1, language="ar", question_id="a1"),
        outcome(None, language="ar", question_id="a2"),
    ]
    report = score_retrieval(outcomes)

    assert report.queries == 4
    assert report.misses == 1
    assert report.recall["@1"] == 0.5  # ranks 1, 3, 1, miss
    assert set(report.by_language) == {"ar", "en"}
    assert report.by_language["en"]["recall_at_1"] == 0.5
    assert report.by_language["ar"]["recall_at_1"] == 0.5
    assert report.by_language["ar"]["ndcg_at_10"] == 0.5
    assert report.to_dict()["mrr"] == report.mrr


# -------------------------------------------------------------- answer metrics


def make_answer(text: str, quotes: list[str], *, context: list[str] | None = None) -> Answer:
    citations = [
        Citation(
            marker=index,
            chunk_id=f"chunk-{index}",
            doc_id="doc",
            source_path="x.md",
            title="T",
            source_kind=SourceKind.MARKDOWN,
            locator=Locator(kind=LocatorKind.PAGE, number=index),
            quote=quote,
            char_start=0,
            char_end=len(quote),
        )
        for index, quote in enumerate(quotes, start=1)
    ]
    return Answer(
        question="q",
        text=text,
        citations=citations,
        language=Language.ENGLISH,
    )


def test_groundedness_is_one_when_every_word_is_in_context() -> None:
    assert (
        groundedness(
            "gradient descent uses a learning rate",
            ["the gradient descent algorithm uses a learning rate alpha"],
        )
        == 1.0
    )


def test_groundedness_falls_when_the_answer_invents() -> None:
    score = groundedness(
        "gradient descent uses a learning rate of exactly seventeen bananas",
        ["gradient descent uses a learning rate alpha"],
    )
    assert 0.0 < score < 1.0


def test_groundedness_of_empty_inputs() -> None:
    assert groundedness("", ["context"]) == 0.0
    assert groundedness("answer", []) == 0.0


def test_citation_supported_uses_the_claim_not_the_whole_answer() -> None:
    assert citation_supported(
        "Adam uses a default learning rate of 0.001",
        "Adam's default learning rate is 0.001 and epsilon is 1e-8",
    )
    assert not citation_supported(
        "photosynthesis occurs in chloroplasts",
        "Adam's default learning rate is 0.001",
    )


def test_citation_precision_rewards_a_correctly_attached_marker() -> None:
    answer = make_answer(
        "Adam uses a default learning rate of 0.001. [1]",
        ["Adam's default learning rate is 0.001 and epsilon is 1e-8."],
    )
    assert citation_precision(answer) == 1.0


def test_citation_precision_catches_a_plausible_but_wrong_citation() -> None:
    """The common failure: right answer, neighbouring passage."""
    answer = make_answer(
        "Adam uses a default learning rate of 0.001. [1]",
        ["Self-attention computes a softmax over scaled dot products."],
    )
    assert citation_precision(answer) == 0.0


def test_citation_precision_with_two_markers_one_wrong() -> None:
    answer = make_answer(
        "Adam uses a learning rate of 0.001. [1] Attention scales by root d_k. [2]",
        [
            "Adam's default learning rate is 0.001.",
            "Photosynthesis happens inside chloroplasts.",
        ],
    )
    assert citation_precision(answer) == 0.5


def test_citation_precision_of_an_uncited_answer_is_zero() -> None:
    assert citation_precision(make_answer("no markers", [])) == 0.0


def test_cited_gold() -> None:
    answer = make_answer("Claim. [1]", ["some quote"])
    assert cited_gold(answer, "chunk-1") is True
    assert cited_gold(answer, "chunk-9") is False


def test_keyword_recall() -> None:
    assert keyword_recall("the learning rate is 0.001", ["learning", "rate"]) == 1.0
    assert keyword_recall("the learning rate", ["learning", "chloroplast"]) == 0.5
    assert keyword_recall("anything", []) == 0.0


# ------------------------------------------------------------- answer report


def make_outcome(**overrides: object) -> AnswerOutcome:
    payload: dict[str, object] = {
        "question_id": "q",
        "language": "en",
        "answerable": True,
        "refused": False,
        "groundedness": 0.9,
        "citation_precision": 1.0,
        "cited_gold": True,
        "total_citations": 1,
        "derived_citations": 0,
        "keyword_recall": 0.8,
        "latency_ms": 100.0,
        "tokens_per_second": 5.0,
    }
    payload.update(overrides)
    return AnswerOutcome(**payload)  # type: ignore[arg-type]


def test_answer_report_separates_refusal_from_hallucination() -> None:
    outcomes = [
        make_outcome(question_id="a1"),
        make_outcome(question_id="a2", refused=True),  # false refusal
        make_outcome(question_id="u1", answerable=False, refused=True),  # correct
        make_outcome(question_id="u2", answerable=False, refused=False),  # hallucination
    ]
    report = score_answers(outcomes)

    assert report.answered == 1
    assert report.false_refusals == 1
    assert report.false_refusal_rate == 0.5
    assert report.unanswerable_total == 2
    assert report.correct_refusals == 1
    assert report.refusal_accuracy == 0.5
    assert report.hallucinations == 1


def test_answer_report_tracks_the_derived_citation_share() -> None:
    outcomes = [
        make_outcome(question_id="a1", total_citations=2, derived_citations=1),
        make_outcome(question_id="a2", total_citations=2, derived_citations=0),
    ]
    assert score_answers(outcomes).derived_citation_share == 0.25


def test_answer_report_by_language() -> None:
    outcomes = [
        make_outcome(question_id="e1", language="en"),
        make_outcome(question_id="a1", language="ar", groundedness=0.5),
        make_outcome(question_id="u1", language="ar", answerable=False, refused=True),
    ]
    report = score_answers(outcomes)
    assert report.by_language["ar"]["groundedness"] == 0.5
    assert report.by_language["ar"]["refusal_accuracy"] == 1.0
    assert report.by_language["en"]["answered"] == 1.0


def test_answer_report_of_nothing_is_all_zeros() -> None:
    report = score_answers([])
    assert report.answered == 0
    assert report.refusal_accuracy == 0.0
    assert report.to_dict()["hallucinations"] == 0

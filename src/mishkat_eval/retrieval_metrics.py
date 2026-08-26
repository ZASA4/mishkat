"""Retrieval metrics: Recall@k, MRR and nDCG@10, with a per-language breakdown.

All four are computed from one ranked list per query, against a single gold chunk. The
single-gold design is what the dataset generator's uniqueness check exists to justify:
if two chunks answered a question equally well, Recall@1 would be penalising the
retriever for a defect in the dataset.

Two things here are deliberately not the naive version. Recall@k with one relevant
document is hit-rate, and is named as such in the docstring rather than dressed up.
nDCG uses binary gain with the standard log2(1+rank) discount, so the ideal DCG is
exactly 1 and nDCG collapses to 1/log2(1+rank) — which is stated explicitly, because a
metric nobody can recompute by hand is a metric nobody checks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from statistics import mean

#: The cut-offs reported by `make eval`.
RECALL_CUTOFFS: tuple[int, ...] = (1, 3, 5, 10)
NDCG_CUTOFF = 10


@dataclass(slots=True)
class QueryOutcome:
    """The retrieval result for one query, reduced to what the metrics need."""

    question_id: str
    language: str
    gold_chunk_id: str
    retrieved_chunk_ids: list[str]
    latency_ms: float = 0.0

    @property
    def rank(self) -> int | None:
        """1-based rank of the gold chunk, or None if it was not retrieved."""
        try:
            return self.retrieved_chunk_ids.index(self.gold_chunk_id) + 1
        except ValueError:
            return None


def recall_at_k(outcomes: list[QueryOutcome], k: int) -> float:
    """Fraction of queries whose gold chunk appears in the top ``k``.

    With exactly one relevant document per query this is hit-rate; it is called
    Recall@k because that is the name the literature and every comparable benchmark
    use for it.
    """
    if not outcomes:
        return 0.0
    hits = sum(1 for outcome in outcomes if (outcome.rank or math.inf) <= k)
    return hits / len(outcomes)


def mean_reciprocal_rank(outcomes: list[QueryOutcome]) -> float:
    """Mean of 1/rank over queries; a miss contributes zero."""
    if not outcomes:
        return 0.0
    return mean(1.0 / outcome.rank if outcome.rank else 0.0 for outcome in outcomes)


def ndcg_at_k(outcomes: list[QueryOutcome], k: int = NDCG_CUTOFF) -> float:
    """Normalised DCG at ``k`` with binary relevance.

    With one relevant document, ideal DCG is 1/log2(2) = 1, so nDCG for a query is
    exactly ``1/log2(1 + rank)`` when the gold chunk is inside ``k``, and 0 otherwise.
    """
    if not outcomes:
        return 0.0
    scores = []
    for outcome in outcomes:
        rank = outcome.rank
        scores.append(1.0 / math.log2(1 + rank) if rank is not None and rank <= k else 0.0)
    return mean(scores)


def latency_percentiles(values: list[float]) -> dict[str, float]:
    """p50 / p95 / p99 and the mean of a latency sample, in milliseconds."""
    if not values:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0}
    ordered = sorted(values)

    def percentile(fraction: float) -> float:
        index = min(round(fraction * (len(ordered) - 1)), len(ordered) - 1)
        return ordered[index]

    return {
        "p50": round(percentile(0.50), 2),
        "p95": round(percentile(0.95), 2),
        "p99": round(percentile(0.99), 2),
        "mean": round(mean(ordered), 2),
    }


@dataclass(slots=True)
class RetrievalReport:
    """Every retrieval number for one configuration."""

    queries: int = 0
    recall: dict[str, float] = field(default_factory=dict)
    mrr: float = 0.0
    ndcg_at_10: float = 0.0
    misses: int = 0
    latency_ms: dict[str, float] = field(default_factory=dict)
    by_language: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "queries": self.queries,
            "recall": self.recall,
            "mrr": self.mrr,
            "ndcg_at_10": self.ndcg_at_10,
            "misses": self.misses,
            "latency_ms": self.latency_ms,
            "by_language": self.by_language,
        }


def _core_metrics(outcomes: list[QueryOutcome]) -> dict[str, float]:
    return {
        **{f"recall_at_{k}": round(recall_at_k(outcomes, k), 4) for k in RECALL_CUTOFFS},
        "mrr": round(mean_reciprocal_rank(outcomes), 4),
        "ndcg_at_10": round(ndcg_at_k(outcomes), 4),
        "queries": float(len(outcomes)),
    }


def score_retrieval(outcomes: list[QueryOutcome]) -> RetrievalReport:
    """Compute the full retrieval report, overall and per language."""
    report = RetrievalReport(
        queries=len(outcomes),
        recall={f"@{k}": round(recall_at_k(outcomes, k), 4) for k in RECALL_CUTOFFS},
        mrr=round(mean_reciprocal_rank(outcomes), 4),
        ndcg_at_10=round(ndcg_at_k(outcomes), 4),
        misses=sum(1 for outcome in outcomes if outcome.rank is None),
        latency_ms=latency_percentiles([outcome.latency_ms for outcome in outcomes]),
    )
    for language in sorted({outcome.language for outcome in outcomes}):
        subset = [outcome for outcome in outcomes if outcome.language == language]
        report.by_language[language] = _core_metrics(subset)
    return report

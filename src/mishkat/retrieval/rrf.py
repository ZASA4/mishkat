"""Reciprocal Rank Fusion.

RRF combines ranked lists from retrievers whose scores are not comparable. A BM25
score of 14.2 and a cosine similarity of 0.81 live on different scales with different
distributions, and any attempt to normalise one against the other imports assumptions
that break the moment the corpus changes. RRF throws the scores away and keeps only the
ranks::

    score(d) = Σ over retrievers of  weight / (k + rank(d))

with ``k`` conventionally 60. The constant flattens the difference between the top
positions — rank 1 scores 1/61 and rank 2 scores 1/62 — so a document has to be highly
ranked by *more than one* retriever to win, which is exactly the behaviour that makes
hybrid retrieval robust.
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: The conventional RRF constant from Cormack et al. (2009).
DEFAULT_RRF_K = 60


@dataclass(slots=True)
class FusedResult:
    """One document's fused score, with the per-retriever ranks that produced it."""

    key: str
    score: float
    ranks: dict[str, int] = field(default_factory=dict)
    raw_scores: dict[str, float] = field(default_factory=dict)


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[tuple[str, float]]],
    *,
    k: int = DEFAULT_RRF_K,
    weights: dict[str, float] | None = None,
    limit: int | None = None,
) -> list[FusedResult]:
    """Fuse named ranked lists into one ranking.

    Args:
        ranked_lists: retriever name → ``[(key, score), ...]`` in descending relevance.
        k: the RRF constant. Larger values flatten the contribution of top ranks.
        weights: optional per-retriever multipliers, defaulting to 1.0 each.
        limit: keep only this many fused results.

    Returns:
        Fused results sorted by score descending, ties broken by key for determinism.
    """
    if k < 1:
        raise ValueError(f"the RRF constant k must be >= 1, got {k}")

    multipliers = weights or {}
    fused: dict[str, FusedResult] = {}

    for retriever, results in ranked_lists.items():
        weight = multipliers.get(retriever, 1.0)
        for rank, (key, raw_score) in enumerate(results, start=1):
            entry = fused.get(key)
            if entry is None:
                entry = FusedResult(key=key, score=0.0)
                fused[key] = entry
            entry.score += weight / (k + rank)
            entry.ranks[retriever] = rank
            entry.raw_scores[retriever] = raw_score

    ordered = sorted(fused.values(), key=lambda result: (-result.score, result.key))
    return ordered[:limit] if limit is not None else ordered

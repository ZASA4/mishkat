"""The ablation study: dense vs BM25 vs hybrid vs hybrid+reranker.

This is the project's headline result, so the design goal is that a sceptical reader
can reproduce it. Three things serve that:

* all four arms run through the *same* `HybridRetriever.search()` with only the mode
  changed, so nothing but the ablated component differs;
* every arm is scored on the whole answerable dataset, not a sample;
* latency is reported alongside quality, because "hybrid+rerank wins" is only half the
  story if it costs twenty times as much per query.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from mishkat.config import Settings, get_settings
from mishkat.observability import get_logger
from mishkat.retrieval.hybrid import HybridRetriever, RetrievalMode
from mishkat_eval.dataset import GoldenDataset
from mishkat_eval.retrieval_metrics import RetrievalReport
from mishkat_eval.runner import Evaluator
from mishkat_eval.systems import StageAccumulator, machine_profile

log = get_logger(__name__)

#: The four arms, in the order they appear in the published table.
ABLATION_MODES: tuple[RetrievalMode, ...] = (
    RetrievalMode.DENSE,
    RetrievalMode.LEXICAL,
    RetrievalMode.HYBRID,
    RetrievalMode.HYBRID_RERANK,
)

MODE_LABELS: dict[RetrievalMode, str] = {
    RetrievalMode.DENSE: "Dense only (BGE-M3)",
    RetrievalMode.LEXICAL: "BM25 only",
    RetrievalMode.HYBRID: "Hybrid (RRF)",
    RetrievalMode.HYBRID_RERANK: "Hybrid + reranker",
}


class AblationArm(BaseModel):
    """One configuration's results."""

    mode: str
    label: str
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    recall_at_10: float
    mrr: float
    ndcg_at_10: float
    ndcg_ar: float
    ndcg_en: float
    latency_p50_ms: float
    latency_p95_ms: float
    misses: int


class AblationResults(BaseModel):
    """The whole study, as committed to ``docs/benchmarks/``."""

    run_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    dataset: str
    dataset_counts: dict[str, int] = Field(default_factory=dict)
    corpus_chunks: int = 0
    embedding_model: str = ""
    reranker_model: str = ""
    machine: dict[str, Any] = Field(default_factory=machine_profile)
    arms: list[AblationArm] = Field(default_factory=list)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> AblationResults:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))

    @property
    def best(self) -> AblationArm | None:
        return max(self.arms, key=lambda arm: arm.ndcg_at_10) if self.arms else None


@dataclass(slots=True)
class ArmRun:
    """An arm's report before it is flattened for publication."""

    mode: RetrievalMode
    report: RetrievalReport
    stages: dict[str, dict[str, float]] = field(default_factory=dict)


def _to_arm(mode: RetrievalMode, report: RetrievalReport) -> AblationArm:
    by_language = report.by_language
    return AblationArm(
        mode=mode.value,
        label=MODE_LABELS[mode],
        recall_at_1=report.recall.get("@1", 0.0),
        recall_at_3=report.recall.get("@3", 0.0),
        recall_at_5=report.recall.get("@5", 0.0),
        recall_at_10=report.recall.get("@10", 0.0),
        mrr=report.mrr,
        ndcg_at_10=report.ndcg_at_10,
        ndcg_ar=by_language.get("ar", {}).get("ndcg_at_10", 0.0),
        ndcg_en=by_language.get("en", {}).get("ndcg_at_10", 0.0),
        latency_p50_ms=report.latency_ms.get("p50", 0.0),
        latency_p95_ms=report.latency_ms.get("p95", 0.0),
        misses=report.misses,
    )


def run_ablation(
    dataset: GoldenDataset,
    settings: Settings | None = None,
    *,
    top_k: int = 10,
) -> AblationResults:
    """Run all four arms over the whole answerable dataset."""
    config = settings or get_settings()
    retriever = HybridRetriever(config)
    evaluator = Evaluator(config, retriever=retriever)

    results = AblationResults(
        dataset=dataset.name,
        dataset_counts=dataset.counts(),
        corpus_chunks=dataset.corpus_chunk_count,
        embedding_model=retriever.embedder.name,
        reranker_model=config.reranker_model if config.rerank_enabled else "bypassed",
    )

    # Warm every model before the first timed query, so the cost of loading weights is
    # not charged to whichever arm happens to run first.
    retriever.search(dataset.answerable[0].question, top_k=top_k, mode=RetrievalMode.HYBRID_RERANK)

    for mode in ABLATION_MODES:
        stages = StageAccumulator()
        report, _ = evaluator.evaluate_retrieval(dataset, mode=mode, top_k=top_k, stages=stages)
        results.arms.append(_to_arm(mode, report))
        log.info(
            "ablation.arm",
            mode=mode.value,
            ndcg_at_10=report.ndcg_at_10,
            recall_at_1=report.recall.get("@1"),
            p50_ms=report.latency_ms.get("p50"),
        )

    return results

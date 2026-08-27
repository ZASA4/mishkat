"""The evaluation runner: dataset in, a full scored report out.

One pass over the dataset produces every number the project claims. Retrieval is
evaluated on every answerable question; answer quality is evaluated on a sample,
because generation on a local 7B model costs ~8 s per question and a 90-question
answer pass would take twenty minutes. The sample size is recorded in the results file
so nobody has to guess how many answers a groundedness figure came from.
"""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from mishkat.config import Settings, get_settings
from mishkat.generation.answer import AnswerEngine
from mishkat.index.builder import load_manifest
from mishkat.observability import Trace, bind_trace, get_logger
from mishkat.retrieval.hybrid import HybridRetriever, RetrievalMode
from mishkat_eval.answer_metrics import (
    AnswerOutcome,
    AnswerReport,
    citation_precision,
    cited_gold,
    groundedness,
    keyword_recall,
    score_answers,
)
from mishkat_eval.dataset import GoldenDataset, GoldenRecord
from mishkat_eval.retrieval_metrics import QueryOutcome, RetrievalReport, score_retrieval
from mishkat_eval.systems import (
    StageAccumulator,
    SystemsReport,
    current_rss_mb,
    machine_profile,
    timed,
    watch_memory,
)

log = get_logger(__name__)

#: How many answerable questions get a generated answer by default. Generation is the
#: expensive half; retrieval is always scored on the whole set.
DEFAULT_ANSWER_SAMPLE = 24
#: Fixed seed so two runs sample the same questions and are therefore comparable.
ANSWER_SAMPLE_SEED = 20260826
#: Emit a progress line every N items. A run over 119 questions with generation takes
#: ~16 minutes on this hardware, and a run you cannot watch is a run you cannot tell
#: apart from a hang — which is exactly what happened the first time this was executed.
PROGRESS_EVERY = 10


def _log_progress(event: str, done: int, total: int, started: float, **extra: Any) -> None:
    """Report position, rate and a projected finish time for a long phase."""
    elapsed = time.perf_counter() - started
    rate = done / elapsed if elapsed > 0 else 0.0
    remaining = (total - done) / rate if rate > 0 else 0.0
    log.info(
        f"{event}.progress",
        done=done,
        of=total,
        percent=f"{done / total:.0%}",
        per_item_s=round(1 / rate, 2) if rate > 0 else 0.0,
        eta_s=round(remaining),
        **extra,
    )


class EvalResults(BaseModel):
    """The committed shape of ``evals/results/latest.json``."""

    run_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    dataset: str
    dataset_counts: dict[str, int] = Field(default_factory=dict)
    dataset_mean_ambiguity: float = 0.0
    mode: str
    smoke: bool = False
    answer_sample_size: int = 0
    #: How many answerable questions were excluded because their gold chunk is absent
    #: from the index. Non-zero means the run scored a *subset*; the number is recorded
    #: so a shrinking benchmark can never masquerade as an improving one.
    skipped_questions: int = 0
    retrieval: dict[str, Any] = Field(default_factory=dict)
    answers: dict[str, Any] = Field(default_factory=dict)
    systems: dict[str, Any] = Field(default_factory=dict)

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> EvalResults:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))

    @property
    def ndcg_at_10(self) -> float:
        return float(self.retrieval.get("ndcg_at_10", 0.0))


@dataclass(slots=True)
class EvalRun:
    """The in-memory result of one evaluation."""

    retrieval: RetrievalReport
    answers: AnswerReport
    systems: SystemsReport
    answer_sample_size: int = 0
    per_query: list[dict[str, Any]] = field(default_factory=list)
    #: Questions excluded because their gold chunk is not in the index.
    skipped_question_ids: list[str] = field(default_factory=list)


class Evaluator:
    """Runs the harness."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        retriever: HybridRetriever | None = None,
        engine: AnswerEngine | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._retriever = retriever or HybridRetriever(self._settings)
        self._engine = engine

    @property
    def engine(self) -> AnswerEngine:
        if self._engine is None:
            self._engine = AnswerEngine(self._settings, retriever=self._retriever)
        return self._engine

    # -------------------------------------------------------------------- retrieval

    def indexed_chunk_ids(self) -> set[str]:
        """Every chunk id currently in the index."""
        return {chunk.chunk_id for chunk in self._retriever.store.all_chunks()}

    def applicable(self, dataset: GoldenDataset) -> tuple[list[GoldenRecord], list[str]]:
        """Split the answerable questions into those the index can answer, and the rest.

        A question whose gold chunk is not in the index cannot be retrieved by any
        retriever, so scoring it measures the *corpus* rather than the ranking. That
        matters concretely: CI installs no ML extras, so it cannot transcribe the two
        audio lectures, and its index has 67 chunks where a full local build has 71.
        Comparing a 71-chunk score against a 67-chunk one is comparing two different
        benchmarks and calling the difference a regression.

        The skipped ids are returned rather than swallowed, and the count is written into
        the results file, so a shrinking question set is visible instead of silently
        flattering or punishing the score.
        """
        present = self.indexed_chunk_ids()
        keep = [record for record in dataset.answerable if record.gold_chunk_id in present]
        dropped = [
            record.question_id
            for record in dataset.answerable
            if record.gold_chunk_id not in present
        ]
        return keep, dropped

    def evaluate_retrieval(
        self,
        dataset: GoldenDataset,
        *,
        mode: RetrievalMode,
        top_k: int = 10,
        stages: StageAccumulator | None = None,
        records: list[GoldenRecord] | None = None,
    ) -> tuple[RetrievalReport, list[QueryOutcome]]:
        """Score retrieval over the answerable questions.

        ``records`` overrides the question set, which is how the caller passes the
        subset whose gold chunks are actually present in the index.
        """
        answerable = records if records is not None else dataset.answerable
        outcomes: list[QueryOutcome] = []
        total = len(answerable)
        started = time.perf_counter()
        for position, record in enumerate(answerable, start=1):
            with bind_trace("eval.retrieve", question_id=record.question_id) as trace:
                hits, elapsed_ms = self._retriever.timed_search(
                    record.question, top_k=top_k, mode=mode, trace=trace
                )
            if stages is not None:
                stages.add_trace(trace)
            if position % PROGRESS_EVERY == 0 or position == total:
                _log_progress("eval.retrieval", position, total, started, mode=mode.value)
            outcomes.append(
                QueryOutcome(
                    question_id=record.question_id,
                    language=record.language,
                    gold_chunk_id=record.gold_chunk_id,
                    retrieved_chunk_ids=[hit.chunk.chunk_id for hit in hits],
                    latency_ms=elapsed_ms,
                )
            )
        return score_retrieval(outcomes), outcomes

    # ---------------------------------------------------------------------- answers

    async def _score_one_answer(
        self, record: GoldenRecord, mode: RetrievalMode, trace: Trace
    ) -> AnswerOutcome:
        answer = await self.engine.answer(record.question, mode=mode, trace=trace)
        context = [hit.chunk.text for hit in answer.retrieved]
        return AnswerOutcome(
            question_id=record.question_id,
            language=record.language,
            answerable=record.is_answerable,
            refused=answer.refused,
            groundedness=round(groundedness(answer.text, context), 4),
            citation_precision=round(citation_precision(answer), 4),
            cited_gold=cited_gold(answer, record.gold_chunk_id) if record.is_answerable else False,
            derived_citations=sum(1 for citation in answer.citations if citation.derived),
            total_citations=len(answer.citations),
            keyword_recall=round(keyword_recall(answer.text, record.answer_keywords), 4),
            latency_ms=round(trace.total_ms, 2),
            completion_tokens=answer.usage.completion_tokens,
            tokens_per_second=round(answer.usage.tokens_per_second, 2),
        )

    async def evaluate_answers(
        self,
        dataset: GoldenDataset,
        *,
        mode: RetrievalMode,
        sample_size: int = DEFAULT_ANSWER_SAMPLE,
        stages: StageAccumulator | None = None,
    ) -> tuple[AnswerReport, list[AnswerOutcome]]:
        """Score generated answers on a stratified sample, plus every unanswerable question.

        The sample is stratified by language and drawn with a fixed seed, so two runs
        score the same questions and their numbers can be compared directly. Every
        unanswerable question is always included — refusal accuracy over a *sample* of
        ten questions would be meaningless.
        """
        rng = random.Random(ANSWER_SAMPLE_SEED)
        applicable, _ = self.applicable(dataset)
        selected: list[GoldenRecord] = []
        for language in ("ar", "en"):
            pool = [record for record in applicable if record.language == language]
            rng.shuffle(pool)
            selected.extend(pool[: max(sample_size // 2, 1)])
        selected.extend(dataset.unanswerable)

        outcomes: list[AnswerOutcome] = []
        started = time.perf_counter()
        for position, record in enumerate(selected, start=1):
            with bind_trace("eval.answer", question_id=record.question_id) as trace:
                outcomes.append(await self._score_one_answer(record, mode, trace))
            if stages is not None:
                stages.add_trace(trace)
            if position % PROGRESS_EVERY == 0 or position == len(selected):
                _log_progress("eval.answers", position, len(selected), started)

        answerable_sampled = sum(1 for record in selected if record.is_answerable)
        return score_answers(outcomes), outcomes[:answerable_sampled]

    # ------------------------------------------------------------------------- run

    async def run(
        self,
        dataset: GoldenDataset,
        *,
        mode: RetrievalMode = RetrievalMode.HYBRID_RERANK,
        top_k: int = 10,
        answer_sample: int = DEFAULT_ANSWER_SAMPLE,
        skip_answers: bool = False,
    ) -> EvalRun:
        """Run the whole harness and return every report."""
        stages = StageAccumulator()
        baseline_rss = current_rss_mb()

        applicable, skipped = self.applicable(dataset)
        if skipped:
            log.warning(
                "eval.questions_skipped",
                skipped=len(skipped),
                of=len(dataset.answerable),
                reason="gold chunk is not in the index",
                examples=skipped[:5],
            )

        with watch_memory() as memory, timed() as wall:
            retrieval, query_outcomes = self.evaluate_retrieval(
                dataset, mode=mode, top_k=top_k, stages=stages, records=applicable
            )
            memory.sample()

            answers: AnswerReport
            answer_outcomes: list[AnswerOutcome]
            if skip_answers:
                answers, answer_outcomes = AnswerReport(), []
                sample_size = 0
            else:
                answers, answer_outcomes = await self.evaluate_answers(
                    dataset, mode=mode, sample_size=answer_sample, stages=stages
                )
                sample_size = len(answer_outcomes)
            memory.sample()

        manifest = load_manifest(self._settings)
        systems = SystemsReport(
            machine=machine_profile(),
            peak_rss_mb=memory.peak_mb,
            peak_accelerator_mb=memory.peak_accelerator_mb,
            peak_process_total_mb=memory.peak_total_mb,
            peak_system_memory_gb=memory.peak_system_gb,
            baseline_rss_mb=baseline_rss,
            index_build_seconds=manifest.build_seconds if manifest else 0.0,
            index_chunk_count=manifest.chunk_count if manifest else 0,
            embedding_model=manifest.embedding_model if manifest else "",
            llm_model=self.engine.llm.model if not skip_answers else "",
            stage_latency_ms=stages.report(),
            tokens_per_second=answers.tokens_per_second,
            wall_clock_seconds=wall[0],
        )

        per_query = [
            {
                "question_id": outcome.question_id,
                "language": outcome.language,
                "gold_rank": outcome.rank,
                "latency_ms": round(outcome.latency_ms, 2),
            }
            for outcome in query_outcomes
        ]

        return EvalRun(
            retrieval=retrieval,
            answers=answers,
            systems=systems,
            answer_sample_size=sample_size,
            per_query=per_query,
            skipped_question_ids=skipped,
        )

    async def aclose(self) -> None:
        if self._engine is not None:
            await self._engine.aclose()


def to_results(
    run: EvalRun, dataset: GoldenDataset, *, mode: RetrievalMode, smoke: bool
) -> EvalResults:
    """Package an in-memory run as the committed JSON shape."""
    return EvalResults(
        dataset=dataset.name,
        dataset_counts=dataset.counts(),
        dataset_mean_ambiguity=dataset.mean_ambiguity,
        mode=mode.value,
        smoke=smoke,
        answer_sample_size=run.answer_sample_size,
        skipped_questions=len(run.skipped_question_ids),
        retrieval=run.retrieval.to_dict(),
        answers=run.answers.to_dict(),
        systems=run.systems.to_dict(),
    )


def run_eval_sync(
    dataset: GoldenDataset,
    settings: Settings | None = None,
    *,
    mode: RetrievalMode = RetrievalMode.HYBRID_RERANK,
    top_k: int = 10,
    answer_sample: int = DEFAULT_ANSWER_SAMPLE,
    skip_answers: bool = False,
) -> EvalRun:
    """Synchronous wrapper used by the CLI."""

    async def go() -> EvalRun:
        evaluator = Evaluator(settings)
        try:
            return await evaluator.run(
                dataset,
                mode=mode,
                top_k=top_k,
                answer_sample=answer_sample,
                skip_answers=skip_answers,
            )
        finally:
            await evaluator.aclose()

    return asyncio.run(go())


@dataclass(slots=True)
class BaselineDiff:
    """The comparison `make eval` prints and CI gates on."""

    metric: str
    baseline: float
    current: float

    @property
    def delta(self) -> float:
        return round(self.current - self.baseline, 4)

    @property
    def relative(self) -> float:
        if self.baseline == 0:
            return 0.0
        return round((self.current - self.baseline) / self.baseline, 4)


def diff_against_baseline(current: EvalResults, baseline: EvalResults) -> list[BaselineDiff]:
    """Compare the headline metrics of two runs."""
    diffs: list[BaselineDiff] = []
    for key in ("ndcg_at_10", "mrr"):
        diffs.append(
            BaselineDiff(
                metric=f"retrieval.{key}",
                baseline=float(baseline.retrieval.get(key, 0.0)),
                current=float(current.retrieval.get(key, 0.0)),
            )
        )
    for cutoff in ("@1", "@3", "@5", "@10"):
        diffs.append(
            BaselineDiff(
                metric=f"retrieval.recall{cutoff}",
                baseline=float(baseline.retrieval.get("recall", {}).get(cutoff, 0.0)),
                current=float(current.retrieval.get("recall", {}).get(cutoff, 0.0)),
            )
        )
    for key in ("groundedness", "citation_precision", "refusal_accuracy"):
        diffs.append(
            BaselineDiff(
                metric=f"answers.{key}",
                baseline=float(baseline.answers.get(key, 0.0)),
                current=float(current.answers.get(key, 0.0)),
            )
        )
    return diffs

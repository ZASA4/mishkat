"""The evaluation runner, ablation and reporting, end to end on the test index.

Everything here runs against the deterministic embedder and the echo provider, so the
harness itself is under test rather than the model's mood.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mishkat.config import Settings
from mishkat.generation.answer import AnswerEngine
from mishkat.index.embeddings import HashingEmbedder
from mishkat.llm.echo import EchoProvider
from mishkat.retrieval.hybrid import HybridRetriever, RetrievalMode
from mishkat_eval.ablation import ABLATION_MODES, MODE_LABELS, AblationResults, run_ablation
from mishkat_eval.dataset import GoldenDataset, GoldenRecord, QuestionKind
from mishkat_eval.report import (
    format_ablation_document,
    format_ablation_table,
    format_diff,
    format_eval_summary,
    render_ablation_chart,
)
from mishkat_eval.runner import (
    EvalResults,
    Evaluator,
    diff_against_baseline,
    to_results,
)
from mishkat_eval.systems import (
    StageAccumulator,
    current_rss_mb,
    machine_profile,
    timed,
    watch_memory,
)


@pytest.fixture
def evaluator(indexed: Settings) -> Evaluator:
    retriever = HybridRetriever(indexed, embedder=HashingEmbedder())
    engine = AnswerEngine(indexed, retriever=retriever, llm=EchoProvider(indexed))
    return Evaluator(indexed, retriever=retriever, engine=engine)


@pytest.fixture
def dataset(indexed: Settings) -> GoldenDataset:
    """A small golden set built from the actual test index, so gold ids are real."""
    from mishkat.index.vectorstore import LanceVectorStore

    store = LanceVectorStore(indexed.lance_dir, HashingEmbedder().dimension)
    chunks = store.all_chunks()
    adam = next(chunk for chunk in chunks if "0.999" in chunk.text)
    clusters = next(chunk for chunk in chunks if "المتوسطات" in chunk.text)
    attention = next(chunk for chunk in chunks if "square root of d_k" in chunk.text)

    def record(index: int, question: str, language: str, chunk: object, keywords: list[str]):  # type: ignore[no-untyped-def]
        return GoldenRecord(
            question_id=f"q-{index:03d}",
            question=question,
            language=language,
            kind=QuestionKind.FACTUAL,
            gold_chunk_id=chunk.chunk_id,  # type: ignore[attr-defined]
            gold_doc_id=chunk.doc_id,  # type: ignore[attr-defined]
            gold_source_path=chunk.source_path,  # type: ignore[attr-defined]
            gold_locator=chunk.locator.label,  # type: ignore[attr-defined]
            gold_span=chunk.text,  # type: ignore[attr-defined]
            reference_answer="reference",
            answer_keywords=keywords,
        )

    return GoldenDataset(
        name="test-set",
        corpus_dir=str(indexed.corpus_dir),
        corpus_chunk_count=len(chunks),
        records=[
            record(
                1, "what decay does Adam use for its second moment", "en", adam, ["adam", "0.999"]
            ),
            record(2, "why divide by the square root of d_k", "en", attention, ["softmax"]),
            record(3, "ما هي خوارزمية المتوسطات-ك", "ar", clusters, ["المتوسطات"]),
            GoldenRecord(
                question_id="u-001",
                question="What is the atomic mass of ununoctium?",
                language="en",
                kind=QuestionKind.UNANSWERABLE,
            ),
            GoldenRecord(
                question_id="u-002",
                question="من فاز بكأس العالم عام 1998؟",
                language="ar",
                kind=QuestionKind.UNANSWERABLE,
            ),
        ],
    )


# --------------------------------------------------------------------- retrieval


def test_evaluate_retrieval_scores_every_answerable_question(
    evaluator: Evaluator, dataset: GoldenDataset
) -> None:
    report, outcomes = evaluator.evaluate_retrieval(dataset, mode=RetrievalMode.HYBRID)
    assert report.queries == 3
    assert len(outcomes) == 3
    assert 0.0 <= report.ndcg_at_10 <= 1.0
    assert set(report.by_language) == {"ar", "en"}
    assert all(outcome.latency_ms > 0 for outcome in outcomes)


def test_retrieval_finds_the_gold_chunk_on_this_corpus(
    evaluator: Evaluator, dataset: GoldenDataset
) -> None:
    """A sanity floor: on four documents the hashing embedder should not miss."""
    report, _ = evaluator.evaluate_retrieval(dataset, mode=RetrievalMode.HYBRID)
    assert report.recall["@10"] == 1.0


def test_stage_accumulator_collects_traces(evaluator: Evaluator, dataset: GoldenDataset) -> None:
    stages = StageAccumulator()
    evaluator.evaluate_retrieval(dataset, mode=RetrievalMode.HYBRID, stages=stages)
    report = stages.report()
    assert "retrieve.dense" in report
    assert "total" in report
    assert report["retrieve.dense"]["calls"] == 3.0


# ----------------------------------------------------------------------- answers


async def test_evaluate_answers_covers_every_unanswerable_question(
    evaluator: Evaluator, dataset: GoldenDataset
) -> None:
    report, outcomes = await evaluator.evaluate_answers(
        dataset, mode=RetrievalMode.HYBRID, sample_size=4
    )
    assert report.unanswerable_total == 2  # never sampled
    assert report.answered >= 1
    assert 0.0 <= report.groundedness <= 1.0
    assert 0.0 <= report.refusal_accuracy <= 1.0
    assert outcomes


async def test_answer_sampling_is_deterministic(
    evaluator: Evaluator, dataset: GoldenDataset
) -> None:
    """Two runs must score the same questions, or their numbers are not comparable."""
    first, _ = await evaluator.evaluate_answers(dataset, mode=RetrievalMode.HYBRID, sample_size=2)
    second, _ = await evaluator.evaluate_answers(dataset, mode=RetrievalMode.HYBRID, sample_size=2)
    assert first.answered == second.answered
    assert first.groundedness == second.groundedness


async def test_refusal_is_measured_on_the_unanswerable_questions(
    evaluator: Evaluator, dataset: GoldenDataset
) -> None:
    report, _ = await evaluator.evaluate_answers(dataset, mode=RetrievalMode.HYBRID, sample_size=2)
    assert report.correct_refusals + report.hallucinations == 2


# --------------------------------------------------------------------------- run


async def test_full_run_produces_every_report(evaluator: Evaluator, dataset: GoldenDataset) -> None:
    run = await evaluator.run(dataset, mode=RetrievalMode.HYBRID, answer_sample=2)
    assert run.retrieval.queries == 3
    assert run.systems.peak_rss_mb > 0
    assert run.systems.wall_clock_seconds > 0
    assert run.systems.stage_latency_ms
    assert run.per_query and run.per_query[0]["question_id"]


async def test_skip_answers_runs_retrieval_only(
    evaluator: Evaluator, dataset: GoldenDataset
) -> None:
    run = await evaluator.run(dataset, mode=RetrievalMode.HYBRID, skip_answers=True)
    assert run.retrieval.queries == 3
    assert run.answers.answered == 0
    assert run.answer_sample_size == 0


async def test_results_round_trip_through_json(
    evaluator: Evaluator, dataset: GoldenDataset, tmp_path: Path
) -> None:
    run = await evaluator.run(dataset, mode=RetrievalMode.HYBRID, answer_sample=2)
    results = to_results(run, dataset, mode=RetrievalMode.HYBRID, smoke=False)
    path = results.save(tmp_path / "latest.json")

    restored = EvalResults.load(path)
    assert restored.mode == "hybrid"
    assert restored.dataset == "test-set"
    assert restored.ndcg_at_10 == results.ndcg_at_10
    assert json.loads(path.read_text(encoding="utf-8"))["retrieval"]["queries"] == 3


# -------------------------------------------------------------------- baselines


def make_results(ndcg: float, recall_1: float = 0.5) -> EvalResults:
    return EvalResults(
        dataset="d",
        mode="hybrid",
        retrieval={"ndcg_at_10": ndcg, "mrr": ndcg, "recall": {"@1": recall_1}},
        answers={"groundedness": 0.9, "citation_precision": 0.8, "refusal_accuracy": 1.0},
    )


def test_diff_reports_every_headline_metric() -> None:
    diffs = diff_against_baseline(make_results(0.80), make_results(0.75))
    metrics = {diff.metric for diff in diffs}
    assert "retrieval.ndcg_at_10" in metrics
    assert "retrieval.recall@1" in metrics
    assert "answers.refusal_accuracy" in metrics

    ndcg = next(diff for diff in diffs if diff.metric == "retrieval.ndcg_at_10")
    assert ndcg.delta == pytest.approx(0.05)
    assert ndcg.relative == pytest.approx(0.0667, abs=1e-3)


def test_diff_handles_a_zero_baseline() -> None:
    diffs = diff_against_baseline(make_results(0.5), make_results(0.0))
    assert next(d for d in diffs if d.metric == "retrieval.ndcg_at_10").relative == 0.0


def test_format_diff_renders_a_table() -> None:
    text = format_diff(diff_against_baseline(make_results(0.7), make_results(0.8)))
    assert "retrieval.ndcg_at_10" in text
    assert "▼" in text


# -------------------------------------------------------------------- ablation


def test_ablation_runs_all_four_arms(indexed: Settings, dataset: GoldenDataset) -> None:
    results = run_ablation(dataset, indexed, top_k=5)
    assert [arm.mode for arm in results.arms] == [mode.value for mode in ABLATION_MODES]
    assert all(
        arm.label == MODE_LABELS[mode]
        for arm, mode in zip(results.arms, ABLATION_MODES, strict=True)
    )
    assert all(0.0 <= arm.ndcg_at_10 <= 1.0 for arm in results.arms)
    assert results.best is not None


def test_ablation_records_the_machine_and_models(indexed: Settings, dataset: GoldenDataset) -> None:
    """A latency number with no hardware attached means nothing."""
    results = run_ablation(dataset, indexed, top_k=5)
    assert results.embedding_model == "hash-test"
    assert results.machine["device"] in {"cpu", "mps", "cuda"}
    assert results.machine["total_memory_gb"] > 0


def test_ablation_round_trips_and_renders(
    indexed: Settings, dataset: GoldenDataset, tmp_path: Path
) -> None:
    results = run_ablation(dataset, indexed, top_k=5)
    path = results.save(tmp_path / "ablation.json")
    restored = AblationResults.load(path)
    assert len(restored.arms) == 4

    table = format_ablation_table(restored)
    assert "| Configuration |" in table
    assert "Hybrid + reranker" in table
    assert table.count("\n") >= 6

    document = format_ablation_document(restored)
    assert "# Retrieval ablation" in document
    assert "![Ablation chart](ablation.png)" in document
    assert "hash-test" in document


def test_ablation_chart_is_written(
    indexed: Settings, dataset: GoldenDataset, tmp_path: Path
) -> None:
    results = run_ablation(dataset, indexed, top_k=5)
    chart = render_ablation_chart(results, tmp_path / "ablation.png")
    assert chart.is_file()
    assert chart.stat().st_size > 10_000  # a real chart, not a blank canvas


# --------------------------------------------------------------------- systems


def test_machine_profile_identifies_the_machine() -> None:
    profile = machine_profile()
    assert profile["platform"]
    assert profile["device"] in {"cpu", "mps", "cuda"}
    assert isinstance(profile["total_memory_gb"], float)


def test_current_rss_is_positive() -> None:
    assert current_rss_mb() > 0


def test_watch_memory_records_a_peak() -> None:
    with watch_memory() as memory:
        ballast = [0] * 2_000_000
        memory.sample()
        del ballast
    assert memory.peak_mb >= memory.start_mb
    assert memory.delta_mb >= 0
    assert memory.peak_system_gb > 0
    assert memory.peak_total_mb >= memory.peak_mb


def test_accelerator_memory_is_reported_separately_from_rss() -> None:
    """On Apple Silicon, model weights live in unified memory and never appear in RSS.

    Reporting RSS alone produced a "peak memory" of 188 MB for a process holding BGE-M3
    and a 568M cross-encoder, which is not a small number — it is a wrong one.
    """
    from mishkat_eval.systems import accelerator_memory_mb, system_memory_used_gb

    assert accelerator_memory_mb() >= 0.0
    assert system_memory_used_gb() > 0.0


def test_timed_measures_a_block() -> None:
    with timed() as elapsed:
        sum(range(100_000))
    assert elapsed[0] >= 0


def test_stage_accumulator_manual_add() -> None:
    stages = StageAccumulator()
    stages.add("custom", 12.0)
    stages.add("custom", 18.0)
    report = stages.report()
    assert report["custom"]["calls"] == 2.0
    assert report["custom"]["mean"] == 15.0


# ----------------------------------------------------------------- summary text


async def test_eval_summary_mentions_every_headline_number(
    evaluator: Evaluator, dataset: GoldenDataset
) -> None:
    run = await evaluator.run(dataset, mode=RetrievalMode.HYBRID, answer_sample=2)
    text = format_eval_summary(to_results(run, dataset, mode=RetrievalMode.HYBRID, smoke=False))
    for expected in (
        "Recall@1/3/5/10",
        "nDCG@10",
        "groundedness",
        "citation precision",
        "refusal accuracy",
        "latency by stage",
        "peak memory",
        "process+accelerator",
        "machine",
    ):
        assert expected in text, expected


# ------------------------------------------- gold-chunk presence (regression)


def test_applicable_excludes_questions_whose_gold_chunk_is_missing(
    evaluator: Evaluator, dataset: GoldenDataset
) -> None:
    """CI has no ML extras, so it cannot transcribe audio and its index is smaller.

    Scoring a question whose gold chunk is absent measures the corpus, not the ranking —
    and comparing a 71-chunk score against a 67-chunk one and calling the difference a
    regression is exactly the false alarm this filter prevents.
    """
    ghost = GoldenRecord(
        question_id="q-ghost",
        question="a question about a chunk that is not indexed",
        language="en",
        kind=QuestionKind.FACTUAL,
        gold_chunk_id="doc-not-in-index:0000",
        gold_doc_id="doc-not-in-index",
        gold_source_path="sample_docs/absent.md",
        gold_locator="p. 1",
        gold_span="text",
        reference_answer="answer",
        answer_keywords=["absent"],
    )
    widened = dataset.model_copy(update={"records": [*dataset.records, ghost]})

    applicable, skipped = evaluator.applicable(widened)
    assert skipped == ["q-ghost"]
    assert len(applicable) == len(dataset.answerable)
    assert all(record.question_id != "q-ghost" for record in applicable)


async def test_a_skipped_question_is_counted_in_the_results(
    evaluator: Evaluator, dataset: GoldenDataset
) -> None:
    """The count is recorded so a shrinking benchmark cannot look like an improving one."""
    ghost = GoldenRecord(
        question_id="q-ghost",
        question="unindexed",
        language="ar",
        kind=QuestionKind.FACTUAL,
        gold_chunk_id="nope:0000",
        gold_doc_id="nope",
        gold_source_path="x.md",
        gold_locator="p. 1",
        gold_span="text",
        reference_answer="a",
        answer_keywords=["k"],
    )
    widened = dataset.model_copy(update={"records": [*dataset.records, ghost]})

    run = await evaluator.run(widened, mode=RetrievalMode.HYBRID, skip_answers=True)
    results = to_results(run, widened, mode=RetrievalMode.HYBRID, smoke=True)
    assert results.skipped_questions == 1
    assert run.retrieval.queries == len(dataset.answerable)


def test_diff_warns_when_the_two_runs_scored_different_question_sets() -> None:
    text = format_diff(
        diff_against_baseline(make_results(0.9), make_results(0.9)),
        skipped=10,
        baseline_skipped=0,
    )
    assert "different question sets" in text
    assert "not a like-for-like" in text

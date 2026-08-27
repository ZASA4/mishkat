"""``mishkat-eval`` — the evaluation harness CLI."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

from mishkat.config import get_settings
from mishkat.observability import configure_logging
from mishkat.retrieval.hybrid import RetrievalMode
from mishkat_eval.ablation import run_ablation
from mishkat_eval.dataset import GoldenDataset, check_integrity
from mishkat_eval.generate import build_dataset_sync, write_rejections
from mishkat_eval.report import (
    format_ablation_document,
    format_diff,
    format_eval_summary,
    render_ablation_chart,
)
from mishkat_eval.runner import (
    DEFAULT_ANSWER_SAMPLE,
    EvalResults,
    diff_against_baseline,
    run_eval_sync,
    to_results,
)

app = typer.Typer(
    name="mishkat-eval",
    help="Evaluate Mishkat's retrieval and answer quality.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()

DEFAULT_DATASET = Path("evals/datasets/course-qa-v1.json")


@app.callback()
def main_callback(
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Debug logging.")] = False,
) -> None:
    """Configure logging before any command runs."""
    settings = get_settings()
    configure_logging(level="DEBUG" if verbose else settings.log_level)


@app.command("build-dataset")
def build_dataset(
    corpus: Annotated[Path, typer.Option("--corpus", help="Corpus to generate from.")] = Path(
        "sample_docs"
    ),
    output: Annotated[Path, typer.Option("--output")] = DEFAULT_DATASET,
    questions_per_chunk: Annotated[int, typer.Option("--per-chunk", min=1, max=5)] = 2,
    only_language: Annotated[
        str, typer.Option("--only-language", help="Restrict generation to 'ar' or 'en'.")
    ] = "",
    append: Annotated[
        bool,
        typer.Option(
            "--append/--replace",
            help="Merge into the existing dataset at --output instead of replacing it.",
        ),
    ] = False,
) -> None:
    """Generate the golden dataset from the corpus and verify every question.

    ``--only-language ar --append`` runs a supplementary pass: it visits the Arabic
    chunks carrying the fewest questions first, skips anything already in the file, and
    merges the survivors in. That is how a language imbalance gets fixed by adding data
    rather than by discarding English questions or widening the threshold.
    """
    if only_language and only_language not in {"ar", "en"}:
        raise typer.BadParameter("--only-language must be 'ar' or 'en'")

    settings = get_settings()
    existing = GoldenDataset.load(output) if append and output.is_file() else None

    dataset, rejections = build_dataset_sync(
        corpus,
        settings,
        questions_per_chunk=questions_per_chunk,
        only_language=only_language or None,
        existing=existing,
        include_unanswerable=existing is None,
    )

    added = len(dataset.answerable)
    if existing is not None:
        dataset = existing.merge(dataset.records)
        console.print(f"[cyan]supplementary pass:[/cyan] {added} new question(s) accepted")

    dataset.save(output)
    rejects_path = output.with_suffix(".rejected.json")
    write_rejections(rejections, rejects_path, append=existing is not None)

    counts = dataset.counts()
    total_candidates = added + len(rejections)
    pass_rate = added / total_candidates if total_candidates else 0.0
    console.print(
        f"[green]{counts['answerable']}[/green] answerable "
        f"({counts['ar']} ar / {counts['en']} en, including unanswerable) + "
        f"[green]{counts['unanswerable']}[/green] unanswerable\n"
        f"[yellow]{len(rejections)}[/yellow] candidates rejected this pass "
        f"({pass_rate:.0%} verification pass rate)\n"
        f"mean gold ambiguity {dataset.mean_ambiguity}\n"
        f"written to {output} · rejects to {rejects_path}"
    )

    problems = check_integrity(dataset)
    for problem in problems:
        console.print(f"[red]integrity:[/red] {problem}")
    if problems:
        raise typer.Exit(code=1)
    console.print("[green]integrity checks passed[/green]")


@app.command("check-dataset")
def check_dataset(
    dataset_path: Annotated[Path, typer.Option("--dataset")] = DEFAULT_DATASET,
) -> None:
    """Validate a committed dataset against the standard the project claims for it."""
    dataset = GoldenDataset.load(dataset_path)
    console.print(f"{dataset.name} · {dataset.counts()}")
    console.print(f"mean gold ambiguity {dataset.mean_ambiguity}")
    problems = check_integrity(dataset)
    for problem in problems:
        console.print(f"[red]{problem}[/red]")
    if problems:
        raise typer.Exit(code=1)
    console.print("[green]integrity checks passed[/green]")


@app.command("run")
def run(
    dataset_path: Annotated[Path, typer.Option("--dataset")] = DEFAULT_DATASET,
    output: Annotated[Path, typer.Option("--output")] = Path("evals/results/latest.json"),
    baseline: Annotated[Path | None, typer.Option("--baseline")] = None,
    mode: Annotated[str, typer.Option("--mode")] = "hybrid+rerank",
    top_k: Annotated[int, typer.Option("--top-k", min=1, max=50)] = 10,
    answer_sample: Annotated[int, typer.Option("--answer-sample", min=0)] = DEFAULT_ANSWER_SAMPLE,
    smoke: Annotated[
        bool, typer.Option("--smoke", help="Retrieval only — the fast subset CI runs.")
    ] = False,
    fail_under_ndcg_drop: Annotated[
        float, typer.Option("--fail-under-ndcg-drop", help="Fail if nDCG@10 drops by more.")
    ] = 0.0,
) -> None:
    """Run the evaluation and write the results file."""
    settings = get_settings()
    dataset = GoldenDataset.load(dataset_path)
    selected = RetrievalMode(mode)

    run_result = run_eval_sync(
        dataset,
        settings,
        mode=RetrievalMode.HYBRID if smoke else selected,
        top_k=top_k,
        answer_sample=answer_sample,
        skip_answers=smoke or answer_sample == 0,
    )
    results = to_results(
        run_result, dataset, mode=RetrievalMode.HYBRID if smoke else selected, smoke=smoke
    )
    results.save(output)

    console.print(format_eval_summary(results))
    console.print(f"\n[dim]written to {output}[/dim]")

    if baseline is None or not baseline.is_file():
        if baseline is not None:
            console.print(
                f"\n[yellow]no baseline at {baseline} — writing this run as the baseline[/yellow]"
            )
            results.save(baseline)
        return

    previous = EvalResults.load(baseline)
    diffs = diff_against_baseline(results, previous)
    console.print(f"\n[bold]vs baseline ({baseline})[/bold]")
    console.print(
        format_diff(
            diffs,
            skipped=results.skipped_questions,
            baseline_skipped=previous.skipped_questions,
        )
    )

    if fail_under_ndcg_drop > 0:
        ndcg = next(diff for diff in diffs if diff.metric == "retrieval.ndcg_at_10")
        if ndcg.relative < -fail_under_ndcg_drop:
            console.print(
                f"\n[red]nDCG@10 dropped {abs(ndcg.relative):.1%} vs baseline "
                f"(limit {fail_under_ndcg_drop:.0%})[/red]"
            )
            raise typer.Exit(code=1)
        console.print(
            f"\n[green]nDCG@10 within tolerance "
            f"({ndcg.relative:+.1%}, limit ±{fail_under_ndcg_drop:.0%})[/green]"
        )


@app.command("ablation")
def ablation(
    dataset_path: Annotated[Path, typer.Option("--dataset")] = DEFAULT_DATASET,
    output: Annotated[Path, typer.Option("--output")] = Path("docs/benchmarks"),
    top_k: Annotated[int, typer.Option("--top-k", min=1, max=50)] = 10,
) -> None:
    """Run the four-way ablation and write the table, the chart and the raw JSON."""
    settings = get_settings()
    dataset = GoldenDataset.load(dataset_path)

    results = run_ablation(dataset, settings, top_k=top_k)
    output.mkdir(parents=True, exist_ok=True)
    results.save(output / "ablation.json")
    (output / "ablation.md").write_text(format_ablation_document(results), encoding="utf-8")
    chart = render_ablation_chart(results, output / "ablation.png")

    console.print(format_ablation_document(results))
    console.print(f"[dim]table → {output / 'ablation.md'} · chart → {chart}[/dim]")


@app.command("baseline")
def promote_baseline(
    latest: Annotated[Path, typer.Option("--from")] = Path("evals/results/latest.json"),
    baseline: Annotated[Path, typer.Option("--to")] = Path("evals/results/baseline.json"),
) -> None:
    """Promote the latest run to be the committed baseline."""
    results = EvalResults.load(latest)
    results.save(baseline)
    console.print(
        f"[green]baseline updated[/green] — nDCG@10 {results.ndcg_at_10:.4f} from {latest}"
    )


def main() -> None:
    """Console-script entry point."""
    app()


if __name__ == "__main__":
    main()

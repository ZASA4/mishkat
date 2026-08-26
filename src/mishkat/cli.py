"""``mishkat`` — the command line interface.

Everything the web app can do is reachable here first: ingestion, index building,
retrieval probes and grounded answers. Keeping the CLI ahead of the UI is deliberate —
it is what makes the pipeline testable, scriptable and debuggable without a browser.
"""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from mishkat import __version__
from mishkat.chunking import chunk_document
from mishkat.config import get_settings
from mishkat.generation.answer import AnswerEngine
from mishkat.index.builder import IndexBuilder, index_is_stale, load_manifest
from mishkat.index.lexical import BM25Index
from mishkat.index.vectorstore import LanceVectorStore
from mishkat.ingest.registry import ParserRegistry
from mishkat.observability import bind_trace, configure_logging
from mishkat.probes import PROBES
from mishkat.retrieval.hybrid import HybridRetriever, RetrievalMode

app = typer.Typer(
    name="mishkat",
    help="Mishkat (مشكاة) — a local-first bilingual study copilot.",
    no_args_is_help=True,
    add_completion=False,
)
ingest_app = typer.Typer(help="Parse course material and inspect what comes out.")
index_app = typer.Typer(help="Build and inspect the hybrid index.")
retrieve_app = typer.Typer(help="Query the index and inspect the ranking.")
app.add_typer(ingest_app, name="ingest")
app.add_typer(index_app, name="index")
app.add_typer(retrieve_app, name="retrieve")

console = Console()


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"mishkat {__version__}", highlight=False)
        raise typer.Exit


@app.callback()
def main_callback(
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version_callback, is_eager=True, help="Show version."),
    ] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Debug logging.")] = False,
    json_logs: Annotated[bool, typer.Option("--json-logs", help="Emit JSON logs.")] = False,
) -> None:
    """Configure logging before any command runs."""
    settings = get_settings()
    configure_logging(
        level="DEBUG" if verbose else settings.log_level,
        json_output=json_logs or settings.log_json,
    )


@ingest_app.command("run")
def ingest_run(
    corpus: Annotated[Path, typer.Argument(help="File or directory to ingest.")],
    show_chunks: Annotated[bool, typer.Option("--chunks", help="Also chunk and summarise.")] = True,
    preview: Annotated[int, typer.Option("--preview", help="Chunks to print in full.")] = 0,
) -> None:
    """Parse a file or directory and report the units, provenance and chunking."""
    settings = get_settings()
    registry = ParserRegistry(settings)

    if corpus.is_file():
        documents = [registry.parse(corpus)]
        failures: list[tuple[Path, str]] = []
        skipped: list[Path] = []
    else:
        result = registry.ingest_directory(corpus)
        documents, failures, skipped = result.documents, result.failures, result.skipped

    if not documents:
        console.print(f"[red]Nothing ingestible found under {corpus}[/red]")
        raise typer.Exit(code=1)

    table = Table(title=f"Ingested {len(documents)} document(s) from {corpus}", show_lines=False)
    for column, justify in (
        ("file", "left"),
        ("kind", "left"),
        ("lang", "left"),
        ("units", "right"),
        ("chars", "right"),
        ("chunks", "right"),
        ("locator", "left"),
    ):
        table.add_column(column, justify=justify)  # type: ignore[arg-type]

    total_chunks = 0
    for document in documents:
        chunks = chunk_document(document, settings) if show_chunks else []
        total_chunks += len(chunks)
        first = document.units[0].locator
        table.add_row(
            Path(document.source_path).name,
            document.source_kind.value + (" +ocr" if document.used_ocr else ""),
            document.language.value,
            str(len(document.units)),
            str(document.total_chars),
            str(len(chunks)) if show_chunks else "—",
            f"{first.kind.value}: {first.label}",
        )

    console.print(table)
    console.print(f"[green]total chunks: {total_chunks}[/green]")

    for path, error in failures:
        console.print(f"[red]failed[/red] {path}: {error}")
    for path in skipped:
        console.print(f"[yellow]skipped (no text)[/yellow] {path}")

    if preview:
        for document in documents:
            for chunk in chunk_document(document, settings)[:preview]:
                console.rule(f"{chunk.chunk_id} · {chunk.citation_label}")
                console.print(
                    f"[dim]{chunk.heading_trail or '—'} · {chunk.token_count} tokens[/dim]"
                )
                console.print(chunk.text)

    if failures:
        raise typer.Exit(code=1)


# --------------------------------------------------------------------------- index


@index_app.command("build")
def index_build(
    corpus: Annotated[Path, typer.Option("--corpus", help="Directory to index.")] = Path(
        "sample_docs"
    ),
) -> None:
    """Ingest, chunk, embed and persist the hybrid index."""
    settings = get_settings()
    builder = IndexBuilder(settings)

    with bind_trace("index.build", corpus=str(corpus)) as trace:
        manifest = builder.build(corpus, trace=trace)

    table = Table(title="Index built", show_lines=False)
    table.add_column("stage")
    table.add_column("seconds", justify="right")
    for name, seconds in manifest.stage_seconds.items():
        table.add_row(name, f"{seconds:.2f}")
    table.add_row("[bold]total[/bold]", f"[bold]{manifest.build_seconds:.2f}[/bold]")
    console.print(table)

    console.print(
        f"[green]{manifest.chunk_count} chunks[/green] from "
        f"[green]{manifest.document_count} documents[/green] · "
        f"model [cyan]{manifest.embedding_model}[/cyan] "
        f"({manifest.embedding_dimension}d) · "
        f"languages {manifest.language_counts}"
    )
    for failure in manifest.failures:
        console.print(f"[red]failed[/red] {failure}")


@index_app.command("stats")
def index_stats() -> None:
    """Report what is currently indexed."""
    settings = get_settings()
    manifest = load_manifest(settings)
    if manifest is None:
        console.print("[red]No index found. Run `mishkat index build`.[/red]")
        raise typer.Exit(code=1)

    console.print(
        f"[bold]{manifest.chunk_count}[/bold] chunks · "
        f"[bold]{manifest.document_count}[/bold] documents · "
        f"built {manifest.built_at:%Y-%m-%d %H:%M} UTC in {manifest.build_seconds:.1f}s\n"
        f"embedding: [cyan]{manifest.embedding_model}[/cyan] "
        f"({manifest.embedding_dimension}d) · "
        f"chunks ~{manifest.chunk_target_tokens} tokens, "
        f"{manifest.chunk_overlap_ratio:.0%} overlap"
    )

    table = Table(show_lines=False)
    for column in ("document", "kind", "lang", "units", "chunks"):
        table.add_column(column, justify="right" if column in {"units", "chunks"} else "left")
    for document in manifest.documents:
        table.add_row(
            Path(document.source_path).name,
            document.source_kind + (" +ocr" if document.used_ocr else ""),
            document.language,
            str(document.units),
            str(document.chunks),
        )
    console.print(table)

    lexical = BM25Index(settings.lexical_dir)
    if lexical.exists:
        stats = lexical.score_distribution()
        console.print(
            f"BM25: {int(stats['documents'])} documents, "
            f"{int(stats.get('vocabulary', 0))} distinct terms"
        )


@index_app.command("clear")
def index_clear() -> None:
    """Delete the index from disk."""
    settings = get_settings()
    LanceVectorStore(settings.lance_dir, dimension=1).drop()
    BM25Index(settings.lexical_dir).drop()
    settings.manifest_path.unlink(missing_ok=True)
    console.print(f"[yellow]index cleared from {settings.index_dir}[/yellow]")


# ------------------------------------------------------------------------ retrieve


def _mode_option(mode: str) -> RetrievalMode:
    try:
        return RetrievalMode(mode)
    except ValueError as exc:
        valid = ", ".join(item.value for item in RetrievalMode)
        raise typer.BadParameter(f"unknown mode {mode!r}; expected one of: {valid}") from exc


def _print_hits(query: str, hits: list, elapsed_ms: float) -> None:  # type: ignore[type-arg]
    console.rule(f"[bold]{query}[/bold]")
    if not hits:
        console.print("[yellow]no results[/yellow]")
        return
    table = Table(show_lines=False, box=None, pad_edge=False)
    for column, justify in (
        ("#", "right"),
        ("score", "right"),
        ("dense", "right"),
        ("bm25", "right"),
        ("source", "left"),
        ("where", "left"),
        ("passage", "left"),
    ):
        table.add_column(column, justify=justify)  # type: ignore[arg-type]
    for hit in hits:
        table.add_row(
            str(hit.rank),
            f"{hit.score:.4f}",
            str(hit.dense_rank or "—"),
            str(hit.lexical_rank or "—"),
            Path(hit.chunk.source_path).name[:26],
            hit.chunk.locator.label,
            hit.chunk.text[:64].replace("\n", " "),
        )
    console.print(table)
    console.print(f"[dim]{elapsed_ms:.0f} ms[/dim]")


@retrieve_app.command("query")
def retrieve_query(
    query: Annotated[str, typer.Argument(help="What to search for.")],
    top_k: Annotated[int, typer.Option("--top-k", "-k")] = 5,
    mode: Annotated[
        str, typer.Option("--mode", help="dense | bm25 | hybrid | hybrid+rerank")
    ] = "hybrid+rerank",
    language: Annotated[str, typer.Option("--language", help="Filter: ar or en.")] = "",
) -> None:
    """Run one query against the index and show the ranking."""
    settings = get_settings()
    retriever = HybridRetriever(settings)

    reason = index_is_stale(retriever.embedder, settings)
    if reason:
        console.print(f"[red]{reason}[/red]")
        raise typer.Exit(code=1)

    hits, elapsed = retriever.timed_search(
        query, top_k=top_k, mode=_mode_option(mode), language=language or None
    )
    _print_hits(query, hits, elapsed)


@retrieve_app.command("probe")
def retrieve_probe(
    top_k: Annotated[int, typer.Option("--top-k", "-k")] = 5,
    mode: Annotated[str, typer.Option("--mode")] = "hybrid+rerank",
) -> None:
    """Run the built-in Arabic and English probe queries and check the top hit."""
    settings = get_settings()
    retriever = HybridRetriever(settings)

    reason = index_is_stale(retriever.embedder, settings)
    if reason:
        console.print(f"[red]{reason}[/red]")
        raise typer.Exit(code=1)

    selected = _mode_option(mode)

    # Warm the models before timing. The first query pays for lazy weight loading and
    # Metal kernel compilation — reporting that as latency would be dishonest in both
    # directions: it flatters nothing and it hides the steady-state number.
    warmup_started = time.perf_counter()
    retriever.search(PROBES[0].query, top_k=top_k, mode=selected)
    warmup_ms = (time.perf_counter() - warmup_started) * 1000.0

    timings: list[float] = []
    hits_at_1 = 0
    hits_at_k = 0

    for probe in PROBES:
        hits, elapsed = retriever.timed_search(probe.query, top_k=top_k, mode=selected)
        timings.append(elapsed)
        paths = [Path(hit.chunk.source_path).name for hit in hits]
        if paths and probe.expect_in_path in paths[0]:
            hits_at_1 += 1
        if any(probe.expect_in_path in path for path in paths):
            hits_at_k += 1
        _print_hits(f"[{probe.language}] {probe.query}", hits, elapsed)
        console.print(f"[dim]expected source: *{probe.expect_in_path}*[/dim]")

    timings.sort()
    p50 = timings[len(timings) // 2]
    p95 = timings[min(int(len(timings) * 0.95), len(timings) - 1)]
    console.rule("[bold]summary[/bold]")
    console.print(
        f"mode [cyan]{selected.value}[/cyan] · "
        f"top-1 correct source: [bold]{hits_at_1}/{len(PROBES)}[/bold] · "
        f"top-{top_k} correct source: [bold]{hits_at_k}/{len(PROBES)}[/bold]\n"
        f"warm latency p50 [bold]{p50:.0f} ms[/bold] · "
        f"p95 [bold]{p95:.0f} ms[/bold] · "
        f"cold start (first query, model load included) {warmup_ms:.0f} ms"
    )
    if hits_at_k < len(PROBES):
        raise typer.Exit(code=1)


# ----------------------------------------------------------------------------- ask


@app.command("ask")
def ask_command(
    question: Annotated[str, typer.Argument(help="The question to answer.")],
    top_k: Annotated[int, typer.Option("--top-k", "-k")] = 8,
    mode: Annotated[str, typer.Option("--mode")] = "hybrid+rerank",
    stream: Annotated[bool, typer.Option("--stream/--no-stream")] = True,
    show_passages: Annotated[
        bool, typer.Option("--passages", help="Show retrieved context.")
    ] = False,
) -> None:
    """Ask a grounded question from the terminal."""
    settings = get_settings()
    engine = AnswerEngine(settings)

    reason = index_is_stale(engine.retriever.embedder, settings)
    if reason:
        console.print(f"[red]{reason}[/red]")
        raise typer.Exit(code=1)

    selected = _mode_option(mode)
    console.rule(f"[bold]{question}[/bold]")

    async def run() -> None:
        with bind_trace("cli.ask", question=question[:200]) as trace:
            if stream:
                citations: list = []  # type: ignore[type-arg]
                refused = False
                async for event in engine.stream(question, top_k=top_k, mode=selected, trace=trace):
                    if event.kind == "token" and event.text:
                        console.print(event.text, end="", markup=False, highlight=False)
                    elif event.kind == "done":
                        citations = event.citations or []
                        refused = event.refused
                        if event.text:
                            console.print()
                console.print()
            else:
                answer = await engine.answer(question, top_k=top_k, mode=selected, trace=trace)
                console.print(answer.text, markup=False, highlight=False)
                citations, refused = answer.citations, answer.refused

            if refused:
                console.print("\n[yellow]refused — the corpus does not support an answer[/yellow]")

            for citation in citations:
                marker = f"[{citation.marker}]"
                console.print(
                    f"\n[cyan]{marker}[/cyan] {citation.label}"
                    f"{' [dim](attributed)[/dim]' if citation.derived else ''}"
                )
                console.print(
                    f"    [dim]{Path(citation.source_path).name}"
                    f" · chars {citation.char_start}-{citation.char_end}[/dim]"
                )
                console.print(f"    {citation.quote[:220]}", markup=False, highlight=False)

            stages = ", ".join(f"{item.stage} {item.duration_ms:.0f}ms" for item in trace.stages)
            console.print(f"\n[dim]{stages}[/dim]")

        await engine.aclose()

    asyncio.run(run())


def main() -> None:
    """Console-script entry point."""
    app()


if __name__ == "__main__":
    main()

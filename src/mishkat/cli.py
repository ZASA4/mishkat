"""``mishkat`` — the command line interface.

Everything the web app can do is reachable here first: ingestion, index building,
retrieval probes and grounded answers. Keeping the CLI ahead of the UI is deliberate —
it is what makes the pipeline testable, scriptable and debuggable without a browser.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from mishkat import __version__
from mishkat.chunking import chunk_document
from mishkat.config import get_settings
from mishkat.ingest.registry import ParserRegistry
from mishkat.observability import configure_logging

app = typer.Typer(
    name="mishkat",
    help="Mishkat (مشكاة) — a local-first bilingual study copilot.",
    no_args_is_help=True,
    add_completion=False,
)
ingest_app = typer.Typer(help="Parse course material and inspect what comes out.")
app.add_typer(ingest_app, name="ingest")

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


def main() -> None:
    """Console-script entry point."""
    app()


if __name__ == "__main__":
    main()

"""The `mishkat` CLI.

Every capability of the product is reachable from the command line before it is
reachable from the browser, so these tests are the first place a broken pipeline
shows up.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from mishkat import __version__
from mishkat.cli import app

runner = CliRunner()


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "lecture.md").write_text(
        "# Hybrid Retrieval\n\nDense and lexical retrieval fail in complementary ways.\n"
        "\n## RRF\n\nRRF sums one over k plus rank, with k conventionally 60.\n",
        encoding="utf-8",
    )
    (root / "arabic.md").write_text(
        "# التطبيع العربي\n\nيجب أن يمر الاستعلام والوثيقة بخط التطبيع نفسه.\n",
        encoding="utf-8",
    )
    return root


def test_version_flag() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_no_args_shows_help() -> None:
    result = runner.invoke(app, [])
    assert result.exit_code == 2  # click's "no command given" code
    assert "study copilot" in result.stdout


def test_ingest_a_directory(corpus: Path) -> None:
    result = runner.invoke(app, ["ingest", "run", str(corpus)])
    assert result.exit_code == 0, result.stdout
    assert "Ingested 2 document(s)" in result.stdout
    assert "total chunks:" in result.stdout


def test_ingest_a_single_file(corpus: Path) -> None:
    result = runner.invoke(app, ["ingest", "run", str(corpus / "lecture.md")])
    assert result.exit_code == 0, result.stdout
    assert "Ingested 1 document(s)" in result.stdout


def test_ingest_previews_chunk_text(corpus: Path) -> None:
    result = runner.invoke(app, ["ingest", "run", str(corpus / "lecture.md"), "--preview", "2"])
    assert result.exit_code == 0, result.stdout
    assert "complementary ways" in result.stdout


def test_ingest_reports_nothing_found(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    result = runner.invoke(app, ["ingest", "run", str(empty)])
    assert result.exit_code == 1
    assert "Nothing ingestible" in result.stdout


def test_ingest_reports_failures_and_exits_nonzero(corpus: Path) -> None:
    (corpus / "broken.pdf").write_bytes(b"%PDF-1.4 not really")
    result = runner.invoke(app, ["ingest", "run", str(corpus)])
    assert result.exit_code == 1
    assert "failed" in result.stdout


def test_verbose_and_json_log_flags_are_accepted(corpus: Path) -> None:
    result = runner.invoke(app, ["-v", "--json-logs", "ingest", "run", str(corpus)])
    assert result.exit_code == 0, result.stdout

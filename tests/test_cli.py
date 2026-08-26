"""The `mishkat` CLI.

Every capability of the product is reachable from the command line before it is
reachable from the browser, so these tests are the first place a broken pipeline
shows up.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mishkat import __version__
from mishkat.cli import app
from mishkat.config import Settings

runner = CliRunner()

_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def plain(text: str) -> str:
    """Strip ANSI colour and Rich's soft line wrapping so assertions can match text.

    Rich decides column widths from the terminal, so a filename can arrive split across
    two lines. Collapsing whitespace keeps these tests about behaviour rather than
    about terminal geometry.
    """
    return re.sub(r"\s+", " ", _ANSI.sub("", text))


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
    assert __version__ in plain(result.stdout)


def test_no_args_shows_help() -> None:
    result = runner.invoke(app, [])
    assert result.exit_code == 2  # click's "no command given" code
    assert "study copilot" in plain(result.stdout)


def test_ingest_a_directory(corpus: Path) -> None:
    result = runner.invoke(app, ["ingest", "run", str(corpus)])
    assert result.exit_code == 0, result.stdout
    assert "Ingested 2 document(s)" in plain(result.stdout)
    assert "total chunks:" in plain(result.stdout)


def test_ingest_a_single_file(corpus: Path) -> None:
    result = runner.invoke(app, ["ingest", "run", str(corpus / "lecture.md")])
    assert result.exit_code == 0, result.stdout
    assert "Ingested 1 document(s)" in plain(result.stdout)


def test_ingest_previews_chunk_text(corpus: Path) -> None:
    result = runner.invoke(app, ["ingest", "run", str(corpus / "lecture.md"), "--preview", "2"])
    assert result.exit_code == 0, result.stdout
    assert "complementary ways" in plain(result.stdout)


def test_ingest_reports_nothing_found(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    result = runner.invoke(app, ["ingest", "run", str(empty)])
    assert result.exit_code == 1
    assert "Nothing ingestible" in plain(result.stdout)


def test_ingest_reports_failures_and_exits_nonzero(corpus: Path) -> None:
    (corpus / "broken.pdf").write_bytes(b"%PDF-1.4 not really")
    result = runner.invoke(app, ["ingest", "run", str(corpus)])
    assert result.exit_code == 1
    assert "failed" in plain(result.stdout)


def test_verbose_and_json_log_flags_are_accepted(corpus: Path) -> None:
    result = runner.invoke(app, ["-v", "--json-logs", "ingest", "run", str(corpus)])
    assert result.exit_code == 0, result.stdout


# --------------------------------------------------------------- index / retrieve


@pytest.fixture
def cli_env(indexed: Settings, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Point the CLI's settings singleton at the session's prebuilt test index."""
    from mishkat.config import reset_settings_cache

    monkeypatch.setenv("MISHKAT_DATA_DIR", str(indexed.data_dir))
    monkeypatch.setenv("MISHKAT_MODELS_DIR", str(indexed.models_dir))
    monkeypatch.setenv("MISHKAT_EMBEDDING_MODEL", "hash-test")
    monkeypatch.setenv("MISHKAT_RERANK_ENABLED", "false")
    reset_settings_cache()
    yield
    reset_settings_cache()


def test_index_stats_reports_the_manifest(cli_env: None) -> None:
    result = runner.invoke(app, ["index", "stats"])
    assert result.exit_code == 0, result.stdout
    assert "chunks" in plain(result.stdout)
    assert "hash-test" in plain(result.stdout)


def test_index_stats_without_an_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mishkat.config import reset_settings_cache

    monkeypatch.setenv("MISHKAT_DATA_DIR", str(tmp_path / "nothing"))
    reset_settings_cache()
    result = runner.invoke(app, ["index", "stats"])
    reset_settings_cache()
    assert result.exit_code == 1
    assert "No index found" in plain(result.stdout)


def test_retrieve_query_returns_ranked_hits(cli_env: None) -> None:
    result = runner.invoke(app, ["retrieve", "query", "Adam optimiser beta", "--mode", "hybrid"])
    assert result.exit_code == 0, result.stdout
    assert "optimisation" in plain(result.stdout)


def test_retrieve_query_in_arabic(cli_env: None) -> None:
    result = runner.invoke(app, ["retrieve", "query", "خوارزمية المتوسطات-ك", "--mode", "hybrid"])
    assert result.exit_code == 0, result.stdout
    assert "arabic_clus" in plain(result.stdout)


def test_retrieve_query_rejects_an_unknown_mode(cli_env: None) -> None:
    result = runner.invoke(app, ["retrieve", "query", "anything", "--mode", "telepathy"])
    assert result.exit_code == 2  # click's usage-error code


def test_index_build_and_clear_round_trip(
    tmp_path: Path, mini_corpus: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mishkat.config import reset_settings_cache

    monkeypatch.setenv("MISHKAT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MISHKAT_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("MISHKAT_EMBEDDING_MODEL", "hash-test")
    reset_settings_cache()

    built = runner.invoke(app, ["index", "build", "--corpus", str(mini_corpus)])
    assert built.exit_code == 0, built.stdout
    assert "chunks from" in plain(built.stdout)

    cleared = runner.invoke(app, ["index", "clear"])
    assert cleared.exit_code == 0, cleared.stdout
    assert not (tmp_path / "data" / "index" / "manifest.json").exists()
    reset_settings_cache()


def test_ask_command_answers_with_citations(cli_env: None) -> None:
    from mishkat.config import reset_settings_cache

    result = runner.invoke(
        app, ["ask", "what are the beta values in Adam", "--mode", "hybrid", "--no-stream"]
    )
    reset_settings_cache()
    assert result.exit_code == 0, result.stdout
    output = plain(result.stdout)
    assert "[1]" in output
    assert "optimisation.md" in output
    assert "chars" in output


def test_ask_command_streams(cli_env: None) -> None:
    result = runner.invoke(app, ["ask", "what is Adam", "--mode", "hybrid"])
    assert result.exit_code == 0, result.stdout
    assert plain(result.stdout).strip()


def test_ask_command_reports_a_refusal(cli_env: None) -> None:
    result = runner.invoke(
        app, ["ask", "atomic mass of ununoctium", "--mode", "hybrid", "--no-stream"]
    )
    assert result.exit_code == 0, result.stdout
    assert "refused" in plain(result.stdout)


def test_ask_command_requires_an_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mishkat.config import reset_settings_cache

    monkeypatch.setenv("MISHKAT_DATA_DIR", str(tmp_path / "nothing"))
    monkeypatch.setenv("MISHKAT_EMBEDDING_MODEL", "hash-test")
    reset_settings_cache()
    result = runner.invoke(app, ["ask", "anything"])
    reset_settings_cache()
    assert result.exit_code == 1
    assert "no index" in plain(result.stdout)

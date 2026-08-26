"""Shared pytest fixtures.

Tests never download models and never need a network. The deterministic hashing
embedder (``MISHKAT_EMBEDDING_MODEL=hash-test``) keeps the retrieval pipeline
fully exercised in CI.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

os.environ.setdefault("MISHKAT_EMBEDDING_MODEL", "hash-test")
os.environ.setdefault("MISHKAT_RERANK_ENABLED", "false")
os.environ.setdefault("MISHKAT_LLM_PROVIDER", "echo-test")

from mishkat.config import Settings, reset_settings_cache

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
FIXTURES_DIR = TESTS_DIR / "fixtures"


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES_DIR


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def settings(tmp_path: Path) -> Iterator[Settings]:
    """Settings pointed at an isolated temp data dir."""
    reset_settings_cache()
    cfg = Settings(
        data_dir=tmp_path / "data",
        models_dir=tmp_path / "models",
        corpus_dir=tmp_path / "corpus",
        embedding_model="hash-test",
        rerank_enabled=False,
        llm_provider="echo-test",
    )
    cfg.ensure_dirs()
    cfg.corpus_dir.mkdir(parents=True, exist_ok=True)
    yield cfg
    reset_settings_cache()

"""Configuration behaviour: defaults, derived paths, validation, env overrides."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from mishkat.config import HASH_TEST_EMBEDDER, Settings, get_settings, reset_settings_cache


def test_defaults_are_offline_first(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith("MISHKAT_"):
            monkeypatch.delenv(name, raising=False)
    cfg = Settings(_env_file=None)
    assert cfg.llm_provider == "ollama"
    assert cfg.ollama_base_url.startswith("http://localhost")
    assert cfg.embedding_model == "BAAI/bge-m3"
    assert cfg.embedding_fallback_model == "intfloat/multilingual-e5-small"


def test_derived_paths_hang_off_data_dir(tmp_path: Path) -> None:
    cfg = Settings(_env_file=None, data_dir=tmp_path / "d")
    assert cfg.index_dir == tmp_path / "d" / "index"
    assert cfg.lance_dir == cfg.index_dir / "lancedb"
    assert cfg.lexical_dir == cfg.index_dir / "bm25"
    assert cfg.upload_dir == tmp_path / "d" / "uploads"
    assert cfg.manifest_path.name == "manifest.json"


def test_ensure_dirs_creates_everything(tmp_path: Path) -> None:
    cfg = Settings(_env_file=None, data_dir=tmp_path / "d", models_dir=tmp_path / "m")
    cfg.ensure_dirs()
    assert cfg.index_dir.is_dir()
    assert cfg.upload_dir.is_dir()
    assert cfg.exports_dir.is_dir()
    assert cfg.models_dir.is_dir()


def test_overlap_tokens_derive_from_ratio() -> None:
    cfg = Settings(_env_file=None, chunk_target_tokens=800, chunk_overlap_ratio=0.15)
    assert cfg.chunk_overlap_tokens == 120


def test_cors_origins_split_and_strip() -> None:
    cfg = Settings(_env_file=None, cors_origins="http://a , http://b,, ")
    assert cfg.cors_origin_list == ["http://a", "http://b"]


def test_log_level_is_normalised_and_validated() -> None:
    assert Settings(_env_file=None, log_level="debug").log_level == "DEBUG"
    with pytest.raises(ValidationError):
        Settings(_env_file=None, log_level="chatty")


def test_out_of_range_values_are_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, retrieval_top_k=0)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_overlap_ratio=0.95)


def test_env_prefix_is_honoured(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MISHKAT_RETRIEVAL_TOP_K", "7")
    monkeypatch.setenv("MISHKAT_EMBEDDING_MODEL", HASH_TEST_EMBEDDER)
    reset_settings_cache()
    cfg = get_settings()
    assert cfg.retrieval_top_k == 7
    assert cfg.uses_test_embedder is True
    reset_settings_cache()


def test_settings_singleton_is_cached() -> None:
    reset_settings_cache()
    assert get_settings() is get_settings()
    reset_settings_cache()

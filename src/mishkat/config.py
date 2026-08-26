"""Central configuration for Mishkat.

Every setting has a working offline default, so the product runs with no `.env`
file at all. Values are read from the environment with the ``MISHKAT_`` prefix,
then from a `.env` file, then from these defaults.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DeviceName = Literal["auto", "mps", "cuda", "cpu"]
ProviderName = Literal["ollama", "openai", "anthropic", "echo-test"]

#: Sentinel model name that selects the deterministic, download-free embedder.
#: Used by the test suite and by CI so the retrieval pipeline is exercised
#: end-to-end on a machine that must never fetch a 2 GB checkpoint.
HASH_TEST_EMBEDDER = "hash-test"


class Settings(BaseSettings):
    """Runtime configuration, assembled once per process."""

    model_config = SettingsConfigDict(
        env_prefix="MISHKAT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    # ----------------------------------------------------------------- paths
    data_dir: Path = Path("data")
    models_dir: Path = Path(".models")
    corpus_dir: Path = Path("sample_docs")

    # ------------------------------------------------------------ embeddings
    embedding_model: str = "BAAI/bge-m3"
    embedding_fallback_model: str = "intfloat/multilingual-e5-small"
    embedding_device: DeviceName = "auto"
    embedding_batch_size: int = Field(default=8, ge=1, le=256)
    embedding_max_length: int = Field(default=1024, ge=128, le=8192)

    # -------------------------------------------------------------- reranker
    rerank_enabled: bool = True
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_batch_size: int = Field(default=8, ge=1, le=128)
    rerank_candidates: int = Field(default=20, ge=1, le=200)
    #: Cross-encoder input length. Chunks run to ~350 tokens and queries to ~30, so
    #: 512 covers the pair with room to spare; the model's 8192 default would quadruple
    #: the attention cost for padding.
    rerank_max_length: int = Field(default=512, ge=128, le=8192)

    # ------------------------------------------------------------- retrieval
    retrieval_top_k: int = Field(default=10, ge=1, le=100)
    dense_top_k: int = Field(default=40, ge=1, le=500)
    lexical_top_k: int = Field(default=40, ge=1, le=500)
    rrf_k: int = Field(default=60, ge=1, le=1000)
    min_context_score: float = Field(default=0.05, ge=0.0, le=1.0)

    # -------------------------------------------------------------- chunking
    chunk_target_tokens: int = Field(default=750, ge=64, le=4096)
    chunk_min_tokens: int = Field(default=180, ge=16, le=2048)
    chunk_overlap_ratio: float = Field(default=0.15, ge=0.0, lt=0.9)

    # ------------------------------------------------------------ ingestion
    ocr_enabled: bool = True
    ocr_languages: str = "ara+eng"
    #: A PDF page with fewer extractable characters than this is treated as
    #: scanned and routed through OCR.
    ocr_min_chars_per_page: int = Field(default=64, ge=0, le=10_000)
    whisper_model: str = "small"
    whisper_compute_type: str = "int8"

    # ------------------------------------------------------------------ llm
    llm_provider: ProviderName = "ollama"
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=1024, ge=16, le=16_384)
    llm_timeout_seconds: float = Field(default=180.0, gt=0)

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b-instruct-q4_K_M"

    openai_base_url: str = "http://localhost:1234/v1"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"

    anthropic_base_url: str = "https://api.anthropic.com"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-4-5"

    # ------------------------------------------------------------------ api
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    max_upload_bytes: int = Field(default=200 * 1024 * 1024, ge=1024)
    max_question_chars: int = Field(default=2000, ge=16, le=20_000)
    trace_buffer_size: int = Field(default=256, ge=1, le=10_000)

    # -------------------------------------------------------------- logging
    log_level: str = "INFO"
    log_json: bool = False

    @field_validator("log_level")
    @classmethod
    def _upper_log_level(cls, value: str) -> str:
        level = value.upper()
        allowed = {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG", "NOTSET"}
        if level not in allowed:
            raise ValueError(f"log_level must be one of {sorted(allowed)}, got {value!r}")
        return level

    # ------------------------------------------------------------- derived
    @property
    def index_dir(self) -> Path:
        """Directory holding the LanceDB table and the BM25 index."""
        return self.data_dir / "index"

    @property
    def lance_dir(self) -> Path:
        return self.index_dir / "lancedb"

    @property
    def lexical_dir(self) -> Path:
        return self.index_dir / "bm25"

    @property
    def manifest_path(self) -> Path:
        return self.index_dir / "manifest.json"

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def exports_dir(self) -> Path:
        return self.data_dir / "exports"

    @property
    def study_db_path(self) -> Path:
        return self.data_dir / "study.json"

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def chunk_overlap_tokens(self) -> int:
        return int(self.chunk_target_tokens * self.chunk_overlap_ratio)

    @property
    def uses_test_embedder(self) -> bool:
        return self.embedding_model == HASH_TEST_EMBEDDER

    def ensure_dirs(self) -> None:
        """Create every directory the runtime writes into."""
        for path in (
            self.data_dir,
            self.models_dir,
            self.index_dir,
            self.upload_dir,
            self.exports_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


@functools.lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    return Settings()


def reset_settings_cache() -> None:
    """Clear the settings cache. Used by tests that patch the environment."""
    get_settings.cache_clear()

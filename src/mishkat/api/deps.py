"""Shared, lazily constructed application state.

The embedder, reranker and LLM client are expensive to build and cheap to keep, so the
API builds each exactly once and hands the same instance to every request. Construction
is lazy rather than eager at import so that `--help`, `/health` and the test suite never
pay for a model load they do not need.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from mishkat.config import Settings, get_settings
from mishkat.generation.answer import AnswerEngine
from mishkat.index.builder import IndexManifest, index_is_stale, load_manifest
from mishkat.llm.base import LLMProvider
from mishkat.llm.factory import build_llm
from mishkat.observability import get_logger
from mishkat.retrieval.hybrid import HybridRetriever

log = get_logger(__name__)


class PathTraversalError(ValueError):
    """A requested file path escapes the directories the API is allowed to serve."""


@dataclass
class AppState:
    """Everything the request handlers share."""

    settings: Settings = field(default_factory=get_settings)
    _retriever: HybridRetriever | None = None
    _llm: LLMProvider | None = None
    _engine: AnswerEngine | None = None

    @property
    def retriever(self) -> HybridRetriever:
        if self._retriever is None:
            self._retriever = HybridRetriever(self.settings)
        return self._retriever

    @property
    def llm(self) -> LLMProvider:
        if self._llm is None:
            self._llm = build_llm(self.settings)
        return self._llm

    @property
    def engine(self) -> AnswerEngine:
        if self._engine is None:
            self._engine = AnswerEngine(self.settings, retriever=self.retriever, llm=self.llm)
        return self._engine

    def manifest(self) -> IndexManifest | None:
        return load_manifest(self.settings)

    def index_status(self) -> tuple[bool, str]:
        """Whether the index is present *and usable with the configured embedder*.

        Checking only that a manifest exists is not enough. Querying a 1024-dimensional
        BGE-M3 index with 384-dimensional vectors is not an error any library catches
        for you — LanceDB raises a bare `RuntimeError: lance error: Invalid user input`
        from deep inside a request, which reaches the client as a 500 with no hint that
        the fix is `make reindex`. `index_is_stale` produces that hint, so it belongs
        here rather than only in the CLI.
        """
        manifest = self.manifest()
        if manifest is None:
            return False, "no index has been built — run `make index`"

        stale = index_is_stale(self.retriever.embedder, self.settings)
        if stale is not None:
            return False, f"{stale} — rebuild it with `make reindex`"

        return True, (
            f"{manifest.chunk_count} chunks from {manifest.document_count} documents, "
            f"built with {manifest.embedding_model}"
        )

    def allowed_roots(self) -> list[Path]:
        """The only directories from which files may be served."""
        return [self.settings.corpus_dir.resolve(), self.settings.upload_dir.resolve()]

    def resolve_source(self, source_path: str) -> Path:
        """Resolve a client-supplied source path, refusing anything outside the roots.

        The client sends back paths that came from a citation, so they are usually
        benign — which is exactly why this must not be trusted. ``resolve()`` collapses
        ``..`` and follows symlinks *before* the containment check, so neither
        ``../../etc/passwd`` nor a symlink planted inside the corpus can escape.
        """
        candidate = Path(source_path)
        if candidate.is_absolute():
            resolved = candidate.resolve()
        else:
            resolved = (Path.cwd() / candidate).resolve()

        for root in self.allowed_roots():
            if resolved == root or root in resolved.parents:
                if not resolved.is_file():
                    raise PathTraversalError(f"no such file: {source_path}")
                return resolved

        log.warning("api.path_traversal_blocked", requested=source_path)
        raise PathTraversalError(
            f"{source_path!r} is outside the directories this server may serve"
        )

    async def aclose(self) -> None:
        if self._llm is not None:
            await self._llm.aclose()
            self._llm = None

"""BM25 lexical retrieval with a bilingual, Arabic-aware analyzer.

Dense retrieval is fuzzy by construction, which is exactly wrong for the things
students ask about most concretely: `nDCG@10`, `beta-2 = 0.999`, a lecturer's surname,
"slide 7". BM25 is exact where embeddings are approximate, so Mishkat runs both.

The analyzer is the part that has to be right for Arabic. `bm25s` ships English
tokenisation and stemming; feeding it raw Arabic would index `الطَّالِب` and `الطالب`
as different terms and score `مسألة` against `مسالة` at zero. Every document and every
query therefore goes through :func:`mishkat.arabic.analyze` — the same normalisation,
the same bilingual stopword list — before it reaches the index.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import bm25s
import numpy as np

from mishkat.arabic import analyze
from mishkat.observability import get_logger, stage
from mishkat.schemas import Chunk

log = get_logger(__name__)

#: Standard Lucene BM25 parameters. k1 controls term-frequency saturation, b the
#: strength of length normalisation.
BM25_K1 = 1.5
BM25_B = 0.75

_IDS_FILE = "chunk_ids.json"


class LexicalIndexError(RuntimeError):
    """The lexical index could not be built, loaded or queried."""


def analyze_chunk(chunk: Chunk) -> list[str]:
    """The token stream indexed for a chunk.

    The title and heading trail are indexed alongside the body, mirroring what the
    embedder sees, so that "the Arabic ethics lecture" can match a chunk whose body
    never repeats the lecture's title.
    """
    context = " ".join(filter(None, [chunk.title, *chunk.heading_path]))
    return analyze(f"{context} {chunk.text}")


class BM25Index:
    """A persisted BM25 index over the chunk corpus."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._retriever: Any | None = None
        self._chunk_ids: list[str] = []

    # ------------------------------------------------------------------- writing

    def build(self, chunks: list[Chunk]) -> int:
        """Analyze and index ``chunks``, then persist to disk."""
        if not chunks:
            raise LexicalIndexError("refusing to build an empty lexical index")

        with stage(None, "lexical.build", chunks=len(chunks)):
            corpus_tokens = [analyze_chunk(chunk) for chunk in chunks]
            retriever = bm25s.BM25(k1=BM25_K1, b=BM25_B, method="lucene")
            retriever.index(corpus_tokens, show_progress=False)

            if self.directory.exists():
                shutil.rmtree(self.directory)
            self.directory.mkdir(parents=True, exist_ok=True)
            retriever.save(str(self.directory), show_progress=False)
            (self.directory / _IDS_FILE).write_text(
                json.dumps([chunk.chunk_id for chunk in chunks], ensure_ascii=False),
                encoding="utf-8",
            )

        self._retriever = retriever
        self._chunk_ids = [chunk.chunk_id for chunk in chunks]
        vocabulary = len(getattr(retriever, "vocab_dict", {}) or {})
        log.info("lexical.built", chunks=len(chunks), vocabulary=vocabulary)
        return len(chunks)

    def drop(self) -> None:
        if self.directory.exists():
            shutil.rmtree(self.directory)
        self._retriever = None
        self._chunk_ids = []

    # ------------------------------------------------------------------- reading

    @property
    def exists(self) -> bool:
        return (self.directory / _IDS_FILE).is_file()

    def load(self) -> None:
        """Load the persisted index into memory. Idempotent."""
        if self._retriever is not None:
            return
        if not self.exists:
            raise LexicalIndexError(
                f"no lexical index at {self.directory}; build one with `mishkat index build`"
            )
        try:
            self._retriever = bm25s.BM25.load(str(self.directory), show_progress=False)
            self._chunk_ids = json.loads((self.directory / _IDS_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError, KeyError) as exc:
            raise LexicalIndexError(f"could not load the lexical index: {exc}") from exc

    def __len__(self) -> int:
        return len(self._chunk_ids)

    def _require_retriever(self) -> Any:
        """Load on demand and return the retriever, never an Optional.

        An `assert` would be stripped under `python -O`, turning a clear error into an
        AttributeError somewhere further down.
        """
        self.load()
        if self._retriever is None:
            raise LexicalIndexError("the lexical index failed to load")
        return self._retriever

    def search(self, query: str, limit: int) -> list[tuple[str, float]]:
        """Return ``(chunk_id, bm25_score)`` pairs, highest score first.

        A query whose every token is a stopword — "what is it?" — analyses to nothing.
        That returns an empty list rather than raising: hybrid retrieval simply falls
        back to the dense leg, which is the right behaviour for such a query anyway.
        """
        retriever = self._require_retriever()
        tokens = analyze(query)
        if not tokens or not self._chunk_ids:
            return []

        k = min(max(limit, 1), len(self._chunk_ids))
        try:
            indices, scores = retriever.retrieve([tokens], k=k, show_progress=False, n_threads=1)
        except (ValueError, IndexError) as exc:
            raise LexicalIndexError(f"lexical search failed: {exc}") from exc

        results: list[tuple[str, float]] = []
        for position in range(indices.shape[1]):
            score = float(scores[0, position])
            if score <= 0.0:
                continue
            document_index = int(indices[0, position])
            if 0 <= document_index < len(self._chunk_ids):
                results.append((self._chunk_ids[document_index], score))
        return results

    def score_distribution(self) -> dict[str, float]:
        """Corpus statistics, reported by `mishkat index stats`."""
        retriever = self._require_retriever()
        scores = getattr(retriever, "scores", {}) or {}
        data = scores.get("data")
        if data is None or len(data) == 0:
            return {"documents": float(len(self._chunk_ids)), "vocabulary": 0.0}
        return {
            "documents": float(len(self._chunk_ids)),
            "vocabulary": float(len(getattr(retriever, "vocab_dict", {}) or {})),
            "mean_weight": float(np.mean(data)),
            "max_weight": float(np.max(data)),
        }

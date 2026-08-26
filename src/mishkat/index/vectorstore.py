"""LanceDB vector store — embedded, on-disk, no server.

Chunks are stored as a vector plus a JSON payload of the full
:class:`~mishkat.schemas.Chunk`. Serialising the whole model rather than exploding it
into columns means the schema cannot silently drift from the domain model: a chunk that
round-trips through the store is byte-identical to the one that went in, provenance and
all. The columns that exist alongside the payload (``doc_id``, ``language``) are exactly
the ones the product filters on.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import lancedb
import numpy as np
import pyarrow as pa

from mishkat.observability import get_logger, stage
from mishkat.schemas import Chunk

log = get_logger(__name__)

TABLE_NAME = "chunks"

#: LanceDB builds an ANN index only when it pays for itself; below this many rows a
#: brute-force scan over normalised vectors is both faster and exact.
ANN_INDEX_MIN_ROWS = 5_000


class VectorStoreError(RuntimeError):
    """The vector store could not be opened, written or queried."""


def _schema(dimension: int) -> pa.Schema:
    return pa.schema(
        [
            pa.field("chunk_id", pa.string(), nullable=False),
            pa.field("doc_id", pa.string(), nullable=False),
            pa.field("language", pa.string(), nullable=False),
            pa.field("payload", pa.string(), nullable=False),
            pa.field("vector", pa.list_(pa.float32(), dimension), nullable=False),
        ]
    )


class LanceVectorStore:
    """An embedded vector store persisted under ``data/index/lancedb``."""

    def __init__(self, directory: Path, dimension: int) -> None:
        self.directory = directory
        self.dimension = dimension
        directory.mkdir(parents=True, exist_ok=True)
        try:
            self._db = lancedb.connect(str(directory))
        except (OSError, ValueError) as exc:
            raise VectorStoreError(f"could not open LanceDB at {directory}: {exc}") from exc

    # ------------------------------------------------------------------- writing

    def write(self, chunks: list[Chunk], vectors: np.ndarray[Any, Any]) -> int:
        """Replace the table with ``chunks`` and their ``vectors``."""
        if len(chunks) != len(vectors):
            raise VectorStoreError(
                f"chunk/vector count mismatch: {len(chunks)} chunks, {len(vectors)} vectors"
            )
        if not chunks:
            raise VectorStoreError("refusing to build an empty index")
        if vectors.shape[1] != self.dimension:
            raise VectorStoreError(
                f"embedding dimension mismatch: store expects {self.dimension}, "
                f"got {vectors.shape[1]}"
            )

        rows = pa.table(
            {
                "chunk_id": [chunk.chunk_id for chunk in chunks],
                "doc_id": [chunk.doc_id for chunk in chunks],
                "language": [chunk.language.value for chunk in chunks],
                "payload": [chunk.model_dump_json() for chunk in chunks],
                "vector": pa.array(
                    [vector.astype(np.float32).tolist() for vector in vectors],
                    type=pa.list_(pa.float32(), self.dimension),
                ),
            },
            schema=_schema(self.dimension),
        )

        with stage(None, "vectorstore.write", rows=len(chunks)):
            table = self._db.create_table(TABLE_NAME, data=rows, mode="overwrite")
            if len(chunks) >= ANN_INDEX_MIN_ROWS:
                table.create_index(metric="cosine", vector_column_name="vector")
                log.info("vectorstore.ann_index_built", rows=len(chunks))

        log.info("vectorstore.written", rows=len(chunks), dimension=self.dimension)
        return len(chunks)

    def drop(self) -> None:
        """Delete the store from disk."""
        if self.directory.exists():
            shutil.rmtree(self.directory)

    # ------------------------------------------------------------------- reading

    @property
    def exists(self) -> bool:
        try:
            return TABLE_NAME in self._db.table_names()
        except (OSError, ValueError):
            return False

    def _table(self) -> Any:
        if not self.exists:
            raise VectorStoreError(
                f"no index at {self.directory}; build one with `mishkat index build`"
            )
        return self._db.open_table(TABLE_NAME)

    def count(self) -> int:
        return int(self._table().count_rows())

    def search(
        self,
        query_vector: np.ndarray[Any, Any],
        limit: int,
        *,
        language: str | None = None,
        doc_ids: list[str] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Nearest neighbours by cosine similarity, highest first.

        LanceDB reports cosine *distance*; it is converted to similarity here so that
        every score in the codebase means "higher is better".
        """
        table = self._table()
        query = (
            table.search(query_vector.astype(np.float32), vector_column_name="vector")
            .metric("cosine")
            .limit(max(limit, 1))
        )
        conditions: list[str] = []
        if language:
            conditions.append(f"language = '{_escape(language)}'")
        if doc_ids:
            joined = ", ".join(f"'{_escape(doc_id)}'" for doc_id in doc_ids)
            conditions.append(f"doc_id IN ({joined})")
        if conditions:
            query = query.where(" AND ".join(conditions), prefilter=True)

        try:
            records = query.to_list()
        except (OSError, ValueError) as exc:
            raise VectorStoreError(f"vector search failed: {exc}") from exc

        results: list[tuple[Chunk, float]] = []
        for record in records:
            chunk = Chunk.model_validate_json(record["payload"])
            similarity = 1.0 - float(record.get("_distance", 1.0))
            results.append((chunk, similarity))
        return results

    def all_chunks(self) -> list[Chunk]:
        """Every stored chunk, in insertion order. Used by the lexical index and evals."""
        records = self._table().search().select(["payload"]).limit(None).to_list()
        return [Chunk.model_validate_json(record["payload"]) for record in records]

    def get(self, chunk_id: str) -> Chunk | None:
        """Fetch one chunk by id, or None."""
        records = (
            self._table()
            .search()
            .where(f"chunk_id = '{_escape(chunk_id)}'")
            .select(["payload"])
            .limit(1)
            .to_list()
        )
        if not records:
            return None
        return Chunk.model_validate_json(records[0]["payload"])

    def doc_ids(self) -> list[str]:
        records = self._table().search().select(["doc_id"]).limit(None).to_list()
        return sorted({record["doc_id"] for record in records})


def _escape(value: str) -> str:
    """Escape a single quote for a LanceDB SQL filter.

    Chunk ids and language codes are generated internally, but doc ids derive from
    filenames, so a file named ``it's mine.pdf`` must not be able to break the filter.
    """
    return value.replace("'", "''")

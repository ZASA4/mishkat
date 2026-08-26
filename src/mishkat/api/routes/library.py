"""The library: what is indexed, and serving the source files behind citations."""

from __future__ import annotations

import mimetypes
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from mishkat.api.deps import AppState, PathTraversalError
from mishkat.api.schemas import DocumentView, LibraryResponse

router = APIRouter(prefix="/api", tags=["library"])

#: Only these types are ever served. An allow-list rather than a deny-list: the point
#: of the endpoint is to show a citation's source, and nothing else needs to leave.
SERVABLE_TYPES = {
    ".pdf": "application/pdf",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".md": "text/markdown; charset=utf-8",
    ".markdown": "text/markdown; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".text": "text/plain; charset=utf-8",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
}


@router.get("/library", response_model=LibraryResponse)
async def library(request: Request) -> LibraryResponse:
    """Everything in the index, and how it was built."""
    state: AppState = request.app.state.mishkat
    manifest = state.manifest()
    if manifest is None:
        raise HTTPException(
            status_code=503, detail="no index has been built yet — run `make index`"
        )

    return LibraryResponse(
        documents=[
            DocumentView(
                doc_id=document.doc_id,
                title=document.title,
                source_path=document.source_path,
                source_name=Path(document.source_path).name,
                source_kind=document.source_kind,
                language=document.language,
                units=document.units,
                chunks=document.chunks,
                used_ocr=document.used_ocr,
            )
            for document in manifest.documents
        ],
        chunk_count=manifest.chunk_count,
        document_count=manifest.document_count,
        embedding_model=manifest.embedding_model,
        embedding_dimension=manifest.embedding_dimension,
        built_at=manifest.built_at.isoformat(),
        build_seconds=manifest.build_seconds,
        language_counts=manifest.language_counts,
    )


@router.get("/source")
async def source_file(request: Request, path: str) -> FileResponse:
    """Serve the file behind a citation, so the viewer can open the exact page.

    Two independent guards: the path must resolve inside a directory the server is
    configured to serve (see :meth:`AppState.resolve_source`), and its extension must
    be on the allow-list above.
    """
    state: AppState = request.app.state.mishkat
    try:
        resolved = state.resolve_source(path)
    except PathTraversalError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    suffix = resolved.suffix.lower()
    if suffix not in SERVABLE_TYPES:
        raise HTTPException(status_code=415, detail=f"{suffix!r} files are not served")

    media_type = SERVABLE_TYPES[suffix] or mimetypes.guess_type(resolved.name)[0]
    return FileResponse(
        resolved,
        media_type=media_type,
        filename=resolved.name,
        headers={"Cache-Control": "private, max-age=3600"},
    )

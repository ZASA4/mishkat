"""Audio lecture transcription with faster-whisper, preserving timestamps.

A recorded lecture is useless as a citation unless you can jump to the moment the
claim was made, so every transcript segment keeps its own start and end time. Segments
are then grouped into units of roughly a minute: small enough that the timestamp is
precise, large enough that a chunk carries a whole thought.

Transcription runs on CPU with int8 quantisation. CTranslate2, which powers
faster-whisper, has no Metal backend, and int8 on the M3 Pro's performance cores
transcribes faster than real time while keeping the process well inside the 12 GB
memory budget.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from mishkat.config import Settings, get_settings
from mishkat.ingest.base import ParseError, Parser, UnitBuilder
from mishkat.observability import get_logger, stage
from mishkat.schemas import Locator, LocatorKind, ParsedDocument, ParsedUnit, SourceKind

log = get_logger(__name__)

#: Group transcript segments into units of at most this many seconds.
UNIT_TARGET_SECONDS = 60.0
#: …or this many characters, whichever comes first.
UNIT_TARGET_CHARS = 900
#: Whisper emits a confidence proxy per segment; below this a segment is likely noise.
MIN_SEGMENT_LOGPROB = -1.2


class TranscriptionUnavailableError(ParseError):
    """faster-whisper could not be loaded or the model could not be fetched."""


@lru_cache(maxsize=2)
def _load_model(model_size: str, compute_type: str, download_root: str) -> Any:
    """Load and cache a faster-whisper model. One process, one model instance."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise TranscriptionUnavailableError(
            "faster-whisper is not installed; install the `ml` extra with "
            "`uv sync --all-extras` to transcribe audio"
        ) from exc

    try:
        return WhisperModel(
            model_size,
            device="cpu",
            compute_type=compute_type,
            download_root=download_root,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        raise TranscriptionUnavailableError(
            f"could not load the faster-whisper model {model_size!r}: {exc}"
        ) from exc


class AudioParser(Parser):
    """Transcribe an audio file into timestamped units."""

    suffixes = (".mp3", ".m4a", ".wav", ".flac", ".ogg", ".aac", ".mp4", ".m4b")
    source_kind = SourceKind.AUDIO

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    def parse(self, path: Path) -> ParsedDocument:
        self._settings.models_dir.mkdir(parents=True, exist_ok=True)
        model = _load_model(
            self._settings.whisper_model,
            self._settings.whisper_compute_type,
            str(self._settings.models_dir),
        )

        with stage(None, "transcribe", path=str(path)):
            try:
                segments, info = model.transcribe(
                    str(path),
                    beam_size=5,
                    vad_filter=True,
                    vad_parameters={"min_silence_duration_ms": 500},
                    condition_on_previous_text=False,
                )
                collected = [
                    (
                        float(segment.start),
                        float(segment.end),
                        segment.text.strip(),
                        float(getattr(segment, "avg_logprob", 0.0)),
                    )
                    for segment in segments
                ]
            except (OSError, RuntimeError, ValueError) as exc:
                raise TranscriptionUnavailableError(
                    f"transcription of {path} failed: {exc}"
                ) from exc

        kept = [item for item in collected if item[2] and item[3] >= MIN_SEGMENT_LOGPROB]
        dropped = len(collected) - len(kept)
        if not kept:
            raise ParseError(f"transcription produced no usable speech for {path}")

        units = self._group(kept)
        log.info(
            "ingest.audio.transcribed",
            path=str(path),
            language=info.language,
            duration_s=round(float(info.duration), 1),
            segments=len(kept),
            dropped=dropped,
            units=len(units),
        )
        return self._assemble(
            path,
            units,
            metadata={
                "detected_language": info.language,
                "duration_seconds": round(float(info.duration), 2),
                "segment_count": len(kept),
                "whisper_model": self._settings.whisper_model,
            },
        )

    # ------------------------------------------------------------------ internals

    @staticmethod
    def _group(segments: list[tuple[float, float, str, float]]) -> list[ParsedUnit]:
        """Batch consecutive segments into ~minute-long units, keeping per-segment times."""
        units: list[ParsedUnit] = []
        batch: list[tuple[float, float, str, float]] = []

        def flush() -> None:
            if not batch:
                return
            start, end = batch[0][0], batch[-1][1]
            builder = UnitBuilder(
                Locator(kind=LocatorKind.TIMESTAMP, start_seconds=start, end_seconds=end)
            )
            for seg_start, seg_end, text, _ in batch:
                builder.add(
                    text,
                    locator=Locator(
                        kind=LocatorKind.TIMESTAMP,
                        start_seconds=seg_start,
                        end_seconds=seg_end,
                    ),
                )
            if not builder.is_empty:
                units.append(builder.build())
            batch.clear()

        for segment in segments:
            batch.append(segment)
            span = batch[-1][1] - batch[0][0]
            chars = sum(len(item[2]) for item in batch)
            if span >= UNIT_TARGET_SECONDS or chars >= UNIT_TARGET_CHARS:
                flush()
        flush()
        return units

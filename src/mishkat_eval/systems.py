"""Systems metrics: latency per stage, peak memory, index build time, throughput.

Quality numbers without systems numbers are half a benchmark. A configuration that
gains two points of nDCG for eight seconds of latency is not obviously better, and the
only way a reader can judge that is if both are on the table — measured on named
hardware, which is why :func:`machine_profile` records the machine alongside the
numbers. A latency figure with no hardware attached means nothing.
"""

from __future__ import annotations

import platform
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import psutil

from mishkat.observability import Trace


def machine_profile() -> dict[str, str | int | float]:
    """Identify the machine these numbers were measured on."""
    memory = psutil.virtual_memory()
    profile: dict[str, str | int | float] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "cpu_count": psutil.cpu_count(logical=True) or 0,
        "total_memory_gb": round(memory.total / 1024**3, 1),
        "device": "cpu",
    }
    try:
        import torch

        profile["torch"] = torch.__version__
        if torch.backends.mps.is_available():
            profile["device"] = "mps"
        elif torch.cuda.is_available():
            profile["device"] = "cuda"
            profile["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        profile["torch"] = "not installed"
    return profile


def current_rss_mb() -> float:
    """Resident set size of this process, in MiB."""
    return round(psutil.Process().memory_info().rss / 1024**2, 1)


@dataclass(slots=True)
class MemoryWatermark:
    """Peak RSS observed while a block ran."""

    start_mb: float = 0.0
    peak_mb: float = 0.0

    @property
    def delta_mb(self) -> float:
        return round(self.peak_mb - self.start_mb, 1)

    def sample(self) -> None:
        self.peak_mb = max(self.peak_mb, current_rss_mb())


@contextmanager
def watch_memory() -> Iterator[MemoryWatermark]:
    """Track peak RSS across a block.

    Sampled rather than continuous: a background sampling thread would perturb the very
    latency numbers measured alongside it, and the caller samples at every stage
    boundary anyway, which is where the peaks are.
    """
    watermark = MemoryWatermark(start_mb=current_rss_mb())
    watermark.peak_mb = watermark.start_mb
    try:
        yield watermark
    finally:
        watermark.sample()


@dataclass(slots=True)
class StageAccumulator:
    """Collects per-stage durations across many requests."""

    samples: dict[str, list[float]] = field(default_factory=dict)

    def add_trace(self, trace: Trace) -> None:
        for stage in trace.stages:
            self.samples.setdefault(stage.stage, []).append(stage.duration_ms)
        self.samples.setdefault("total", []).append(trace.total_ms)

    def add(self, stage: str, duration_ms: float) -> None:
        self.samples.setdefault(stage, []).append(duration_ms)

    def report(self) -> dict[str, dict[str, float]]:
        from mishkat_eval.retrieval_metrics import latency_percentiles

        return {
            stage: {**latency_percentiles(values), "calls": float(len(values))}
            for stage, values in sorted(self.samples.items())
        }


@dataclass(slots=True)
class SystemsReport:
    """Everything measurable about how the system ran, not how well it scored."""

    machine: dict[str, str | int | float] = field(default_factory=machine_profile)
    peak_rss_mb: float = 0.0
    baseline_rss_mb: float = 0.0
    index_build_seconds: float = 0.0
    index_chunk_count: int = 0
    embedding_model: str = ""
    llm_model: str = ""
    stage_latency_ms: dict[str, dict[str, float]] = field(default_factory=dict)
    tokens_per_second: float = 0.0
    wall_clock_seconds: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "machine": self.machine,
            "peak_rss_mb": self.peak_rss_mb,
            "baseline_rss_mb": self.baseline_rss_mb,
            "index_build_seconds": self.index_build_seconds,
            "index_chunk_count": self.index_chunk_count,
            "embedding_model": self.embedding_model,
            "llm_model": self.llm_model,
            "stage_latency_ms": self.stage_latency_ms,
            "tokens_per_second": self.tokens_per_second,
            "wall_clock_seconds": self.wall_clock_seconds,
        }


@contextmanager
def timed() -> Iterator[list[float]]:
    """Measure a block's wall-clock duration in seconds into a one-element list."""
    holder: list[float] = [0.0]
    started = time.perf_counter()
    try:
        yield holder
    finally:
        holder[0] = round(time.perf_counter() - started, 3)

"""Systems metrics: latency per stage, peak memory, index build time, throughput.

Quality numbers without systems numbers are half a benchmark. A configuration that
gains two points of nDCG for eight seconds of latency is not obviously better, and the
only way a reader can judge that is if both are on the table — measured on named
hardware, which is why :func:`machine_profile` records the machine alongside the
numbers. A latency figure with no hardware attached means nothing.
"""

from __future__ import annotations

import platform
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import psutil

from mishkat.observability import Trace


def _cpu_name() -> str:
    """A human-readable CPU name.

    ``platform.processor()`` returns the bare string ``"arm"`` on Apple Silicon, which
    is useless in a benchmark header — "measured on arm" tells a reader nothing. macOS
    exposes the real name through sysctl, so ask for it and fall back gracefully.
    """
    if platform.system() == "Darwin":
        try:
            name = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            name = ""
        if name:
            return name
    return platform.processor() or platform.machine()


def machine_profile() -> dict[str, str | int | float]:
    """Identify the machine these numbers were measured on."""
    memory = psutil.virtual_memory()
    profile: dict[str, str | int | float] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": _cpu_name(),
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


def accelerator_memory_mb() -> float:
    """Memory the Metal/CUDA driver has allocated for this process, in MiB.

    **This is why peak RSS alone is a misleading number on Apple Silicon.** A process
    holding BGE-M3 and a 568M-parameter cross-encoder on MPS reported a peak RSS of
    188 MB in the first full evaluation run — the weights live in unified memory managed
    by the Metal driver, which does not appear in the process's resident set. Reporting
    that 188 MB as "peak memory" would have been precisely wrong, so the accelerator's
    own counter is reported alongside it and the total is what the benchmark quotes.
    """
    try:
        import torch
    except ImportError:
        return 0.0
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        driver = getattr(torch.mps, "driver_allocated_memory", None)
        if callable(driver):
            return round(float(driver()) / 1024**2, 1)
        return 0.0
    if torch.cuda.is_available():
        return round(float(torch.cuda.max_memory_allocated()) / 1024**2, 1)
    return 0.0


def system_memory_used_gb() -> float:
    """Memory in use across the whole machine, in GiB.

    The honest ceiling check for the 12 GB guardrail: on a unified-memory machine the
    only number that reflects what the model actually costs is system-wide.
    """
    memory = psutil.virtual_memory()
    return round((memory.total - memory.available) / 1024**3, 2)


@dataclass(slots=True)
class MemoryWatermark:
    """Peak memory observed while a block ran, across all three meaningful counters."""

    start_mb: float = 0.0
    peak_mb: float = 0.0
    peak_accelerator_mb: float = 0.0
    peak_system_gb: float = 0.0

    @property
    def delta_mb(self) -> float:
        return round(self.peak_mb - self.start_mb, 1)

    @property
    def peak_total_mb(self) -> float:
        """Process RSS plus accelerator allocation — what the model actually costs."""
        return round(self.peak_mb + self.peak_accelerator_mb, 1)

    def sample(self) -> None:
        self.peak_mb = max(self.peak_mb, current_rss_mb())
        self.peak_accelerator_mb = max(self.peak_accelerator_mb, accelerator_memory_mb())
        self.peak_system_gb = max(self.peak_system_gb, system_memory_used_gb())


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
    peak_accelerator_mb: float = 0.0
    peak_process_total_mb: float = 0.0
    peak_system_memory_gb: float = 0.0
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
            "peak_accelerator_mb": self.peak_accelerator_mb,
            "peak_process_total_mb": self.peak_process_total_mb,
            "peak_system_memory_gb": self.peak_system_memory_gb,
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

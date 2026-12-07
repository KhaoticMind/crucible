"""Abstract EngineAdapter interface for pluggable LLM inference engines."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from optimizer.config import WorkloadSpec
from optimizer.hardware.schema import HardwareProfile


@dataclass
class EngineCapabilities:
    engine_type: str
    supported_backends: list[str]
    supports_gguf: bool = True
    supports_bench_json: bool = True


@dataclass
class BuildArtifact:
    engine_name: str
    engine_type: str
    repo_path: Path
    build_dir: Path
    backend: str
    git_commit: str | None
    git_dirty: bool
    cmake_flags: list[str]
    binaries: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["repo_path"] = str(self.repo_path)
        d["build_dir"] = str(self.build_dir)
        return d


@dataclass
class BenchmarkSample:
    prefill_tps: float | None = None
    decode_tps: float | None = None
    prefill_time_s: float | None = None
    decode_time_s: float | None = None
    total_time_s: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EngineAdapter(Protocol):
    """Protocol implemented by all inference engine adapters."""

    engine_type: str

    def capabilities(self) -> EngineCapabilities:
        ...

    def build(
        self,
        engine_name: str,
        repo_path: Path,
        build_dir: Path,
        hardware: HardwareProfile,
        backend: str = "auto",
        extra_cmake_flags: list[str] | None = None,
    ) -> BuildArtifact:
        ...

    def benchmark_workload(
        self,
        artifact: BuildArtifact,
        model_path: Path,
        workload: WorkloadSpec,
        hardware: HardwareProfile,
        repetitions: int = 3,
        warmup_runs: int = 1,
    ) -> list[BenchmarkSample]:
        ...

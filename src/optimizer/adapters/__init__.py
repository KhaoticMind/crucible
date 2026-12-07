"""Engine adapter registry."""
from __future__ import annotations

from optimizer.adapters.base import BenchmarkSample, BuildArtifact, EngineAdapter, EngineCapabilities
from optimizer.adapters.llama_cpp import LlamaCppAdapter

ADAPTERS: dict[str, type[LlamaCppAdapter]] = {
    "llama_cpp": LlamaCppAdapter,
    "ik_llama_cpp": LlamaCppAdapter,
}


def get_adapter(engine_type: str) -> EngineAdapter:
    cls = ADAPTERS.get(engine_type)
    if not cls:
        supported = ", ".join(sorted(ADAPTERS))
        raise ValueError(f"Unknown engine type '{engine_type}'. Supported: {supported}")
    return cls()


__all__ = [
    "BenchmarkSample",
    "BuildArtifact",
    "EngineAdapter",
    "EngineCapabilities",
    "LlamaCppAdapter",
    "get_adapter",
]

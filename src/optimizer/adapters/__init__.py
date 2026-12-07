"""Engine adapter registry (Phase 1 & Phase 6 multi-engine support)."""
from __future__ import annotations

from typing import Callable

from optimizer.adapters.base import BenchmarkSample, BuildArtifact, EngineAdapter, EngineCapabilities
from optimizer.adapters.custom import CustomAdapter
from optimizer.adapters.llama_cpp import LlamaCppAdapter
from optimizer.adapters.strata import StrataAdapter
from optimizer.adapters.vllm import VllmAdapter

ADAPTERS: dict[str, Callable[[], EngineAdapter]] = {
    "llama_cpp": LlamaCppAdapter,
    "ik_llama_cpp": LlamaCppAdapter,
    "strata": StrataAdapter,
    "vllm": VllmAdapter,
    "custom": CustomAdapter,
}


def get_adapter(engine_type: str) -> EngineAdapter:
    factory = ADAPTERS.get(engine_type)
    if not factory:
        supported = ", ".join(sorted(ADAPTERS))
        raise ValueError(f"Unknown engine type '{engine_type}'. Supported: {supported}")
    return factory()


__all__ = [
    "ADAPTERS",
    "BenchmarkSample",
    "BuildArtifact",
    "CustomAdapter",
    "EngineAdapter",
    "EngineCapabilities",
    "LlamaCppAdapter",
    "StrataAdapter",
    "VllmAdapter",
    "get_adapter",
]

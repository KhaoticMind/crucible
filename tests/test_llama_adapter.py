"""Unit tests for LlamaCppAdapter and baseline runner."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from optimizer.adapters.base import BenchmarkSample, BuildArtifact, EngineCapabilities
from optimizer.adapters.llama_cpp import parse_llama_bench_json, select_cmake_flags
from optimizer.config import WorkloadSpec, WorkloadSuite
from optimizer.evaluation.runner import run_baseline_suite
from optimizer.hardware.schema import (
    CPUInfo,
    GPUInfo,
    HardwareProfile,
    InterconnectInfo,
    MemoryInfo,
    OSInfo,
    ToolchainInfo,
)
from optimizer.storage.db import ExperimentStore


def _make_hw(cc: str = "8.6") -> HardwareProfile:
    return HardwareProfile(
        schema_version="1.0",
        collected_at="2026-12-06T00:00:00+00:00",
        hostname="dev",
        os=OSInfo(system="Linux", release="6.12", version="test", machine="x86_64"),
        cpu=CPUInfo(vendor="Intel", model="i5-13450HX", architecture="x86_64", physical_cores=10, logical_cores=16),
        memory=MemoryInfo(total_gib=46.0),
        gpus=[GPUInfo(index=0, vendor="nvidia", name="RTX 3050", backend="cuda", vram_gib=6.0, compute_capability=cc)],
        interconnect=InterconnectInfo(),
        toolchain=ToolchainInfo(
            python_version="3.13.5",
            compilers={"g++": "14", "nvcc": "13.4"},
            build_tools={"cmake": "3.30", "ninja": "1.12", "ccache": "4.10"},
            cuda_home="/usr/local/cuda",
            nvcc_path="/usr/local/cuda/bin/nvcc",
        ),
    )


class _FakeAdapter:
    engine_type = "llama_cpp"

    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(engine_type="llama_cpp", supported_backends=["cuda", "cpu"])

    def build(self, *args, **kwargs) -> BuildArtifact:  # type: ignore[no-untyped-def]
        raise NotImplementedError

    def benchmark_workload(
        self,
        artifact: BuildArtifact,
        model_path: Path,
        workload: WorkloadSpec,
        hardware: HardwareProfile,
        repetitions: int = 3,
        warmup_runs: int = 1,
    ) -> list[BenchmarkSample]:
        return [
            BenchmarkSample(prefill_tps=500.0 + i * 10, decode_tps=50.0 + i, total_time_s=3.5 - i * 0.05)
            for i in range(repetitions)
        ]


class TestLlamaCppAdapter(unittest.TestCase):
    def test_select_cmake_flags_cuda(self) -> None:
        hw = _make_hw("8.6")
        backend, flags = select_cmake_flags(hw, backend="auto")
        self.assertEqual(backend, "cuda")
        self.assertIn("-DGGML_CUDA=ON", flags)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=86", flags)
        self.assertIn("-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc", flags)
        self.assertIn("-DCMAKE_CXX_COMPILER_LAUNCHER=ccache", flags)

        # Verify portability to Blackwell (RTX 5060 Ti, CC 12.0)
        hw_blackwell = _make_hw("12.0")
        backend2, flags2 = select_cmake_flags(hw_blackwell, backend="auto")
        self.assertEqual(backend2, "cuda")
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=120", flags2)

    def test_parse_llama_bench_json(self) -> None:
        fake_out = "ggml_cuda_init: found 1 CUDA devices\n" + json.dumps(
            [
                {"n_prompt": 512, "n_gen": 0, "avg_ts": 900.0, "samples_ts": [890.0, 900.0, 910.0]},
                {"n_prompt": 0, "n_gen": 128, "avg_ts": 60.0, "samples_ts": [59.0, 60.0, 61.0]},
            ]
        )
        samples = parse_llama_bench_json(fake_out, prompt_tokens=512, output_tokens=128)
        self.assertEqual(len(samples), 3)
        self.assertAlmostEqual(samples[1].prefill_tps or 0.0, 900.0)
        self.assertAlmostEqual(samples[1].decode_tps or 0.0, 60.0)
        self.assertIsNotNone(samples[1].total_time_s)

    def test_baseline_runner_persists_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ExperimentStore(Path(tmp) / "experiments.db")
            hw = _make_hw("8.6")
            store.register_engine("llama_cpp", "llama_cpp", Path(tmp))

            artifact = BuildArtifact(
                engine_name="llama_cpp",
                engine_type="llama_cpp",
                repo_path=Path(tmp),
                build_dir=Path(tmp),
                backend="cuda",
                git_commit="deadbeef",
                git_dirty=False,
                cmake_flags=[],
                binaries={"llama-bench": "/fake/llama-bench"},
            )
            suite = WorkloadSuite(
                name="unit_suite",
                workloads=[
                    WorkloadSpec(name="short", prompt_tokens=512, output_tokens=128, weight=0.5),
                    WorkloadSpec(name="long", prompt_tokens=2048, output_tokens=256, weight=0.5),
                ],
                repetitions=3,
                warmup_runs=0,
                cooldown_seconds=0.0,
            )
            summary = run_baseline_suite(
                adapter=_FakeAdapter(),
                artifact=artifact,
                model_path=Path(tmp) / "fake.gguf",
                suite=suite,
                hardware=hw,
                store=store,
            )
            self.assertEqual(len(summary["workloads"]), 2)
            self.assertGreater(summary["weighted_decode_tps"], 0.0)
            runs = store.list_benchmark_runs()
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0]["status"], "completed")


if __name__ == "__main__":
    unittest.main()

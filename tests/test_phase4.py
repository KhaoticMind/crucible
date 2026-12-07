"""Unit tests for Phase 4 profiling: nsys/perf parsers, bottleneck tags, SQLite & researcher injection."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from optimizer.agents.researcher import build_researcher_prompt
from optimizer.hardware.schema import (
    CPUInfo,
    GPUInfo,
    HardwareProfile,
    InterconnectInfo,
    MemoryInfo,
    OSInfo,
    ToolchainInfo,
)
from optimizer.profiling.collectors import parse_nsys_csv_output, parse_perf_report_stdio
from optimizer.profiling.schema import KernelHotspot, ProfileReport, classify_bottlenecks
from optimizer.storage.db import ExperimentStore


def _hw() -> HardwareProfile:
    return HardwareProfile(
        schema_version="1.0",
        collected_at="2026-12-06T00:00:00+00:00",
        hostname="dev",
        os=OSInfo(system="Linux", release="6.12", version="test", machine="x86_64"),
        cpu=CPUInfo(vendor="Intel", model="i5-13450HX", architecture="x86_64", physical_cores=10, logical_cores=16),
        memory=MemoryInfo(total_gib=46.75),
        gpus=[GPUInfo(index=0, vendor="nvidia", name="RTX 3050", backend="cuda", vram_gib=6.0, compute_capability="8.6")],
        interconnect=InterconnectInfo(),
        toolchain=ToolchainInfo(python_version="3.13.5", nvcc_path="/usr/local/cuda/bin/nvcc"),
    )


class TestPhase4Profiling(unittest.TestCase):
    def test_parse_nsys_csv_and_bottlenecks(self) -> None:
        sample_csv = """Generating SQLite file...
Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name
52.4,1200000000,6400,187500.0,185000.0,150000.0,220000.0,5000.0,"mul_mat_vec_q<(ggml_type)12, 1, false>"
21.6,495000000,1200,412500.0,410000.0,390000.0,450000.0,8000.0,"mul_mat_q<(ggml_type)12, 64, true>"
8.5,195000000,18000,10833.0,10500.0,9000.0,14000.0,600.0,"rms_norm_f32"

Time (%),Total Time (ns),Count,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Operation
82.0,350000000,400,875000.0,860000.0,500000.0,1200000.0,50000.0,"[CUDA memcpy Host-to-Device]"
18.0,75000000,200,375000.0,370000.0,200000.0,500000.0,20000.0,"[CUDA memcpy Device-to-Host]"
"""
        kernels, memcpys = parse_nsys_csv_output(sample_csv)
        self.assertEqual(len(kernels), 3)
        self.assertEqual(len(memcpys), 2)
        self.assertIn("mul_mat_vec_q", kernels[0].name)
        self.assertAlmostEqual(kernels[0].time_pct, 52.4)
        self.assertAlmostEqual(kernels[0].total_time_ms, 1200.0)
        self.assertAlmostEqual(kernels[2].avg_us, 10.83, places=1)

        tags, summary = classify_bottlenecks(kernels, memcpys)
        self.assertIn("high_kernel_concentration", tags)
        self.assertIn("decode_mmvq_dominant", tags)
        self.assertIn("small_kernel_launch_overhead", tags)
        self.assertIn("pcie_transfer_overhead", tags)
        self.assertTrue(len(summary) > 10)

    def test_parse_perf_report_stdio(self) -> None:
        sample_perf = """# Overhead  Command      Shared Object      Symbol
  38.45%  llama-bench  libggml-cpu.so     [.] ggml_vec_dot_q4_K_q8_K
  14.10%  llama-bench  libggml-cpu.so     [.] ggml_compute_forward_mul_mat
   4.02%  llama-bench  libc.so.6          [.] memcpy
"""
        syms = parse_perf_report_stdio(sample_perf)
        self.assertEqual(len(syms), 3)
        self.assertEqual(syms[0].name, "ggml_vec_dot_q4_K_q8_K")
        self.assertAlmostEqual(syms[0].time_pct, 38.45)

    def test_profile_sqlite_and_researcher_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ExperimentStore(Path(tmp) / "experiments.db")
            hw = _hw()
            store.register_engine("llama_cpp", "llama_cpp", Path(tmp))

            rep = ProfileReport(
                profiler="nsys",
                engine_name="llama_cpp",
                hardware_fingerprint=hw.fingerprint(),
                model_name="Qwen3.5-4B-Q4_K_M.gguf",
                backend="cuda",
                collected_at="2026-12-06T20:00:00+00:00",
                top_kernels=[KernelHotspot("mul_mat_vec_q", 55.0, 1200.0, 5000, 240.0, "cuda_kernel")],
                bottleneck_tags=["decode_mmvq_dominant"],
                bottleneck_summary="MMVQ dominates decode.",
            )
            pid = store.save_profile(rep.to_dict())
            self.assertGreaterEqual(pid, 1)

            loaded_raw = store.get_latest_profile("llama_cpp", hw.fingerprint(), "Qwen3.5-4B-Q4_K_M.gguf")
            self.assertIsNotNone(loaded_raw)
            assert loaded_raw is not None
            loaded = ProfileReport.from_dict(loaded_raw)
            self.assertEqual(loaded.profiler, "nsys")

            prompt = build_researcher_prompt(
                engine_name="llama_cpp",
                hardware=hw,
                baseline_summary={"weighted_decode_tps": 50.11},
                history=[],
                profile_evidence=loaded.compact_for_agent(),
            )
            self.assertIn("mul_mat_vec_q", prompt)
            self.assertIn("decode_mmvq_dominant", prompt)


if __name__ == "__main__":
    unittest.main()

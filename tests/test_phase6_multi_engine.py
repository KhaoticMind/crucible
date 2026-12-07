"""Unit tests for Phase 6 multi-engine adapters, --model export-best, and runtime self-repair."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from optimizer.adapters import CustomAdapter, StrataAdapter, VllmAdapter, get_adapter
from optimizer.config import WorkloadSpec
from optimizer.experiments.manager import export_best_patch
from optimizer.hardware.schema import (
    CPUInfo,
    GPUInfo,
    HardwareProfile,
    InterconnectInfo,
    MemoryInfo,
    OSInfo,
    ToolchainInfo,
)
from optimizer.orchestrator.loop import _is_repairable_error
from optimizer.storage.db import ExperimentStore


def _hw() -> HardwareProfile:
    return HardwareProfile(
        schema_version="1.0",
        collected_at="2026-12-07T00:00:00+00:00",
        hostname="dev",
        os=OSInfo(system="Linux", release="6.12", version="test", machine="x86_64"),
        cpu=CPUInfo(vendor="Intel", model="i5-13450HX", architecture="x86_64", physical_cores=10, logical_cores=16),
        memory=MemoryInfo(total_gib=46.75),
        gpus=[GPUInfo(index=0, vendor="nvidia", name="RTX 3050", backend="cuda", vram_gib=6.0, compute_capability="8.6")],
        interconnect=InterconnectInfo(),
        toolchain=ToolchainInfo(python_version="3.13.5", nvcc_path="/usr/local/cuda/bin/nvcc"),
    )


class TestPhase6MultiEngine(unittest.TestCase):
    def test_adapter_registry_all_engines(self) -> None:
        self.assertIsInstance(get_adapter("strata"), StrataAdapter)
        self.assertIsInstance(get_adapter("vllm"), VllmAdapter)
        self.assertIsInstance(get_adapter("custom"), CustomAdapter)
        self.assertTrue(get_adapter("strata").capabilities().supports_gguf)
        self.assertFalse(get_adapter("vllm").capabilities().supports_gguf)

    def test_custom_adapter_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "my_engine"
            repo.mkdir()
            build_dir = root / "build"
            model = root / "dummy.gguf"
            model.write_bytes(b"GGUF")

            bench_script = repo / "bench.py"
            bench_script.write_text(
                'import json; print(json.dumps({"prefill_tps": 1500.0, "decode_tps": 80.5, "total_time_s": 2.1}))\n',
                encoding="utf-8",
            )
            manifest = repo / "custom_engine.toml"
            py = sys.executable
            manifest.write_text(
                f'[engine]\n'
                f'build_cmd = "{py} -c \'print(1)\'"\n'
                f'bench_cmd = "{py} {bench_script} --model {{model}} --p {{prompt_tokens}} --n {{output_tokens}}"\n',
                encoding="utf-8",
            )

            adapter = CustomAdapter()
            hw = _hw()
            art = adapter.build("my_custom", repo, build_dir, hw, backend="cpu")
            self.assertEqual(art.engine_type, "custom")

            wl = WorkloadSpec(name="w1", prompt_tokens=512, output_tokens=128)
            samples = adapter.benchmark_workload(art, model, wl, hw, repetitions=2, warmup_runs=1)
            self.assertEqual(len(samples), 2)
            self.assertAlmostEqual(samples[0].prefill_tps or 0.0, 1500.0)
            self.assertAlmostEqual(samples[0].decode_tps or 0.0, 80.5)
            self.assertAlmostEqual(samples[0].total_time_s or 0.0, 2.1)

    def test_export_best_patch_filtered_by_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ExperimentStore(Path(tmp) / "experiments.db")
            store.register_engine("llama_cpp", "llama_cpp", Path(tmp))

            r_a = store.create_benchmark_run("baseline", "llama_cpp", None, "hw1", "s1", "/model_a.gguf")
            store.finish_benchmark_run(r_a, "completed", {})
            r_b = store.create_benchmark_run("baseline", "llama_cpp", None, "hw1", "s1", "/model_b.gguf")
            store.finish_benchmark_run(r_b, "completed", {})

            e_a = store.create_experiment("llama_cpp", "hw1", "Opt A", "Change A")
            store.update_experiment(e_a, status="accepted", score_s=1.20, baseline_run_id=r_a, patch_diff="diff_A")
            e_b = store.create_experiment("llama_cpp", "hw1", "Opt B", "Change B")
            store.update_experiment(e_b, status="accepted", score_s=1.05, baseline_run_id=r_b, patch_diff="diff_B")

            res_b = export_best_patch(store, "llama_cpp", "hw1", model_name="model_b.gguf")
            self.assertEqual(res_b["experiment_id"], e_b)
            self.assertEqual(res_b["patch_diff"], "diff_B")

    def test_runtime_crash_triggers_self_repair(self) -> None:
        self.assertTrue(_is_repairable_error(RuntimeError("CMake build failed (exit 1)")))
        self.assertTrue(_is_repairable_error(RuntimeError("llama-bench failed for workload 'short' (exit -6)")))
        self.assertTrue(_is_repairable_error(RuntimeError("llama-server exited prematurely (code 134)")))
        self.assertTrue(_is_repairable_error(RuntimeError("Remote end closed connection without response")))
        self.assertFalse(_is_repairable_error(ValueError("No matching baseline run found")))


if __name__ == "__main__":
    unittest.main()

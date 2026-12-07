"""Unit tests for SQLite ExperimentStore."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from optimizer.hardware.probes import discover_hardware
from optimizer.storage.db import ExperimentStore


class TestExperimentStore(unittest.TestCase):
    def test_full_persistence_cycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = ExperimentStore(Path(tmp) / "experiments.db")

            hw = discover_hardware(measure=False)
            hw_id = db.save_hardware_profile(hw)
            self.assertGreaterEqual(hw_id, 1)
            loaded_hw = db.get_latest_hardware_profile()
            self.assertIsNotNone(loaded_hw)
            assert loaded_hw is not None
            self.assertEqual(loaded_hw.fingerprint(), hw.fingerprint())

            db.register_engine("llama_cpp", "llama_cpp", Path(tmp))
            eng = db.get_engine("llama_cpp")
            self.assertIsNotNone(eng)
            assert eng is not None
            self.assertEqual(eng["engine_type"], "llama_cpp")

            build_id = db.save_build(
                engine_name="llama_cpp",
                hardware_fingerprint=hw.fingerprint(),
                git_commit="abc123",
                git_dirty=False,
                backend="cuda",
                build_dir=Path(tmp) / "build",
                cmake_flags=["-DGGML_CUDA=ON"],
                binaries={"llama-bench": "/tmp/llama-bench"},
            )
            latest_build = db.get_latest_build("llama_cpp", hw.fingerprint())
            self.assertIsNotNone(latest_build)
            assert latest_build is not None
            self.assertEqual(latest_build["id"], build_id)
            self.assertEqual(latest_build["cmake_flags"], ["-DGGML_CUDA=ON"])

            run_id = db.create_benchmark_run(
                run_kind="baseline",
                engine_name="llama_cpp",
                build_id=build_id,
                hardware_fingerprint=hw.fingerprint(),
                suite_name="default",
                model_path=Path("/models/test.gguf"),
            )
            db.save_workload_result(
                run_id=run_id,
                workload_name="short_chat",
                weight=1.0,
                prompt_tokens=512,
                output_tokens=128,
                prefill_tps_mean=800.0,
                prefill_tps_stdev=10.0,
                decode_tps_mean=65.0,
                decode_tps_stdev=1.2,
                total_time_s_mean=2.61,
                raw_samples=[],
            )
            db.finish_benchmark_run(
                run_id=run_id,
                status="completed",
                summary={"weighted_decode_tps": 65.0, "weighted_prefill_tps": 800.0},
            )

            runs = db.list_benchmark_runs()
            self.assertEqual(len(runs), 1)
            self.assertEqual(runs[0]["status"], "completed")
            self.assertEqual(runs[0]["summary"]["weighted_decode_tps"], 65.0)
            wl_rows = db.get_workload_results(run_id)
            self.assertEqual(len(wl_rows), 1)
            self.assertEqual(wl_rows[0]["workload_name"], "short_chat")


if __name__ == "__main__":
    unittest.main()

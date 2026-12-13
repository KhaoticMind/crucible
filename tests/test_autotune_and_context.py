"""Unit tests for agentic autotuner, cuda_api_sum parsing, scope cooldown, and runtime_configs."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from optimizer.agents.autotuner import parse_runtime_config_json
from optimizer.hardware.telemetry import TelemetrySnapshot, summarize_telemetry_samples
from optimizer.profiling.collectors import parse_nsys_csv_reports
from optimizer.search.strategies import detect_stalled_scopes
from optimizer.storage.db import ExperimentStore


class TestAutotuneAndContext(unittest.TestCase):
    def test_parse_nsys_cuda_api_sum(self) -> None:
        sample = """Time (%),Total Time (ns),Num Calls,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name
62.5,500000000,12000,41666.0,40000.0,1000.0,90000.0,2000.0,"cudaStreamSynchronize"
25.0,200000000,45000,4444.0,4000.0,2000.0,15000.0,500.0,"cudaLaunchKernel"
"""
        kernels, memcpys, apis = parse_nsys_csv_reports(sample)
        self.assertEqual(len(kernels), 0)
        self.assertEqual(len(memcpys), 0)
        self.assertEqual(len(apis), 2)
        self.assertEqual(apis[0].name, "cudaStreamSynchronize")
        self.assertEqual(apis[0].instances, 12000)
        self.assertEqual(apis[0].category, "cuda_api")

    def test_detect_stalled_scopes_resets_on_accept(self) -> None:
        exps = [
            {"id": "exp_0004", "hardware_fingerprint": "hw1", "status": "rejected", "scope": ["mmvq.cu"]},
            {"id": "exp_0003", "hardware_fingerprint": "hw1", "status": "rejected", "scope": ["mmvq.cu"]},
            {"id": "exp_0002", "hardware_fingerprint": "hw1", "status": "accepted", "scope": ["mmq.cu"]},
            {"id": "exp_0001", "hardware_fingerprint": "hw1", "status": "rejected", "scope": ["mmq.cu"]},
        ]
        stalled = detect_stalled_scopes(exps, "hw1", consecutive_rejections=2)
        self.assertEqual(stalled, ["mmvq.cu"])

        # Sliding window expires old stalls & ignores no-code-change aborts
        exps_sliding = [
            {"id": "exp_0009", "hardware_fingerprint": "hw1", "status": "rejected", "scope": ["a.cu"], "decision_reason": "Rejected: agent produced no code changes in worktree."},
            {"id": "exp_0008", "hardware_fingerprint": "hw1", "status": "rejected", "scope": ["a.cu"], "decision_reason": "Rejected: agent produced no code changes in worktree."},
            {"id": "exp_0007", "hardware_fingerprint": "hw1", "status": "rejected", "scope": ["b.cu"]},
            {"id": "exp_0006", "hardware_fingerprint": "hw1", "status": "rejected", "scope": ["c.cu"]},
            {"id": "exp_0005", "hardware_fingerprint": "hw1", "status": "rejected", "scope": ["d.cu"]},
            {"id": "exp_0004", "hardware_fingerprint": "hw1", "status": "rejected", "scope": ["e.cu"]},
            {"id": "exp_0003", "hardware_fingerprint": "hw1", "status": "rejected", "scope": ["f.cu"]},
            {"id": "exp_0002", "hardware_fingerprint": "hw1", "status": "rejected", "scope": ["old.cu"]},
            {"id": "exp_0001", "hardware_fingerprint": "hw1", "status": "rejected", "scope": ["old.cu"]},
        ]
        self.assertEqual(detect_stalled_scopes(exps_sliding, "hw1", consecutive_rejections=2, window=5), [])

        # When newest experiment is accepted, nothing is stalled
        exps_with_win = [
            {"id": "exp_0005", "hardware_fingerprint": "hw1", "status": "accepted", "scope": ["mmvq.cu"]},
            *exps,
        ]
        self.assertEqual(detect_stalled_scopes(exps_with_win, "hw1", consecutive_rejections=2), [])

    def test_parse_runtime_config_json(self) -> None:
        raw = '```json\n{"hypothesis": "Enable FA", "extra_args": ["--flash-attn", "on", "-ub", "1024"]}\n```'
        cfg = parse_runtime_config_json(raw)
        self.assertEqual(cfg.extra_args, ["--flash-attn", "on", "-ub", "1024"])

        with self.assertRaises(ValueError):
            parse_runtime_config_json('{"hypothesis": "Bad", "extra_args": ["--port", "9999"]}')

    def test_runtime_configs_and_all_suite_baselines_storage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ExperimentStore(Path(tmp) / "experiments.db")
            store.register_engine("llama_cpp", "llama_cpp", Path(tmp))

            r1 = store.create_benchmark_run("baseline", "llama_cpp", None, "hw1", "default_phase1", "/m.gguf")
            store.finish_benchmark_run(r1, "completed", {"weighted_decode_tps": 50.1})
            r2 = store.create_benchmark_run("baseline", "llama_cpp", None, "hw1", "agentic_v1", "/m.gguf")
            store.finish_benchmark_run(r2, "completed", {"weighted_decode_tps": 49.6, "weighted_cache_hit_ratio": 0.65})

            all_b = store.get_latest_baselines_all_suites("llama_cpp", "hw1", "m.gguf")
            self.assertEqual(set(all_b.keys()), {"default_phase1", "agentic_v1"})

            cid = store.save_runtime_config(
                engine_name="llama_cpp",
                hardware_fingerprint="hw1",
                suite_name="agentic_v1",
                model_name="m.gguf",
                hypothesis="Enable FA + cache-ram",
                extra_args=["-fa", "on", "--cache-ram", "2048"],
                score_s=1.08,
                quality_passed=True,
                accepted=True,
                decision_reason="Accepted",
            )
            self.assertGreaterEqual(cid, 1)
            best = store.get_best_runtime_config("llama_cpp", "hw1", "agentic_v1", "m.gguf")
            self.assertIsNotNone(best)
            assert best is not None
            self.assertEqual(best["extra_args"], ["-fa", "on", "--cache-ram", "2048"])

    def test_summarize_telemetry_samples(self) -> None:
        samples = [
            TelemetrySnapshot(
                timestamp="t1",
                cpu_load_1m=2.0,
                gpu_temp_c=60.0,
                gpu_power_w=35.0,
                gpu_vram_used_mib=2500,
                gpu_vram_free_mib=3644,
                gpu_vram_total_mib=6144,
                gpu_util_pct=40.0,
            ),
            TelemetrySnapshot(
                timestamp="t2",
                cpu_load_1m=4.5,
                gpu_temp_c=68.0,
                gpu_power_w=55.0,
                gpu_vram_used_mib=5200,
                gpu_vram_free_mib=944,
                gpu_vram_total_mib=6144,
                gpu_util_pct=80.0,
            ),
        ]
        s = summarize_telemetry_samples(samples)
        self.assertEqual(s["samples"], 2)
        self.assertEqual(s["vram_used_peak_mib"], 5200)
        self.assertEqual(s["vram_free_min_mib"], 944)
        self.assertEqual(s["gpu_util_mean_pct"], 60.0)
        self.assertEqual(s["gpu_temp_max_c"], 68.0)

    def test_resource_headroom_and_contention_synthesis(self) -> None:
        from unittest import mock

        from optimizer.agents.researcher import (
            _compute_resource_headroom_and_contention,
            build_researcher_prompt,
        )
        from optimizer.experiments.manager import wait_for_system_quiescence
        from optimizer.hardware import discover_hardware
        from optimizer.hardware.schema import GPUInfo

        hw = discover_hardware(measure=False)
        hw.cpu.physical_cores = 8
        hw.cpu.memory_bandwidth_gbps = 27.0
        hw.gpus = [
            GPUInfo(
                index=0,
                vendor="nvidia",
                name="Synthetic GPU",
                backend="cuda",
                vram_gib=16.0,
                power_limit_w=180.0,
                memory_bandwidth_gbps=380.0,
                compute_capability="12.0",
                sm_count=36,
            )
        ]
        hw.interconnect.pcie_h2d_gbps = 14.0

        baseline_summary = {
            "weighted_decode_tps": 83.0,
            "runtime_telemetry": {
                "gpu_util_mean_pct": 76.0,
                "gpu_power_mean_w": 100.0,
                "vram_used_peak_mib": 14500,
                "vram_free_min_mib": 1350,
                "vram_total_mib": 16300,
                "cpu_load_max_1m": 1.6,
            },
        }
        profile_ev = {
            "top_kernels": [
                {"name": "cache_fill", "total_time_ms": 31500.0, "instances": 880000, "avg_us": 35.8},
                {"name": "quantize_q8_1", "total_time_ms": 11000.0, "instances": 3900000, "avg_us": 2.8},
                {"name": "mul_mat_vec_q", "total_time_ms": 57500.0, "instances": 2000000, "avg_us": 28.7},
            ],
            "memcpy_ops": [
                {"name": "[CUDA memcpy Host-to-Device]", "total_time_ms": 6200.0, "instances": 280000},
            ],
            "cuda_api_ops": [
                {"name": "cudaStreamSynchronize", "total_time_ms": 88000.0, "instances": 77000},
            ],
        }
        diag = _compute_resource_headroom_and_contention(hw, baseline_summary, profile_ev)
        idle = diag["idle_and_headroom"]
        cont = diag["contention_vs_compute"]
        opps = diag["structural_opportunities"]

        self.assertEqual(idle["gpu_idle_or_stalled_pct"], 24.0)
        self.assertEqual(idle["gpu_power_headroom_w"], 80.0)
        self.assertEqual(idle["vram_free_min_mib"], 1350)
        self.assertEqual(idle["cpu_estimated_idle_pct"], 80.0)
        self.assertEqual(cont["micro_kernel_calls"], 3900000)
        self.assertEqual(cont["data_movement_or_prep_share_of_top_pct"], 42.5)
        self.assertEqual(cont["host_device_sync_calls"], 77000)
        joined = " ".join(opps)
        self.assertIn("stalled/underutilized", joined)
        self.assertIn("faster than PCIe H2D", joined)
        self.assertIn("unused at peak", joined)
        self.assertIn("kernel/graph fusion", joined.lower())

        prompt = build_researcher_prompt("llama_cpp", hw, baseline_summary, [], profile_ev)
        self.assertIn("resource_headroom_and_contention", prompt)

        # Quiescence should return immediately when load is low
        with mock.patch("os.getloadavg", return_value=(1.0, 1.0, 1.0)):
            self.assertEqual(wait_for_system_quiescence(hw, max_wait_s=5.0), 0.0)

    def test_codex_env_inheritance_gpu_access_and_correctness_repair(self) -> None:
        from optimizer.agents.runner import build_agent_command
        from optimizer.experiments.manager import CorrectnessFailureError
        from optimizer.orchestrator.loop import (
            _is_repairable_error,
            _snapshot_control_plane,
            _verify_control_plane_integrity,
        )
        from optimizer.validation.correctness import CorrectnessResult

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pfile = root / "p.md"
            pfile.write_text("hi", encoding="utf-8")

            cmd_safe = build_agent_command("codex", root, "hi", pfile, read_only=False, agent_gpu_access=False)
            self.assertIn("shell_environment_policy.inherit=all", cmd_safe)
            self.assertIn("workspace-write", cmd_safe)
            self.assertNotIn("danger-full-access", cmd_safe)

            cmd_gpu = build_agent_command("codex", root, "hi", pfile, read_only=False, agent_gpu_access=True)
            self.assertIn("shell_environment_policy.inherit=all", cmd_gpu)
            self.assertIn("danger-full-access", cmd_gpu)

            # Read-only researcher must stay read-only even if agent_gpu_access=True
            cmd_ro = build_agent_command("codex", root, "hi", pfile, read_only=True, agent_gpu_access=True)
            self.assertIn("read-only", cmd_ro)

            # CorrectnessFailureError is repairable and carries output diff details
            cres = CorrectnessResult(
                passed=False,
                optimization_class="A_equivalent",
                prompts_tested=1,
                exact_matches=0,
                similarity_mean=0.4,
                reason="Mismatch",
                details=[{"prompt": "p1", "baseline_output": "hello", "candidate_output": "world", "exact_match": False, "similarity": 0.4}],
            )
            err = CorrectnessFailureError(cres)
            self.assertTrue(_is_repairable_error(err))
            self.assertIn("Expected : hello", str(err))
            self.assertIn("Got      : world", str(err))

            # Control-plane integrity guard detects unauthorized edits
            (root / "src").mkdir()
            f = root / "src" / "x.py"
            f.write_text("v1", encoding="utf-8")
            snap = _snapshot_control_plane(root)
            _verify_control_plane_integrity(root, snap)
            f.write_text("v2", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                _verify_control_plane_integrity(root, snap)


if __name__ == "__main__":
    unittest.main()

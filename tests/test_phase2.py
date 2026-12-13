"""Unit tests for Phase 2 modules: worktrees, FTS5 memory, correctness, comparison, agents."""
from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from optimizer.agents.runner import build_implementer_prompt, run_coding_agent
from optimizer.evaluation.compare import compare_runs
from optimizer.hardware.schema import (
    CPUInfo,
    GPUInfo,
    HardwareProfile,
    InterconnectInfo,
    MemoryInfo,
    OSInfo,
    ToolchainInfo,
)
from optimizer.sandbox.worktree import (
    apply_patch,
    capture_diff,
    create_worktree,
    list_modified_files,
    remove_worktree,
)
from optimizer.storage.db import ExperimentStore
from optimizer.validation.correctness import evaluate_outputs


def _sample_hw() -> HardwareProfile:
    return HardwareProfile(
        schema_version="1.0",
        collected_at="2026-12-06T00:00:00+00:00",
        hostname="dev",
        os=OSInfo(system="Linux", release="6.12", version="test", machine="x86_64"),
        cpu=CPUInfo(
            vendor="Intel",
            model="i5-13450HX",
            architecture="x86_64",
            physical_cores=10,
            logical_cores=16,
            isa=["avx2", "fma"],
            memory_bandwidth_gbps=43.85,
        ),
        memory=MemoryInfo(total_gib=46.75),
        gpus=[
            GPUInfo(
                index=0,
                vendor="nvidia",
                name="RTX 3050",
                backend="cuda",
                vram_gib=6.0,
                compute_capability="8.6",
                memory_bandwidth_gbps=156.59,
            )
        ],
        interconnect=InterconnectInfo(pcie_h2d_gbps=12.07, pcie_d2h_gbps=11.36, transfer_latency_us=4.74),
        toolchain=ToolchainInfo(python_version="3.13.5", nvcc_path="/usr/local/cuda/bin/nvcc"),
    )


def _init_temp_git_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(repo_dir), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.name", "Test"], check=True)
    (repo_dir / "kernel.cu").write_text("// baseline kernel\nint version() { return 1; }\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_dir), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-q", "-m", "initial"], check=True)


class TestPhase2(unittest.TestCase):
    def test_worktree_create_diff_apply_remove(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            worktrees = root / "worktrees"
            _init_temp_git_repo(repo)

            wt1 = create_worktree(repo, worktrees, "exp_0001")
            self.assertTrue(wt1.worktree_path.exists())
            (wt1.worktree_path / "kernel.cu").write_text(
                "// optimized kernel\nint version() { return 2; }\n",
                encoding="utf-8",
            )
            # Also create a brand-new untracked source file and an ignored binary artifact
            (wt1.worktree_path / "repack_helper.cuh").write_text(
                "#pragma once\ninline int helper() { return 42; }\n",
                encoding="utf-8",
            )
            (wt1.worktree_path / "temp.o").write_bytes(b"\x7fELF\x00\x01")
            diff1 = capture_diff(wt1.worktree_path, wt1.base_commit)
            self.assertIn("return 2;", diff1)
            self.assertIn("repack_helper.cuh", diff1)
            self.assertIn("return 42;", diff1)
            self.assertNotIn("temp.o", diff1)
            mod_files = list_modified_files(wt1.worktree_path, wt1.base_commit)
            self.assertIn("kernel.cu", mod_files)
            self.assertIn("repack_helper.cuh", mod_files)

            # Branch child worktree and replay parent patch (including new file!)
            wt2 = create_worktree(repo, worktrees, "exp_0002", base_ref=wt1.base_commit)
            apply_patch(wt2.worktree_path, diff1)
            self.assertIn("return 2;", (wt2.worktree_path / "kernel.cu").read_text(encoding="utf-8"))
            self.assertIn("return 42;", (wt2.worktree_path / "repack_helper.cuh").read_text(encoding="utf-8"))

            remove_worktree(repo, wt1.worktree_path, wt1.branch_name)
            remove_worktree(repo, wt2.worktree_path, wt2.branch_name)
            self.assertFalse(wt1.worktree_path.exists())
            self.assertFalse(wt2.worktree_path.exists())

    def test_experiment_store_and_fts5_search(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ExperimentStore(Path(tmp) / "experiments.db")
            hw = _sample_hw()
            store.register_engine("llama_cpp", "llama_cpp", Path(tmp))

            e1 = store.create_experiment(
                engine_name="llama_cpp",
                hardware_fingerprint=hw.fingerprint(),
                hypothesis="Synchronous PCIe expert transfers stall GPU decode",
                proposed_change="Use pinned double buffering with async cudaMemcpyAsync",
                scope=["ggml-cuda", "moe_scheduler"],
            )
            e2 = store.create_experiment(
                engine_name="llama_cpp",
                hardware_fingerprint=hw.fingerprint(),
                hypothesis="Flash attention reduces KV cache memory bandwidth",
                proposed_change="Enable fused flash attention kernel",
                scope=["ggml-cuda/fattn"],
            )
            store.update_experiment(e1, status="accepted", score_s=1.18, decision_reason="PCIe overlap +18%")

            hits = store.search_experiments("PCIe")
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["id"], e1)
            self.assertEqual(hits[0]["status"], "accepted")
            self.assertAlmostEqual(hits[0]["score_s"], 1.18)

            hits2 = store.search_experiments("flash")
            self.assertEqual(len(hits2), 1)
            self.assertEqual(hits2[0]["id"], e2)

    def test_correctness_classes(self) -> None:
        prompts = ["p1", "p2"]
        base = ["391", "2, 3, 5, 7, 11"]

        res_a_ok = evaluate_outputs(base, ["391", "2, 3, 5, 7, 11"], prompts, "A_equivalent")
        self.assertTrue(res_a_ok.passed)

        res_a_fail = evaluate_outputs(base, ["391", "2, 3, 5, 7, 13"], prompts, "A_equivalent")
        self.assertFalse(res_a_fail.passed)

        res_b_ok = evaluate_outputs(base, ["391", "2, 3, 5, 7, 13"], prompts, "B_approximate", min_approx_similarity=0.85)
        self.assertTrue(res_b_ok.passed)

        res_c_fail = evaluate_outputs(base, ["391", ""], prompts, "C_algorithmic")
        self.assertFalse(res_c_fail.passed)

    def test_paired_comparison_accept_and_reject(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ExperimentStore(Path(tmp) / "experiments.db")
            hw = _sample_hw()
            store.register_engine("llama_cpp", "llama_cpp", Path(tmp))

            base_id = store.create_benchmark_run("baseline", "llama_cpp", None, hw.fingerprint(), "s1", "/m.gguf")
            store.save_workload_result(base_id, "w1", 0.5, 512, 128, 1000.0, 5.0, 50.0, 0.5, 10.0, [])
            store.save_workload_result(base_id, "w2", 0.5, 2048, 256, 1000.0, 5.0, 50.0, 0.5, 20.0, [])
            store.finish_benchmark_run(base_id, "completed", {})

            fast_id = store.create_benchmark_run("experiment", "llama_cpp", None, hw.fingerprint(), "s1", "/m.gguf")
            store.save_workload_result(fast_id, "w1", 0.5, 512, 128, 1100.0, 5.0, 55.0, 0.5, 9.0, [])
            store.save_workload_result(fast_id, "w2", 0.5, 2048, 256, 1100.0, 5.0, 55.0, 0.5, 18.0, [])
            store.finish_benchmark_run(fast_id, "completed", {})

            acc = compare_runs(store, base_id, fast_id, correctness_passed=True, min_speedup=1.01)
            self.assertTrue(acc.accepted)
            self.assertGreater(acc.score_s, 1.10)

            rej_corr = compare_runs(store, base_id, fast_id, correctness_passed=False, min_speedup=1.01)
            self.assertFalse(rej_corr.accepted)

            rej_thresh = compare_runs(store, base_id, fast_id, correctness_passed=True, min_speedup=1.25)
            self.assertFalse(rej_thresh.accepted)

    def test_agent_prompt_rendering_and_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wt = root / "wt"
            wt.mkdir()
            hw = _sample_hw()
            exp = {
                "id": "exp_0001",
                "engine_name": "llama_cpp",
                "worktree_path": str(wt),
                "optimization_class": "A_equivalent",
                "hypothesis": "Fuse RMSNorm + quantization kernel",
                "proposed_change": "Combine kernels in ggml-cuda",
                "scope": ["ggml-cuda"],
            }
            prompt = build_implementer_prompt(exp, hw, history=[])
            self.assertIn("exp_0001", prompt)
            self.assertIn("RTX 3050", prompt)
            self.assertIn("Fuse RMSNorm", prompt)

            res = run_coding_agent(
                agent="codex",
                worktree_path=wt,
                prompt=prompt,
                prompt_dir=root / "prompts",
                exp_id="exp_0001",
                dry_run=True,
            )
            self.assertTrue(res.dry_run)
            self.assertEqual(res.returncode, 0)
            self.assertEqual(res.command[0], "codex")
            self.assertTrue(Path(res.prompt_path).exists())


if __name__ == "__main__":
    unittest.main()

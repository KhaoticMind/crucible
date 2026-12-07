"""Unit tests for Phase 3: researcher JSON parsing, autonomous loop, self-repair, export-best."""
from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any

from optimizer.agents.researcher import (
    ProposedHypothesis,
    build_repair_prompt,
    build_researcher_prompt,
    parse_hypothesis_json,
)
from optimizer.config import WorkloadSpec, WorkloadSuite, WorkspacePaths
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
from optimizer.orchestrator.loop import (
    OptimizationBudget,
    run_optimization_loop,
    select_best_parent,
)
from optimizer.sandbox.worktree import capture_diff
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


def _init_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "-C", str(repo_dir), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "config", "user.name", "Test"], check=True)
    (repo_dir / "kernel.cu").write_text("int k1() { return 1; }\nint k2() { return 1; }\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_dir), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-q", "-m", "init"], check=True)


class TestPhase3(unittest.TestCase):
    def test_parse_hypothesis_json_variants(self) -> None:
        fenced = (
            "Here is my proposal:\n"
            "```json\n"
            '{"hypothesis": "Reduce shared mem bank conflicts", '
            '"proposed_change": "Pad shared memory tiles by +1", '
            '"optimization_class": "A_equivalent", '
            '"scope": ["ggml-cuda/mmq.cuh"], '
            '"expected_metric": "prefill_tps"}\n'
            "```\n"
        )
        h = parse_hypothesis_json(fenced)
        self.assertEqual(h.hypothesis, "Reduce shared mem bank conflicts")
        self.assertEqual(h.optimization_class, "A_equivalent")
        self.assertEqual(h.scope, ["ggml-cuda/mmq.cuh"])

        raw = '{"hypothesis": "H2", "proposed_change": "C2", "optimization_class": "INVALID"}'
        h2 = parse_hypothesis_json(raw)
        self.assertEqual(h2.optimization_class, "A_equivalent")

        with self.assertRaises(ValueError):
            parse_hypothesis_json("no json here")

    def test_prompt_builders(self) -> None:
        hw = _hw()
        rp = build_researcher_prompt("llama_cpp", hw, {"weighted_decode_tps": 50.1}, [])
        self.assertIn("RTX 3050", rp)
        self.assertIn("50.1", rp)

        rep = build_repair_prompt(
            {"id": "exp_0001", "worktree_path": "/tmp/wt", "hypothesis": "H", "proposed_change": "C"},
            "error: expected ';' before '}'",
        )
        self.assertIn("expected ';'", rep)

    def test_autonomous_loop_stacking_repair_rejection_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "engine"
            _init_repo(repo)
            paths = WorkspacePaths.from_root(root)
            paths.ensure_dirs()
            store = ExperimentStore(paths.db_path)
            hw = _hw()
            store.save_hardware_profile(hw)
            store.register_engine("llama_cpp", "llama_cpp", repo)

            model = root / "qwen.gguf"
            model.write_bytes(b"GGUF")
            base_run_id = store.create_benchmark_run("baseline", "llama_cpp", None, hw.fingerprint(), "s1", model)
            store.save_workload_result(base_run_id, "w1", 1.0, 512, 128, 2000.0, 1.0, 50.0, 0.2, 5.0, [])
            store.finish_benchmark_run(base_run_id, "completed", {"weighted_decode_tps": 50.0})

            suite = WorkloadSuite(
                name="s1",
                workloads=[WorkloadSpec(name="w1", prompt_tokens=512, output_tokens=128, weight=1.0)],
                repetitions=1,
                warmup_runs=0,
                cooldown_seconds=0.0,
            )

            proposals = [
                ProposedHypothesis("Opt k1", "Return 2 in k1", "A_equivalent", ["kernel.cu"]),
                ProposedHypothesis("Bad opt", "Temporary bad tweak", "A_equivalent", ["kernel.cu"]),
                ProposedHypothesis("Opt k2", "Return 3 in k2", "A_equivalent", ["kernel.cu"]),
            ]
            repair_called = {"count": 0}
            eval_calls = {"exp_0001": 0}

            def fake_researcher(**kwargs: Any) -> ProposedHypothesis:
                return proposals[kwargs["step"] - 1]

            def fake_implementer(experiment: dict[str, Any], worktree_path: Path, prompt: str) -> int:
                kf = worktree_path / "kernel.cu"
                content = kf.read_text(encoding="utf-8")
                if "Build Self-Repair" in prompt or "Fix build failure" in prompt:
                    repair_called["count"] += 1
                    kf.write_text(content.replace("BROKEN", "2"), encoding="utf-8")
                    return 0
                if experiment["id"] == "exp_0001":
                    # Introduce a deliberate build error first to test self-repair
                    kf.write_text(content.replace("return 1;", "return BROKEN;", 1), encoding="utf-8")
                elif experiment["id"] == "exp_0002":
                    # Verify inherited parent patch from exp_0001!
                    self.assertIn("return 2;", content)
                    kf.write_text(content + "// bad tweak\n", encoding="utf-8")
                elif experiment["id"] == "exp_0003":
                    self.assertIn("return 2;", content)
                    kf.write_text(content.replace("int k2() { return 1; }", "int k2() { return 3; }"), encoding="utf-8")
                return 0

            def fake_evaluator(store: ExperimentStore, exp_id: str, min_speedup: float, **kwargs: Any) -> dict[str, Any]:
                exp = store.get_experiment(exp_id)
                assert exp is not None
                wt = Path(exp["worktree_path"])
                diff = capture_diff(wt, exp["base_commit"])
                store.update_experiment(exp_id, patch_diff=diff)

                if exp_id == "exp_0001":
                    eval_calls["exp_0001"] += 1
                    if eval_calls["exp_0001"] == 1:
                        raise RuntimeError("CMake build failed (exit 1): error: 'BROKEN' was not declared")
                    score = 1.12
                elif exp_id == "exp_0002":
                    score = 1.05  # Below exp_0001's threshold
                else:
                    score = 1.20  # Stacks on exp_0001 and improves further

                accepted = score >= min_speedup
                status = "accepted" if accepted else "rejected"
                store.update_experiment(
                    exp_id,
                    status=status,
                    score_s=score,
                    baseline_run_id=kwargs.get("baseline_run_id"),
                    correctness_passed=True,
                    decision_reason=f"{status} at S(E)={score}",
                )
                return {
                    "experiment_id": exp_id,
                    "status": status,
                    "score_s": score,
                    "accepted": accepted,
                    "decision_reason": f"{status} at S(E)={score}",
                }

            summary = run_optimization_loop(
                store=store,
                paths=paths,
                hardware=hw,
                engine_name="llama_cpp",
                model_path=model,
                suite=suite,
                budget=OptimizationBudget(
                    max_experiments=3,
                    max_hours=1.0,
                    max_build_retries=1,
                    min_speedup=1.01,
                    search_strategy="greedy",
                ),
                log_fn=lambda _msg: None,
                researcher_fn=fake_researcher,
                implementer_fn=fake_implementer,
                evaluator_fn=fake_evaluator,
            )

            self.assertEqual(summary.experiments_attempted, 3)
            self.assertEqual(summary.accepted, 2)
            self.assertEqual(summary.rejected, 1)
            self.assertEqual(summary.failed, 0)
            self.assertEqual(repair_called["count"], 1)
            self.assertEqual(summary.best_experiment_id, "exp_0003")
            self.assertAlmostEqual(summary.best_score_s, 1.20)

            # Verify rejected exp_0002 worktree was cleaned up
            exp2 = store.get_experiment("exp_0002")
            assert exp2 is not None
            self.assertIsNone(exp2["worktree_path"])

            # Verify select_best_parent & export_best_patch include stacked edits
            best = select_best_parent(store, "llama_cpp", hw.fingerprint())
            assert best is not None
            self.assertEqual(best["id"], "exp_0003")

            patch_file = root / "best.patch"
            exported = export_best_patch(store, "llama_cpp", hw.fingerprint(), patch_file)
            self.assertEqual(exported["experiment_id"], "exp_0003")
            patch_text = patch_file.read_text(encoding="utf-8")
            self.assertIn("return 2;", patch_text)
            self.assertIn("return 3;", patch_text)

    def test_loop_stops_on_consecutive_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "engine"
            _init_repo(repo)
            paths = WorkspacePaths.from_root(root)
            paths.ensure_dirs()
            store = ExperimentStore(paths.db_path)
            hw = _hw()
            store.register_engine("llama_cpp", "llama_cpp", repo)

            model = root / "qwen.gguf"
            model.write_bytes(b"GGUF")
            base_run_id = store.create_benchmark_run("baseline", "llama_cpp", None, hw.fingerprint(), "s1", model)
            store.save_workload_result(base_run_id, "w1", 1.0, 512, 128, 2000.0, 1.0, 50.0, 0.2, 5.0, [])
            store.finish_benchmark_run(base_run_id, "completed", {})

            suite = WorkloadSuite(
                name="s1",
                workloads=[WorkloadSpec(name="w1", prompt_tokens=512, output_tokens=128, weight=1.0)],
            )

            def failing_researcher(**kwargs: Any) -> ProposedHypothesis:
                raise RuntimeError("API quota exhausted")

            summary = run_optimization_loop(
                store=store,
                paths=paths,
                hardware=hw,
                engine_name="llama_cpp",
                model_path=model,
                suite=suite,
                budget=OptimizationBudget(max_experiments=10, max_consecutive_failures=2),
                log_fn=lambda _msg: None,
                researcher_fn=failing_researcher,
            )
            self.assertEqual(summary.failed, 2)
            self.assertEqual(summary.experiments_attempted, 0)
            self.assertIn("consecutive failures", summary.stop_reason)


if __name__ == "__main__":
    unittest.main()

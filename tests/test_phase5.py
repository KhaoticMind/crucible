"""Unit tests for Phase 5: timing cleanup, BeamSearch, CategoryBandit, crossover & DAG tree."""
from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from optimizer.config import WorkspacePaths
from optimizer.experiments.manager import combine_experiments
from optimizer.hardware.schema import (
    CPUInfo,
    GPUInfo,
    HardwareProfile,
    InterconnectInfo,
    MemoryInfo,
    OSInfo,
    ToolchainInfo,
)
from optimizer.sandbox.worktree import capture_diff, create_worktree, remove_worktree
from optimizer.search.strategies import (
    BeamSearchSelector,
    CategoryBandit,
    format_experiment_tree,
    select_crossover_pair,
)
from optimizer.storage.db import ExperimentStore
from optimizer.validation.correctness import clean_llama_cli_output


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
    (repo_dir / "a.cu").write_text("int a() { return 1; }\n", encoding="utf-8")
    (repo_dir / "b.cu").write_text("int b() { return 1; }\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo_dir), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo_dir), "commit", "-q", "-m", "init"], check=True)


class TestPhase5(unittest.TestCase):
    def test_clean_llama_cli_output_strips_timing(self) -> None:
        raw = "391\n[ Prompt: 2214.2 t/s | Generation: 49.8 t/s ]\nExiting...\n"
        self.assertEqual(clean_llama_cli_output(raw), "391")

    def test_beam_search_and_bandit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ExperimentStore(Path(tmp) / "experiments.db")
            hw = _hw()
            store.register_engine("llama_cpp", "llama_cpp", Path(tmp))

            e1 = store.create_experiment("llama_cpp", hw.fingerprint(), "Tune MMQ warp tile", "Edit mmq.cuh", scope=["mmq"])
            store.update_experiment(e1, status="accepted", score_s=1.10, patch_diff="diff a")

            e2 = store.create_experiment("llama_cpp", hw.fingerprint(), "Tune flash attention", "Edit fattn.cu", scope=["fattn"])
            store.update_experiment(e2, status="accepted", score_s=1.08, patch_diff="diff b")

            # Stepping stone with slight regression
            e3 = store.create_experiment("llama_cpp", hw.fingerprint(), "Change weight layout", "Edit layout", scope=["layout"])
            store.update_experiment(e3, status="rejected", score_s=0.98, correctness_passed=True, patch_diff="diff c")

            beam = BeamSearchSelector(beam_width=3, allow_stepping_stones=True)
            elite = beam.elite_population(store.list_experiments(limit=50), hw.fingerprint())
            self.assertEqual([e["id"] for e in elite], [e1, e2, e3])

            sel = beam.select_parent(store, "llama_cpp", hw.fingerprint())
            self.assertEqual(sel.parent_id, e1)

            bandit = CategoryBandit()
            cat, stats = bandit.select_category(store.list_experiments(limit=50), hw.fingerprint())
            # Unpulled category gets priority via UCB1=inf
            self.assertEqual(stats[cat]["pulls"], 0.0)

    def test_crossover_selection_combination_and_tree(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "engine"
            _init_repo(repo)
            paths = WorkspacePaths.from_root(root)
            paths.ensure_dirs()
            store = ExperimentStore(paths.db_path)
            hw = _hw()
            store.register_engine("llama_cpp", "llama_cpp", repo)

            # Create two independent accepted experiments editing disjoint files a.cu and b.cu
            wt_a = create_worktree(repo, paths.worktrees_dir, "exp_0001")
            (wt_a.worktree_path / "a.cu").write_text("int a() { return 2; }\n", encoding="utf-8")
            diff_a = capture_diff(wt_a.worktree_path, wt_a.base_commit)
            remove_worktree(repo, wt_a.worktree_path, wt_a.branch_name)

            wt_b = create_worktree(repo, paths.worktrees_dir, "exp_0002")
            (wt_b.worktree_path / "b.cu").write_text("int b() { return 3; }\n", encoding="utf-8")
            diff_b = capture_diff(wt_b.worktree_path, wt_b.base_commit)
            remove_worktree(repo, wt_b.worktree_path, wt_b.branch_name)

            store.create_experiment("llama_cpp", hw.fingerprint(), "Opt A", "a->2", base_commit=wt_a.base_commit, exp_id="exp_0001")
            store.update_experiment("exp_0001", status="accepted", score_s=1.10, patch_diff=diff_a)

            store.create_experiment("llama_cpp", hw.fingerprint(), "Opt B", "b->3", base_commit=wt_b.base_commit, exp_id="exp_0002")
            store.update_experiment("exp_0002", status="accepted", score_s=1.08, patch_diff=diff_b)

            pair = select_crossover_pair(store, "llama_cpp", hw.fingerprint())
            self.assertIsNotNone(pair)
            assert pair is not None
            self.assertEqual({pair[0]["id"], pair[1]["id"]}, {"exp_0001", "exp_0002"})

            comb = combine_experiments(store, paths, hw, "exp_0001", "exp_0002")
            self.assertEqual(comb["id"], "exp_0003")
            self.assertIn("return 2;", comb["patch_diff"])
            self.assertIn("return 3;", comb["patch_diff"])

            # Once combined, the same pair is not suggested again
            self.assertIsNone(select_crossover_pair(store, "llama_cpp", hw.fingerprint()))

            tree_str = format_experiment_tree(store.list_experiments(limit=20))
            self.assertIn("exp_0001", tree_str)
            self.assertIn("exp_0003", tree_str)


if __name__ == "__main__":
    unittest.main()

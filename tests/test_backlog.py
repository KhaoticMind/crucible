"""Unit tests for the SQLite hypothesis backlog (backlog_ideas + CLI commands)."""
from __future__ import annotations

import io
import json
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from optimizer.cli import main as cli_main
from optimizer.hardware.probes import discover_hardware
from optimizer.storage.db import ExperimentStore


def _dummy_hw():
    return discover_hardware(measure=False)


def _init_git_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)
    (repo / "kernel.cu").write_text("// baseline\n", encoding="utf-8")
    subprocess.run(["git", "add", "kernel.cu"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)


class BacklogIdeasTests(unittest.TestCase):
    def test_store_crud_and_ordering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = ExperimentStore(Path(tmp) / "experiments.db")
            store.register_engine("llama_cpp", "llama_cpp", Path(tmp) / "repo")

            i_low = store.add_backlog_idea(
                engine_name="llama_cpp",
                hardware_fingerprint="hw_a",
                title="Lower priority idea",
                hypothesis="H low",
                proposed_change="C low",
                model_name="model.gguf",
                scope=["a.cu"],
                priority=80,
                expected_gain="+1%",
            )
            i_high = store.add_backlog_idea(
                engine_name="llama_cpp",
                hardware_fingerprint="hw_a",
                title="High priority idea",
                hypothesis="H high",
                proposed_change="C high",
                model_name="model.gguf",
                scope=["mmvq.cu", "mmvf.cu"],
                priority=10,
                expected_gain="+5%",
                evidence="Roofline 38%",
            )
            i_other_hw = store.add_backlog_idea(
                engine_name="llama_cpp",
                hardware_fingerprint="hw_b",
                title="Other HW idea",
                hypothesis="H b",
                proposed_change="C b",
                priority=5,
            )

            ideas_a = store.list_backlog_ideas(engine_name="llama_cpp", hardware_fingerprint="hw_a", status="open")
            self.assertEqual([x["id"] for x in ideas_a], [i_high["id"], i_low["id"]])
            self.assertEqual(ideas_a[0]["scope"], ["mmvq.cu", "mmvf.cu"])

            updated = store.update_backlog_idea(i_high["id"], status="dismissed", notes="Superseded")
            self.assertIsNotNone(updated)
            assert updated is not None
            self.assertEqual(updated["status"], "dismissed")
            self.assertEqual(updated["notes"], "Superseded")

            all_a = store.list_backlog_ideas(engine_name="llama_cpp", hardware_fingerprint="hw_a", status="all")
            self.assertEqual([x["id"] for x in all_a], [i_low["id"], i_high["id"]])

            all_any = store.list_backlog_ideas(status="open")
            self.assertEqual([x["id"] for x in all_any], [i_other_hw["id"], i_low["id"]])

    def test_cli_add_list_update_and_promote_from_best(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "harness"
            repo = Path(tmp) / "target_repo"
            _init_git_repo(repo)
            (root / "workspace").mkdir(parents=True, exist_ok=True)
            hw = _dummy_hw()
            (root / "workspace" / "hardware_profile.json").write_text(hw.to_json(), encoding="utf-8")

            store = ExperimentStore(root / "workspace" / "experiments.db")
            store.save_hardware_profile(hw)
            store.register_engine("llama_cpp", "llama_cpp", repo)

            # Seed an accepted parent experiment with a real branch in the target repo
            parent_branch = "opt/exp_0001"
            subprocess.run(["git", "checkout", "-q", "-b", parent_branch], cwd=repo, check=True)
            (repo / "kernel.cu").write_text("// exp_0001 improvement\n", encoding="utf-8")
            subprocess.run(["git", "commit", "-q", "-am", "exp_0001"], cwd=repo, check=True)
            parent_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
            subprocess.run(["git", "checkout", "-q", "-"], cwd=repo, check=True)

            store.create_experiment(
                exp_id="exp_0001",
                engine_name="llama_cpp",
                hardware_fingerprint=hw.fingerprint(),
                hypothesis="Parent win",
                proposed_change="Parent diff",
                branch_name=parent_branch,
                base_commit=parent_commit,
            )
            store.update_experiment("exp_0001", status="accepted", score_s=1.08)

            # 1. add-idea
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main([
                    "--root", str(root),
                    "add-idea",
                    "--engine", "llama_cpp",
                    "--title", "Fix backend sampling reserve",
                    "--hypothesis", "Avoid sched_need_reserve on identical sampler topology",
                    "--change", "Keep backend sampler active without forcing reserve per turn",
                    "--scope", "src/llama-context.cpp",
                    "--priority", "10",
                    "--expected-gain", "+1.7% decode",
                    "--evidence", "exp_0029 tg=1.017x pp=0.969x",
                ])
            self.assertEqual(rc, 0)
            self.assertIn("Saved backlog idea #1", buf.getvalue())

            # 2. update-idea --append-note
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main([
                    "--root", str(root),
                    "update-idea",
                    "--id", "1",
                    "--priority", "5",
                    "--append-note", "Stack on top of exp_0001",
                ])
            self.assertEqual(rc, 0)

            # 3. list-ideas --json
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["--root", str(root), "list-ideas", "--json"])
            self.assertEqual(rc, 0)
            items = json.loads(buf.getvalue())
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["priority"], 5)
            self.assertEqual(items[0]["notes"], "Stack on top of exp_0001")

            # 4. promote-idea --from-best
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["--root", str(root), "promote-idea", "--id", "1", "--from-best"])
            self.assertEqual(rc, 0)
            out = buf.getvalue()
            self.assertIn("Promoted backlog idea #1 -> exp_0002", out)
            self.assertIn("Parent   : exp_0001", out)

            promoted = store.get_backlog_idea(1)
            assert promoted is not None
            self.assertEqual(promoted["status"], "promoted")
            self.assertEqual(promoted["promoted_experiment_id"], "exp_0002")

            exp2 = store.get_experiment("exp_0002")
            assert exp2 is not None
            self.assertEqual(exp2["parent_experiment_id"], "exp_0001")
            wt_file = Path(exp2["worktree_path"]) / "kernel.cu"
            self.assertIn("exp_0001 improvement", wt_file.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

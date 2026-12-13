"""High-level experiment lifecycle manager (Phase 2: worktrees, validation, paired eval)."""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import Any

from optimizer.adapters import get_adapter
from optimizer.config import WorkloadSuite, WorkspacePaths
from optimizer.evaluation import (
    AgenticSuite,
    OpenAISessionSuite,
    compare_runs,
    run_agentic_suite,
    run_baseline_suite,
    run_openai_session_suite,
)
from optimizer.evaluation.agentic import _auto_gpu_layers
from optimizer.hardware.schema import HardwareProfile
from optimizer.sandbox import (
    apply_patch,
    capture_diff,
    create_worktree,
    remove_worktree,
)
from optimizer.storage import ExperimentStore
from optimizer.validation import CorrectnessResult, validate_llama_cli_equivalence
from optimizer.validation.correctness import validate_strata_q4_equivalence


def propose_experiment(
    store: ExperimentStore,
    paths: WorkspacePaths,
    hardware: HardwareProfile,
    engine_name: str,
    hypothesis: str,
    proposed_change: str,
    optimization_class: str = "A_equivalent",
    scope: list[str] | None = None,
    parent_experiment_id: str | None = None,
) -> dict[str, Any]:
    """Create a new hypothesis-driven experiment and its isolated Git worktree."""
    engine = store.get_engine(engine_name)
    if not engine:
        raise ValueError(f"Engine '{engine_name}' is not registered.")

    base_ref = "HEAD"
    parent_patch = ""
    if parent_experiment_id:
        parent = store.get_experiment(parent_experiment_id)
        if not parent:
            raise ValueError(f"Parent experiment '{parent_experiment_id}' not found.")
        if parent.get("base_commit"):
            base_ref = str(parent["base_commit"])
        parent_patch = str(parent.get("patch_diff") or "")

    exp_id = store.next_experiment_id()
    stale_wt = paths.worktrees_dir / exp_id
    if stale_wt.exists():
        # Clean up orphaned worktree directories left over from previous DBs/sessions
        shutil.rmtree(stale_wt, ignore_errors=True)
    wt = create_worktree(
        repo_path=Path(engine["repo_path"]),
        worktrees_root=paths.worktrees_dir,
        experiment_id=exp_id,
        base_ref=base_ref,
    )
    if parent_patch:
        apply_patch(wt.worktree_path, parent_patch)

    store.create_experiment(
        exp_id=exp_id,
        engine_name=engine_name,
        hardware_fingerprint=hardware.fingerprint(),
        hypothesis=hypothesis,
        proposed_change=proposed_change,
        optimization_class=optimization_class,
        scope=scope or [],
        parent_experiment_id=parent_experiment_id,
        worktree_path=wt.worktree_path,
        branch_name=wt.branch_name,
        base_commit=wt.base_commit,
    )
    exp = store.get_experiment(exp_id)
    assert exp is not None
    return exp


def wait_for_system_quiescence(
    hardware: HardwareProfile,
    max_wait_s: float = 25.0,
    poll_interval_s: float = 1.0,
) -> float:
    """Wait briefly after a heavy parallel build for CPU load transients to settle.

    Portable: returns immediately (0.0s) if load is already low or if OS lacks getloadavg.
    """
    if max_wait_s <= 0 or not hasattr(os, "getloadavg"):
        return 0.0
    cores = max(1, int(hardware.cpu.physical_cores or hardware.cpu.logical_cores or 4))
    # Consider system busy if 1-min load exceeds 50% of physical cores (e.g. right after ninja/nvcc)
    busy_threshold = max(2.0, cores * 0.5)
    try:
        initial_load = os.getloadavg()[0]
    except OSError:
        return 0.0
    if initial_load <= busy_threshold:
        return 0.0

    t0 = time.monotonic()
    deadline = t0 + max_wait_s
    while time.monotonic() < deadline:
        time.sleep(min(poll_interval_s, max(0.05, deadline - time.monotonic())))
        try:
            if os.getloadavg()[0] <= busy_threshold:
                break
        except OSError:
            break
    return round(time.monotonic() - t0, 2)


class CorrectnessFailureError(RuntimeError):
    """Raised when deterministic GPU/CPU correctness validation fails and repair is requested."""

    def __init__(self, correctness: CorrectnessResult) -> None:
        self.correctness = correctness
        details_lines: list[str] = []
        for d in (correctness.details or [])[:3]:
            if not d.get("exact_match", True):
                details_lines.append(
                    f"Prompt: {d.get('prompt', '')}\n"
                    f"  Expected : {str(d.get('baseline_output', ''))[:240]}\n"
                    f"  Got      : {str(d.get('candidate_output', ''))[:240]}\n"
                    f"  Similarity: {d.get('similarity', 0.0)}"
                )
        extra = ("\n" + "\n".join(details_lines)) if details_lines else ""
        super().__init__(f"Correctness validation failed: {correctness.reason}{extra}")


def evaluate_experiment(
    store: ExperimentStore,
    paths: WorkspacePaths,
    hardware: HardwareProfile,
    exp_id: str,
    model_path: Path,
    suite: WorkloadSuite | AgenticSuite | OpenAISessionSuite,
    backend: str = "auto",
    baseline_run_id: int | None = None,
    extra_cmake_flags: list[str] | None = None,
    min_speedup: float | str | None = "auto",
    skip_correctness: bool = False,
    extra_server_args: list[str] | None = None,
    raise_on_correctness_failure: bool = False,
) -> dict[str, Any]:
    """Build, validate, benchmark, and decide accept/reject for an experiment."""
    exp = store.get_experiment(exp_id)
    if not exp:
        raise ValueError(f"Experiment '{exp_id}' not found.")
    engine = store.get_engine(exp["engine_name"])
    if not engine:
        raise ValueError(f"Engine '{exp['engine_name']}' not registered.")
    wt_raw = exp.get("worktree_path")
    if not wt_raw or not Path(wt_raw).exists():
        raise FileNotFoundError(f"Worktree for '{exp_id}' does not exist: {wt_raw}")

    wt_path = Path(wt_raw)
    patch_diff = capture_diff(wt_path, base_commit=exp.get("base_commit"))
    store.update_experiment(exp_id, patch_diff=patch_diff, status="building")

    # Locate baseline run for paired comparison
    if baseline_run_id is not None:
        baseline_run = store.get_benchmark_run(baseline_run_id)
    else:
        baseline_run = store.get_latest_baseline_run(
            engine_name=exp["engine_name"],
            hardware_fingerprint=hardware.fingerprint(),
            model_name=model_path.name,
            suite_name=suite.name,
        )
    if not baseline_run:
        store.update_experiment(
            exp_id,
            status="failed",
            decision_reason="No matching completed baseline run found for paired comparison.",
        )
        raise RuntimeError(
            f"No matching baseline run found for engine='{exp['engine_name']}', "
            f"hw='{hardware.fingerprint()}', model='{model_path.name}', suite='{suite.name}'. "
            "Run `./optimizer baseline` first."
        )

    adapter = get_adapter(engine["engine_type"])
    resolved_backend = hardware.recommended_backend() if backend == "auto" else backend
    build_dir = paths.artifacts_dir / exp["engine_name"] / f"{exp_id}_{resolved_backend}"

    try:
        artifact = adapter.build(
            engine_name=exp["engine_name"],
            repo_path=wt_path,
            build_dir=build_dir,
            hardware=hardware,
            backend=backend,
            extra_cmake_flags=extra_cmake_flags,
        )
    except Exception as exc:
        store.update_experiment(
            exp_id,
            status="failed",
            decision_reason=f"Build failed: {exc}",
        )
        raise

    build_id = store.save_build(
        engine_name=exp["engine_name"],
        hardware_fingerprint=hardware.fingerprint(),
        git_commit=artifact.git_commit,
        git_dirty=artifact.git_dirty,
        backend=artifact.backend,
        build_dir=artifact.build_dir,
        cmake_flags=artifact.cmake_flags,
        binaries=artifact.binaries,
    )
    store.update_experiment(exp_id, build_id=build_id, baseline_run_id=baseline_run["id"], status="validating")

    # Correctness validation
    correctness: CorrectnessResult
    if skip_correctness:
        correctness = CorrectnessResult(
            passed=True,
            optimization_class=exp["optimization_class"],
            prompts_tested=0,
            exact_matches=0,
            similarity_mean=1.0,
            reason="Skipped by --skip-correctness flag.",
        )
    else:
        base_cli = (baseline_run.get("binaries") or {}).get("llama-cli")
        cand_cli = artifact.binaries.get("llama-cli")
        base_q4 = (baseline_run.get("binaries") or {}).get("strata-q4-lite")
        cand_q4 = artifact.binaries.get("strata-q4-lite")
        if base_cli and cand_cli and Path(base_cli).exists() and Path(cand_cli).exists():
            n_gpu_layers = _auto_gpu_layers(artifact.backend, model_path, hardware)
            correctness = validate_llama_cli_equivalence(
                baseline_cli_bin=Path(base_cli),
                candidate_cli_bin=Path(cand_cli),
                model_path=model_path,
                optimization_class=exp["optimization_class"],
                n_gpu_layers=n_gpu_layers,
            )
        elif base_q4 and cand_q4 and Path(base_q4).exists() and Path(cand_q4).exists():
            correctness = validate_strata_q4_equivalence(
                baseline_bin=Path(base_q4),
                candidate_bin=Path(cand_q4),
                model_path=model_path,
                optimization_class=exp["optimization_class"],
                cuda_home=hardware.toolchain.cuda_home,
            )
        else:
            correctness = CorrectnessResult(
                passed=True,
                optimization_class=exp["optimization_class"],
                prompts_tested=0,
                exact_matches=0,
                similarity_mean=1.0,
                reason="Skipped: validation binary not available for baseline or candidate.",
            )

    store.update_experiment(
        exp_id,
        correctness_passed=correctness.passed,
        correctness=correctness.to_dict(),
        status="validating" if (not correctness.passed and raise_on_correctness_failure) else "benchmarking",
    )
    if not correctness.passed and raise_on_correctness_failure:
        raise CorrectnessFailureError(correctness)

    # Let post-compilation CPU/IO transients settle before paired benchmarking
    wait_for_system_quiescence(hardware)

    # Benchmark candidate (OpenAI multi-turn session, agentic llama-server, or classic bench)
    if isinstance(suite, OpenAISessionSuite):
        bench_summary = run_openai_session_suite(
            artifact=artifact,
            model_path=model_path,
            suite=suite,
            hardware=hardware,
            store=store,
            build_id=build_id,
            run_kind="experiment",
            extra_server_args=extra_server_args,
        )
    elif isinstance(suite, AgenticSuite):
        bench_summary = run_agentic_suite(
            artifact=artifact,
            model_path=model_path,
            suite=suite,
            hardware=hardware,
            store=store,
            build_id=build_id,
            run_kind="experiment",
        )
    else:
        bench_summary = run_baseline_suite(
            adapter=adapter,
            artifact=artifact,
            model_path=model_path,
            suite=suite,
            hardware=hardware,
            store=store,
            build_id=build_id,
            run_kind="experiment",
        )
    cand_run_id = int(bench_summary["run_id"])

    # Paired comparison & accept/reject decision
    comparison = compare_runs(
        store=store,
        baseline_run_id=int(baseline_run["id"]),
        candidate_run_id=cand_run_id,
        correctness_passed=correctness.passed,
        min_speedup=min_speedup,
    )
    final_status = "accepted" if comparison.accepted else "rejected"
    store.update_experiment(
        exp_id,
        run_id=cand_run_id,
        score_s=comparison.score_s,
        status=final_status,
        decision_reason=comparison.decision_reason,
    )

    return {
        "experiment_id": exp_id,
        "status": final_status,
        "score_s": comparison.score_s,
        "accepted": comparison.accepted,
        "decision_reason": comparison.decision_reason,
        "correctness": correctness.to_dict(),
        "comparison": comparison.to_dict(),
        "benchmark": bench_summary,
    }


def cleanup_experiment_worktree(store: ExperimentStore, exp_id: str) -> None:
    """Safely remove an experiment's isolated Git worktree while retaining SQLite records."""
    exp = store.get_experiment(exp_id)
    if not exp:
        raise ValueError(f"Experiment '{exp_id}' not found.")
    engine = store.get_engine(exp["engine_name"])
    if not engine:
        raise ValueError(f"Engine '{exp['engine_name']}' not found.")
    if exp.get("worktree_path"):
        remove_worktree(
            repo_path=Path(engine["repo_path"]),
            worktree_path=Path(exp["worktree_path"]),
            branch_name=exp.get("branch_name"),
        )
        store.update_experiment(exp_id, worktree_path=None)


def export_best_patch(
    store: ExperimentStore,
    engine_name: str,
    hardware_fingerprint: str | None = None,
    output_path: Path | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Export the cumulative unified diff patch of the best accepted experiment."""
    accepted = store.list_experiments(
        limit=200, engine_name=engine_name, status="accepted", model_name=model_name
    )
    candidates = [
        e
        for e in accepted
        if isinstance(e.get("score_s"), (int, float))
        and (hardware_fingerprint is None or e.get("hardware_fingerprint") == hardware_fingerprint)
    ]
    if not candidates:
        raise ValueError(
            f"No accepted experiments found for engine='{engine_name}'"
            + (f", model='{model_name}'" if model_name else "")
            + (f" on hardware='{hardware_fingerprint}'." if hardware_fingerprint else ".")
        )
    best = max(candidates, key=lambda e: float(e["score_s"]))
    patch = str(best.get("patch_diff") or "")
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(patch, encoding="utf-8")
    return {
        "experiment_id": best["id"],
        "engine_name": best["engine_name"],
        "hardware_fingerprint": best["hardware_fingerprint"],
        "base_commit": best.get("base_commit"),
        "score_s": best["score_s"],
        "hypothesis": best["hypothesis"],
        "patch_diff": patch,
        "output_path": str(output_path) if output_path else None,
    }


def combine_experiments(
    store: ExperimentStore,
    paths: WorkspacePaths,
    hardware: HardwareProfile,
    exp_a_id: str,
    exp_b_id: str,
) -> dict[str, Any]:
    """Create a crossover experiment combining patches from two independent experiments."""
    exp_a = store.get_experiment(exp_a_id)
    exp_b = store.get_experiment(exp_b_id)
    if not exp_a:
        raise ValueError(f"Experiment '{exp_a_id}' not found.")
    if not exp_b:
        raise ValueError(f"Experiment '{exp_b_id}' not found.")
    if exp_a["engine_name"] != exp_b["engine_name"]:
        raise ValueError("Cannot combine experiments from different engines.")

    engine_name = exp_a["engine_name"]
    engine = store.get_engine(engine_name)
    if not engine:
        raise ValueError(f"Engine '{engine_name}' not registered.")

    patch_a = str(exp_a.get("patch_diff") or "")
    patch_b = str(exp_b.get("patch_diff") or "")
    if not patch_a.strip() or not patch_b.strip():
        raise ValueError("Both experiments must have non-empty patch_diff to combine.")

    base_ref = str(exp_a.get("base_commit") or "HEAD")
    exp_id = store.next_experiment_id()
    stale_wt = paths.worktrees_dir / exp_id
    if stale_wt.exists():
        # Clean up orphaned worktree directories left over from previous DBs/sessions
        shutil.rmtree(stale_wt, ignore_errors=True)
    wt = create_worktree(
        repo_path=Path(engine["repo_path"]),
        worktrees_root=paths.worktrees_dir,
        experiment_id=exp_id,
        base_ref=base_ref,
    )
    try:
        apply_patch(wt.worktree_path, patch_a, three_way=True)
        apply_patch(wt.worktree_path, patch_b, three_way=True)
    except Exception:
        remove_worktree(Path(engine["repo_path"]), wt.worktree_path, wt.branch_name)
        raise

    combined_class = (
        "C_algorithmic"
        if "C_algorithmic" in {exp_a["optimization_class"], exp_b["optimization_class"]}
        else "B_approximate"
        if "B_approximate" in {exp_a["optimization_class"], exp_b["optimization_class"]}
        else "A_equivalent"
    )
    combined_scope = sorted(set((exp_a.get("scope") or []) + (exp_b.get("scope") or [])))
    combined_scope.append(f"crossover:{exp_a_id}+{exp_b_id}")

    store.create_experiment(
        exp_id=exp_id,
        engine_name=engine_name,
        hardware_fingerprint=hardware.fingerprint(),
        hypothesis=f"Crossover combining {exp_a_id} and {exp_b_id} yields cumulative speedup.",
        proposed_change=f"Apply patches from {exp_a_id} and {exp_b_id} together.",
        optimization_class=combined_class,
        scope=combined_scope,
        parent_experiment_id=exp_a_id,
        worktree_path=wt.worktree_path,
        branch_name=wt.branch_name,
        base_commit=wt.base_commit,
    )
    combined_diff = capture_diff(wt.worktree_path, base_commit=wt.base_commit)
    store.update_experiment(exp_id, patch_diff=combined_diff)
    created = store.get_experiment(exp_id)
    assert created is not None
    return created

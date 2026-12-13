"""Autonomous hypothesis -> implement -> build -> validate -> benchmark loop (Phase 3)."""
from __future__ import annotations

import hashlib
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from optimizer.adapters import BuildArtifact
from optimizer.agents import (
    ProposedHypothesis,
    build_agent_env,
    build_implementer_prompt,
    build_repair_prompt,
    propose_hypothesis_with_agent,
    run_agentic_autotune,
    run_coding_agent,
)
from optimizer.agents.researcher import discover_compiled_sources
from optimizer.config import WorkloadSuite, WorkspacePaths
from optimizer.evaluation import AgenticSuite
from optimizer.experiments import (
    CorrectnessFailureError,
    cleanup_experiment_worktree,
    combine_experiments,
    evaluate_experiment,
    propose_experiment,
)
from optimizer.hardware.schema import HardwareProfile
from optimizer.profiling import ProfileReport
from optimizer.sandbox import capture_diff
from optimizer.search import (
    BeamSearchSelector,
    CategoryBandit,
    detect_stalled_scopes,
    select_crossover_pair,
)
from optimizer.storage import ExperimentStore


@dataclass
class OptimizationBudget:
    max_experiments: int = 10
    max_hours: float = 2.0
    max_consecutive_failures: int = 3
    min_speedup: float | str = "auto"
    max_build_retries: int = 3
    agent_timeout_s: float = 1800.0
    reasoning_effort: str | None = "medium"
    researcher_reasoning_effort: str | None = None
    search_strategy: str = "beam"  # beam | greedy
    beam_width: int = 3
    allow_stepping_stones: bool = False
    enable_crossover: bool = True
    retune_on_accept: int = 0
    web_search: bool = False
    keep_rejected_worktrees: bool = False
    agent_gpu_access: bool = False


@dataclass
class OptimizationSummary:
    engine_name: str
    hardware_fingerprint: str
    baseline_run_id: int
    experiments_attempted: int = 0
    accepted: int = 0
    rejected: int = 0
    failed: int = 0
    best_experiment_id: str | None = None
    best_score_s: float = 1.0
    stop_reason: str = ""
    elapsed_seconds: float = 0.0
    experiment_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def select_best_parent(
    store: ExperimentStore,
    engine_name: str,
    hardware_fingerprint: str,
    model_name: str | None = None,
    base_commit: str | None = None,
) -> dict[str, Any] | None:
    """Select the highest-scoring accepted experiment for this (engine, commit, hardware, model)."""
    accepted = store.list_experiments(
        limit=200,
        engine_name=engine_name,
        status="accepted",
        model_name=model_name,
        base_commit=base_commit,
    )
    matching = [
        e
        for e in accepted
        if e.get("hardware_fingerprint") == hardware_fingerprint
        and isinstance(e.get("score_s"), (int, float))
    ]
    if not matching:
        return None
    return max(matching, key=lambda e: float(e["score_s"]))


def _snapshot_control_plane(root: Path) -> dict[str, str]:
    """Hash harness control-plane files (src/, configs/, prompts/) for integrity verification."""
    snap: dict[str, str] = {}
    for sub in ("src", "configs", "prompts"):
        base = root / sub
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                try:
                    snap[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
                except OSError:
                    pass
    return snap


def _verify_control_plane_integrity(root: Path, before: dict[str, str]) -> None:
    """Abort if an unsandboxed agent modified any control-plane file."""
    after = _snapshot_control_plane(root)
    if after != before:
        changed = sorted((set(before) ^ set(after)) | {k for k in before if k in after and before[k] != after[k]})
        raise RuntimeError(
            f"Control-plane integrity violation! Agent modified harness files: {', '.join(changed[:10])}"
        )


def _is_repairable_error(exc: Exception) -> bool:
    """Return True for compilation, correctness, or runtime errors the agent can self-repair."""
    if isinstance(exc, CorrectnessFailureError):
        return True
    msg = str(exc).lower()
    markers = (
        "cmake build failed",
        "cmake configure failed",
        "cargo build failed",
        "build failed",
        "correctness validation failed",
        "llama-bench failed",
        "llama-cli failed",
        "llama-server exited prematurely",
        "remote end closed connection",
        "strata-q4-lite benchmark failed",
        "strata-q4-lite correctness check failed",
        "strata benchmark failed",
    )
    return any(m in msg for m in markers)


def _resolve_step_threshold(min_speedup: float | str, base_score: float) -> float | str:
    if isinstance(min_speedup, str) and min_speedup.lower() == "auto":
        return "auto" if base_score <= 1.0 else round(base_score * 1.003, 4)
    val = float(min_speedup)
    return round(base_score * val, 4) if base_score > 1.0 else val


def run_optimization_loop(
    store: ExperimentStore,
    paths: WorkspacePaths,
    hardware: HardwareProfile,
    engine_name: str,
    model_path: Path,
    suite: WorkloadSuite | AgenticSuite,
    budget: OptimizationBudget,
    agent: str = "codex",
    agent_cmd: str | None = None,
    researcher_agent: str | None = None,
    researcher_cmd: str | None = None,
    backend: str = "auto",
    baseline_run_id: int | None = None,
    extra_cmake_flags: list[str] | None = None,
    skip_correctness: bool = False,
    log_fn: Callable[[str], None] = print,
    # Optional hooks for deterministic testing or custom orchestration
    researcher_fn: Callable[..., ProposedHypothesis] | None = None,
    implementer_fn: Callable[..., int] | None = None,
    evaluator_fn: Callable[..., dict[str, Any]] | None = None,
) -> OptimizationSummary:
    """Execute the autonomous Phase 3 optimization loop within budget constraints."""
    paths.ensure_dirs()
    engine = store.get_engine(engine_name)
    if not engine:
        raise ValueError(f"Engine '{engine_name}' is not registered.")
    repo_path = Path(engine["repo_path"])

    best_rt_init = store.get_best_runtime_config(
        engine_name=engine_name,
        hardware_fingerprint=hardware.fingerprint(),
        suite_name=suite.name,
        model_name=model_path.name,
    )
    active_runtime_args: list[str] = []
    if baseline_run_id is not None:
        baseline_run = store.get_benchmark_run(baseline_run_id)
        if (
            best_rt_init
            and best_rt_init.get("extra_args")
            and best_rt_init.get("run_id")
            and int(best_rt_init["run_id"]) == int(baseline_run_id)
        ):
            active_runtime_args = list(best_rt_init["extra_args"])
    else:
        if best_rt_init and best_rt_init.get("extra_args") and best_rt_init.get("run_id"):
            rt_baseline = store.get_benchmark_run(int(best_rt_init["run_id"]))
            if rt_baseline:
                baseline_run = rt_baseline
                active_runtime_args = list(best_rt_init["extra_args"])
            else:
                baseline_run = store.get_latest_baseline_run(
                    engine_name=engine_name,
                    hardware_fingerprint=hardware.fingerprint(),
                    model_name=model_path.name,
                    suite_name=suite.name,
                )
        else:
            baseline_run = store.get_latest_baseline_run(
                engine_name=engine_name,
                hardware_fingerprint=hardware.fingerprint(),
                model_name=model_path.name,
                suite_name=suite.name,
            )
    if not baseline_run:
        raise RuntimeError(
            f"No matching baseline run found for engine='{engine_name}', "
            f"hw='{hardware.fingerprint()}', model='{model_path.name}', suite='{suite.name}'. "
            "Run `./optimizer baseline` first."
        )

    res_agent = researcher_agent or agent
    res_cmd = researcher_cmd if researcher_agent else (researcher_cmd or agent_cmd)
    prompt_dir = paths.workspace_dir / "prompts"

    start_time = time.monotonic()
    max_seconds = budget.max_hours * 3600.0
    consecutive_failures = 0
    baseline_commit: str | None = baseline_run.get("git_commit") or None

    best_parent = select_best_parent(
        store,
        engine_name,
        hardware.fingerprint(),
        model_name=model_path.name,
        base_commit=baseline_commit,
    )
    summary = OptimizationSummary(
        engine_name=engine_name,
        hardware_fingerprint=hardware.fingerprint(),
        baseline_run_id=int(baseline_run["id"]),
        best_experiment_id=best_parent["id"] if best_parent else None,
        best_score_s=float(best_parent["score_s"]) if best_parent else 1.0,
    )

    beam_selector = BeamSearchSelector(
        beam_width=budget.beam_width,
        allow_stepping_stones=budget.allow_stepping_stones,
    )
    bandit = CategoryBandit()

    rt_note = f", runtime_args={' '.join(active_runtime_args)}" if active_runtime_args else ""
    log_fn(
        f"[optimize] Starting autonomous loop on '{engine_name}' "
        f"(baseline=#{baseline_run['id']}, strategy={budget.search_strategy}, "
        f"beam_width={budget.beam_width}, max_exp={budget.max_experiments}, "
        f"max_hours={budget.max_hours}, best_S={summary.best_score_s:.4f}{rt_note})"
    )

    for step in range(1, budget.max_experiments + 1):
        elapsed = time.monotonic() - start_time
        if elapsed >= max_seconds:
            summary.stop_reason = f"Reached max_hours budget ({budget.max_hours}h)."
            break
        if consecutive_failures >= budget.max_consecutive_failures:
            summary.stop_reason = (
                f"Stopped after {consecutive_failures} consecutive failures."
            )
            break

        # Phase 5: Try automatic crossover when two independent accepted branches exist
        crossover_pair = (
            select_crossover_pair(
                store, engine_name, hardware.fingerprint(), model_name=model_path.name
            )
            if budget.enable_crossover and budget.search_strategy == "beam"
            else None
        )
        if crossover_pair is not None:
            exp_a, exp_b = crossover_pair
            log_fn(
                f"\n[optimize] Iteration {step}/{budget.max_experiments} "
                f"(CROSSOVER {exp_a['id']} + {exp_b['id']}, best_S={summary.best_score_s:.4f})"
            )
            try:
                comb_exp = combine_experiments(
                    store=store,
                    paths=paths,
                    hardware=hardware,
                    exp_a_id=exp_a["id"],
                    exp_b_id=exp_b["id"],
                )
                exp_id = comb_exp["id"]
                summary.experiments_attempted += 1
                summary.experiment_ids.append(exp_id)
                target_threshold = _resolve_step_threshold(
                    budget.min_speedup, max(float(exp_a["score_s"]), float(exp_b["score_s"]))
                )
                if evaluator_fn is not None:
                    eval_result = evaluator_fn(
                        store=store,
                        paths=paths,
                        hardware=hardware,
                        exp_id=exp_id,
                        model_path=model_path,
                        suite=suite,
                        backend=backend,
                        baseline_run_id=int(baseline_run["id"]),
                        extra_cmake_flags=extra_cmake_flags,
                        min_speedup=target_threshold,
                        skip_correctness=skip_correctness,
                    )
                else:
                    eval_result = evaluate_experiment(
                        store=store,
                        paths=paths,
                        hardware=hardware,
                        exp_id=exp_id,
                        model_path=model_path,
                        suite=suite,
                        backend=backend,
                        baseline_run_id=int(baseline_run["id"]),
                        extra_cmake_flags=extra_cmake_flags,
                        min_speedup=target_threshold,
                        skip_correctness=skip_correctness,
                        extra_server_args=active_runtime_args or None,
                    )
                consecutive_failures = 0
                if eval_result["accepted"]:
                    summary.accepted += 1
                    score = float(eval_result["score_s"])
                    if score > summary.best_score_s:
                        summary.best_score_s = score
                        summary.best_experiment_id = exp_id
                    log_fn(f"[optimize] {exp_id} CROSSOVER ACCEPTED (S(E)={score:.4f})")
                else:
                    summary.rejected += 1
                    log_fn(f"[optimize] {exp_id} CROSSOVER REJECTED (S(E)={eval_result['score_s']:.4f})")
                    if not budget.keep_rejected_worktrees:
                        cleanup_experiment_worktree(store, exp_id)
                continue
            except Exception as exc:
                log_fn(f"[optimize] Crossover {exp_a['id']}+{exp_b['id']} skipped ({exc}); falling back to search.")

        # Parent selection: beam search (Phase 5) or greedy (Phase 3)
        if budget.search_strategy == "beam":
            sel = beam_selector.select_parent(
                store,
                engine_name,
                hardware.fingerprint(),
                model_name=model_path.name,
                base_commit=baseline_commit,
            )
            parent_id = sel.parent_id
            parent = store.get_experiment(parent_id) if parent_id else None
            parent_score = sel.parent_score_s
            strategy_note = sel.strategy_note
        else:
            parent = select_best_parent(
                store,
                engine_name,
                hardware.fingerprint(),
                model_name=model_path.name,
                base_commit=baseline_commit,
            )
            parent_id = parent["id"] if parent else None
            parent_score = float(parent["score_s"]) if parent else 1.0
            strategy_note = f"greedy: parent={parent_id or 'baseline'}"

        history = store.list_experiments(
            limit=30, engine_name=engine_name, model_name=model_path.name
        )
        recommended_category, _bandit_stats = bandit.select_category(history, hardware.fingerprint())
        stalled_scopes = detect_stalled_scopes(history, hardware.fingerprint(), consecutive_rejections=2)
        all_baselines = store.get_latest_baselines_all_suites(
            engine_name=engine_name,
            hardware_fingerprint=hardware.fingerprint(),
            model_name=model_path.name,
        )
        best_rt = store.get_best_runtime_config(
            engine_name=engine_name,
            hardware_fingerprint=hardware.fingerprint(),
            suite_name=suite.name,
            model_name=model_path.name,
        )
        latest_prof_raw = store.get_latest_profile(
            engine_name=engine_name,
            hardware_fingerprint=hardware.fingerprint(),
            model_name=model_path.name,
        )
        profile_evidence = (
            ProfileReport.from_dict(latest_prof_raw).compact_for_agent()
            if latest_prof_raw
            else {}
        )
        profile_evidence["recommended_focus_category"] = recommended_category
        if stalled_scopes:
            profile_evidence["stalled_scopes_cooldown"] = stalled_scopes
        if all_baselines:
            profile_evidence["all_suite_baselines"] = all_baselines
        if active_runtime_args:
            profile_evidence["active_tuned_runtime_args"] = active_runtime_args
        elif best_rt:
            profile_evidence["active_tuned_runtime_args"] = best_rt["extra_args"]

        cooldown_note = f", cooldown={stalled_scopes}" if stalled_scopes else ""
        log_fn(
            f"\n[optimize] Iteration {step}/{budget.max_experiments} "
            f"({strategy_note}, bandit_focus={recommended_category}{cooldown_note}, best_S={summary.best_score_s:.4f})"
        )

        # Inject active build target sources so the Researcher only edits code compiled into the target
        base_build_dir = baseline_run.get("build_dir")
        if not base_build_dir:
            base_build_row = store.get_latest_build(engine_name, hardware.fingerprint())
            base_build_dir = base_build_row.get("build_dir") if base_build_row else None
        compiled_sources = discover_compiled_sources(
            Path(base_build_dir) if base_build_dir else None,
            repo_path,
        )
        enriched_baseline_summary = dict(baseline_run["summary"])
        if baseline_run.get("binaries"):
            enriched_baseline_summary["target_binaries"] = sorted(baseline_run["binaries"].keys())
        if compiled_sources:
            enriched_baseline_summary["compiled_source_files"] = compiled_sources

        # 1. Propose hypothesis via Researcher agent
        try:
            if researcher_fn is not None:
                proposal = researcher_fn(
                    engine_name=engine_name,
                    hardware=hardware,
                    baseline_summary=enriched_baseline_summary,
                    history=history,
                    profile_evidence=profile_evidence,
                    step=step,
                )
            else:
                proposal = propose_hypothesis_with_agent(
                    agent=res_agent,
                    engine_name=engine_name,
                    repo_path=repo_path,
                    hardware=hardware,
                    baseline_summary=enriched_baseline_summary,
                    history=history,
                    prompt_dir=prompt_dir,
                    iteration_tag=f"step_{step:03d}",
                    profile_evidence=profile_evidence,
                    custom_cmd=res_cmd,
                    template_path=paths.prompts_dir / "researcher.md",
                    timeout=min(budget.agent_timeout_s, 600.0),
                    reasoning_effort=budget.researcher_reasoning_effort or budget.reasoning_effort,
                    web_search=budget.web_search,
                    model_path=model_path,
                )
        except Exception as exc:
            consecutive_failures += 1
            summary.failed += 1
            log_fn(f"[optimize] Researcher failed: {exc}")
            continue

        log_fn(
            f"[optimize] Hypothesis ({proposal.optimization_class}): {proposal.hypothesis}"
        )

        # 2. Create experiment record & isolated Git worktree
        try:
            exp = propose_experiment(
                store=store,
                paths=paths,
                hardware=hardware,
                engine_name=engine_name,
                hypothesis=proposal.hypothesis,
                proposed_change=proposal.proposed_change,
                optimization_class=proposal.optimization_class,
                scope=proposal.scope,
                parent_experiment_id=parent_id,
            )
        except Exception as exc:
            consecutive_failures += 1
            summary.failed += 1
            log_fn(f"[optimize] Failed to create experiment worktree: {exc}")
            continue

        exp_id = exp["id"]
        wt_path = Path(exp["worktree_path"])
        summary.experiments_attempted += 1
        summary.experiment_ids.append(exp_id)

        # 3. Implement change in isolated worktree
        store.update_experiment(exp_id, status="implementing")
        related = [h for h in store.search_experiments(proposal.hypothesis, limit=5) if h["id"] != exp_id]
        raw_profile_path = latest_prof_raw.get("raw_report_path") if latest_prof_raw else None
        impl_prompt = build_implementer_prompt(
            experiment=exp,
            hardware=hardware,
            history=related,
            template_path=paths.prompts_dir / "implementer.md",
            raw_profile_path=raw_profile_path,
            active_runtime_args=active_runtime_args,
        )
        agent_env = build_agent_env(hardware, ccache_dir=paths.artifacts_dir / engine_name / ".ccache")
        agent_stdout = ""

        try:
            cp_before = _snapshot_control_plane(paths.root) if budget.agent_gpu_access else None
            if implementer_fn is not None:
                rc = implementer_fn(experiment=exp, worktree_path=wt_path, prompt=impl_prompt)
            else:
                res = run_coding_agent(
                    agent=agent,
                    worktree_path=wt_path,
                    prompt=impl_prompt,
                    prompt_dir=prompt_dir,
                    exp_id=exp_id,
                    custom_cmd=agent_cmd,
                    timeout=budget.agent_timeout_s,
                    dry_run=False,
                    reasoning_effort=budget.reasoning_effort,
                    env=agent_env,
                    agent_gpu_access=budget.agent_gpu_access,
                )
                rc = res.returncode
                agent_stdout = res.stdout.strip()
            if cp_before is not None:
                _verify_control_plane_integrity(paths.root, cp_before)
        except Exception as exc:
            store.update_experiment(exp_id, status="failed", decision_reason=f"Agent error: {exc}")
            consecutive_failures += 1
            summary.failed += 1
            if not budget.keep_rejected_worktrees:
                cleanup_experiment_worktree(store, exp_id)
            log_fn(f"[optimize] {exp_id} agent error: {exc}")
            continue

        if rc != 0:
            store.update_experiment(
                exp_id,
                status="failed",
                decision_reason=f"Implementer agent exited with code {rc}.",
            )
            consecutive_failures += 1
            summary.failed += 1
            if not budget.keep_rejected_worktrees:
                cleanup_experiment_worktree(store, exp_id)
            log_fn(f"[optimize] {exp_id} implementer exited with code {rc}")
            continue

        # Ensure the agent actually modified code relative to parent
        diff_text = capture_diff(wt_path, base_commit=exp.get("base_commit"))
        parent_diff = (parent.get("patch_diff") or "") if parent else ""
        if not diff_text.strip() or diff_text.strip() == parent_diff.strip():
            note = f" Agent note: {agent_stdout[:280]}" if agent_stdout else ""
            store.update_experiment(
                exp_id,
                status="rejected",
                decision_reason=f"Rejected: agent produced no code changes in worktree.{note}",
            )
            summary.rejected += 1
            consecutive_failures += 1
            if not budget.keep_rejected_worktrees:
                cleanup_experiment_worktree(store, exp_id)
            log_fn(f"[optimize] {exp_id} rejected (no code changes){note}")
            continue

        # 4. Evaluate (with optional build self-repair retries)
        eval_result: dict[str, Any] | None = None
        effective_threshold = _resolve_step_threshold(
            budget.min_speedup, parent_score if parent_id else 1.0
        )
        for attempt in range(budget.max_build_retries + 1):
            has_retries_left = attempt < budget.max_build_retries
            try:
                if evaluator_fn is not None:
                    eval_result = evaluator_fn(
                        store=store,
                        paths=paths,
                        hardware=hardware,
                        exp_id=exp_id,
                        model_path=model_path,
                        suite=suite,
                        backend=backend,
                        baseline_run_id=int(baseline_run["id"]),
                        extra_cmake_flags=extra_cmake_flags,
                        min_speedup=effective_threshold,
                        skip_correctness=skip_correctness,
                    )
                else:
                    eval_result = evaluate_experiment(
                        store=store,
                        paths=paths,
                        hardware=hardware,
                        exp_id=exp_id,
                        model_path=model_path,
                        suite=suite,
                        backend=backend,
                        baseline_run_id=int(baseline_run["id"]),
                        extra_cmake_flags=extra_cmake_flags,
                        min_speedup=effective_threshold,
                        skip_correctness=skip_correctness,
                        extra_server_args=active_runtime_args or None,
                        raise_on_correctness_failure=has_retries_left,
                    )
                break
            except Exception as exc:
                if _is_repairable_error(exc) and has_retries_left:
                    err_kind = "correctness" if isinstance(exc, CorrectnessFailureError) else "build/runtime"
                    log_fn(
                        f"[optimize] {exp_id} {err_kind} failed (attempt {attempt + 1}/{budget.max_build_retries}), requesting self-repair..."
                    )
                    repair_prompt = build_repair_prompt(
                        experiment=exp,
                        build_error=str(exc),
                        template_path=paths.prompts_dir / "repair.md",
                    )
                    cp_before = _snapshot_control_plane(paths.root) if budget.agent_gpu_access else None
                    if implementer_fn is not None:
                        implementer_fn(experiment=exp, worktree_path=wt_path, prompt=repair_prompt)
                    else:
                        run_coding_agent(
                            agent=agent,
                            worktree_path=wt_path,
                            prompt=repair_prompt,
                            prompt_dir=prompt_dir,
                            exp_id=f"{exp_id}_repair_{attempt + 1}",
                            custom_cmd=agent_cmd,
                            timeout=budget.agent_timeout_s,
                            dry_run=False,
                            reasoning_effort=budget.reasoning_effort,
                            env=agent_env,
                            agent_gpu_access=budget.agent_gpu_access,
                        )
                    if cp_before is not None:
                        _verify_control_plane_integrity(paths.root, cp_before)
                    continue
                store.update_experiment(exp_id, status="failed", decision_reason=f"Evaluation failed: {exc}")
                consecutive_failures += 1
                summary.failed += 1
                log_fn(f"[optimize] {exp_id} evaluation failed: {exc}")
                break

        if eval_result is None:
            if not budget.keep_rejected_worktrees:
                cleanup_experiment_worktree(store, exp_id)
            continue

        consecutive_failures = 0
        if eval_result["accepted"]:
            summary.accepted += 1
            score = float(eval_result["score_s"])
            if score > summary.best_score_s:
                summary.best_score_s = score
                summary.best_experiment_id = exp_id
            log_fn(f"[optimize] {exp_id} ACCEPTED (S(E)={score:.4f})")
            if budget.retune_on_accept > 0 and evaluator_fn is None:
                exp_row = store.get_experiment(exp_id)
                build_row = (
                    store.get_latest_build(engine_name, hardware.fingerprint())
                    if exp_row
                    else None
                )
                if build_row:
                    log_fn(
                        f"[optimize] Triggering automatic runtime re-tune "
                        f"({budget.retune_on_accept} trials) on newly accepted build #{build_row['id']}..."
                    )
                    art = BuildArtifact(
                        engine_name=engine_name,
                        engine_type=engine["engine_type"],
                        repo_path=repo_path,
                        build_dir=Path(build_row["build_dir"]),
                        backend=str(build_row["backend"]),
                        git_commit=build_row["git_commit"],
                        git_dirty=bool(build_row["git_dirty"]),
                        cmake_flags=list(build_row["cmake_flags"]),
                        binaries=dict(build_row["binaries"]),
                    )
                    try:
                        run_agentic_autotune(
                            store=store,
                            paths=paths,
                            hardware=hardware,
                            artifact=art,
                            model_path=model_path,
                            suite=suite,
                            agent=res_agent,
                            agent_cmd=res_cmd,
                            max_trials=budget.retune_on_accept,
                            min_speedup=budget.min_speedup,
                            reasoning_effort=budget.reasoning_effort,
                            web_search=budget.web_search,
                            build_id=int(build_row["id"]),
                            baseline_run_id=int(baseline_run["id"]),
                            log_fn=log_fn,
                        )
                    except Exception as exc:
                        log_fn(f"[optimize] Re-tune skipped due to error: {exc}")
        else:
            summary.rejected += 1
            log_fn(
                f"[optimize] {exp_id} REJECTED (S(E)={eval_result['score_s']:.4f}): "
                f"{eval_result['decision_reason']}"
            )
            if not budget.keep_rejected_worktrees:
                cleanup_experiment_worktree(store, exp_id)

    if not summary.stop_reason:
        summary.stop_reason = f"Completed max_experiments budget ({budget.max_experiments})."
    summary.elapsed_seconds = round(time.monotonic() - start_time, 2)
    return summary

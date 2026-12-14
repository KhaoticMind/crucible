"""Command-line interface for the Inference Optimizer harness (Phase 1 MVP)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from optimizer.adapters import BuildArtifact, get_adapter
from optimizer.agents import build_implementer_prompt, run_agentic_autotune, run_coding_agent
from optimizer.config import WorkloadSuite, WorkspacePaths
from optimizer.evaluation import (
    AgenticSuite,
    OpenAISessionSuite,
    is_agentic_config,
    is_openai_session_config,
    run_agentic_suite,
    run_baseline_suite,
    run_openai_session_suite,
)
from optimizer.experiments import (
    cleanup_experiment_worktree,
    combine_experiments,
    evaluate_experiment,
    export_best_patch,
    propose_experiment,
)
from optimizer.hardware import HardwareProfile, discover_hardware
from optimizer.orchestrator import OptimizationBudget, run_optimization_loop
from optimizer.profiling import collect_profile
from optimizer.search import format_experiment_tree
from optimizer.storage import ExperimentStore
from optimizer.validation import load_jsonl_quality_cases, validate_quality_suite


def _parse_min_speedup(raw: str) -> float | str:
    if raw.strip().lower() == "auto":
        return "auto"
    return float(raw)


def _load_suite(
    config_path: str | Path, repetitions: int | None, warmup: int | None
) -> WorkloadSuite | AgenticSuite | OpenAISessionSuite:
    suite: WorkloadSuite | AgenticSuite | OpenAISessionSuite
    if is_openai_session_config(config_path):
        suite = OpenAISessionSuite.from_file(config_path)
    elif is_agentic_config(config_path):
        suite = AgenticSuite.from_file(config_path)
    else:
        suite = WorkloadSuite.from_file(config_path)
    if repetitions is not None:
        suite.repetitions = repetitions
    if warmup is not None:
        suite.warmup_runs = warmup
    return suite


def _load_or_discover_hardware(paths: WorkspacePaths, store: ExperimentStore) -> HardwareProfile:
    if paths.hardware_profile_path.exists():
        data = json.loads(paths.hardware_profile_path.read_text(encoding="utf-8"))
        return HardwareProfile.from_dict(data)
    latest = store.get_latest_hardware_profile()
    if latest:
        return latest
    profile = discover_hardware(measure=False)
    paths.ensure_dirs()
    paths.hardware_profile_path.write_text(profile.to_json() + "\n", encoding="utf-8")
    store.save_hardware_profile(profile)
    return profile


def cmd_discover_hardware(args: argparse.Namespace, paths: WorkspacePaths) -> int:
    paths.ensure_dirs()
    profile = discover_hardware(measure=args.measure)
    out_path = Path(args.output) if args.output else paths.hardware_profile_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(profile.to_json() + "\n", encoding="utf-8")

    if not args.no_db:
        store = ExperimentStore(paths.db_path)
        store.save_hardware_profile(profile)

    if args.json:
        print(profile.to_json())
    else:
        primary = profile.primary_gpu()
        print(f"Hardware Fingerprint : {profile.fingerprint()}")
        print(f"OS                   : {profile.os.distro or profile.os.system} ({profile.os.machine})")
        print(
            f"CPU                  : {profile.cpu.model} "
            f"({profile.cpu.physical_cores or '?'}C / {profile.cpu.logical_cores}T)"
        )
        print(f"CPU ISA              : {', '.join(profile.cpu.isa) or 'n/a'}")
        if profile.cpu.memory_bandwidth_gbps is not None:
            print(f"RAM Bandwidth (meas) : {profile.cpu.memory_bandwidth_gbps} GB/s")
        print(f"RAM                  : {profile.memory.total_gib} GiB")
        if primary:
            vram_bw = (
                f" | {primary.memory_bandwidth_gbps} GB/s"
                if primary.memory_bandwidth_gbps is not None
                else ""
            )
            print(
                f"Primary GPU          : {primary.name} "
                f"({primary.vram_gib} GiB, CC {primary.compute_capability or 'n/a'}{vram_bw})"
            )
        else:
            print("Primary GPU          : None detected")
        if profile.interconnect.pcie_h2d_gbps is not None:
            print(
                f"PCIe (meas)          : H2D {profile.interconnect.pcie_h2d_gbps} GB/s | "
                f"D2H {profile.interconnect.pcie_d2h_gbps} GB/s | "
                f"Lat {profile.interconnect.transfer_latency_us} us"
            )
        print(f"Recommended Backend  : {profile.recommended_backend()}")
        print(f"Saved Profile        : {out_path}")
    return 0


def cmd_register_engine(args: argparse.Namespace, paths: WorkspacePaths) -> int:
    paths.ensure_dirs()
    repo_path = Path(args.path).resolve()
    if not repo_path.exists():
        print(f"Error: engine path does not exist: {repo_path}", file=sys.stderr)
        return 1
    # Validate engine type
    get_adapter(args.type)
    name = args.name or args.type
    store = ExperimentStore(paths.db_path)
    store.register_engine(name=name, engine_type=args.type, repo_path=repo_path)
    print(f"Registered engine '{name}' (type={args.type}) at {repo_path}")
    return 0


def cmd_build_engine(args: argparse.Namespace, paths: WorkspacePaths) -> int:
    paths.ensure_dirs()
    store = ExperimentStore(paths.db_path)
    engine = store.get_engine(args.engine)
    if not engine:
        print(
            f"Error: engine '{args.engine}' not registered. Run `register-engine` first.",
            file=sys.stderr,
        )
        return 1

    hw = _load_or_discover_hardware(paths, store)
    adapter = get_adapter(engine["engine_type"])
    resolved_backend = hw.recommended_backend() if args.backend == "auto" else args.backend
    build_dir = paths.artifacts_dir / args.engine / f"{hw.fingerprint()}_{resolved_backend}"

    print(f"Building '{args.engine}' ({engine['engine_type']}) with backend='{resolved_backend}'...")
    artifact = adapter.build(
        engine_name=args.engine,
        repo_path=Path(engine["repo_path"]),
        build_dir=build_dir,
        hardware=hw,
        backend=args.backend,
        extra_cmake_flags=args.cmake_arg or [],
    )
    build_id = store.save_build(
        engine_name=args.engine,
        hardware_fingerprint=hw.fingerprint(),
        git_commit=artifact.git_commit,
        git_dirty=artifact.git_dirty,
        backend=artifact.backend,
        build_dir=artifact.build_dir,
        cmake_flags=artifact.cmake_flags,
        binaries=artifact.binaries,
    )
    print(f"Build #{build_id} succeeded (commit={artifact.git_commit or 'n/a'}).")
    for k, v in artifact.binaries.items():
        print(f"  {k}: {v}")
    return 0


def cmd_baseline(args: argparse.Namespace, paths: WorkspacePaths) -> int:
    paths.ensure_dirs()
    store = ExperimentStore(paths.db_path)
    hw = _load_or_discover_hardware(paths, store)
    model_path = Path(args.model).resolve()
    if not model_path.exists():
        print(f"Error: model file not found: {model_path}", file=sys.stderr)
        return 1

    suite = _load_suite(args.config, args.repetitions, args.warmup)

    engine = store.get_engine(args.engine)
    if not engine and args.bench_bin:
        # Allow ad-hoc baseline against an existing binary without a source checkout
        bench_path = Path(args.bench_bin).resolve()
        store.register_engine(
            name=args.engine,
            engine_type="llama_cpp",
            repo_path=bench_path.parent,
            metadata={"adhoc_binary": str(bench_path)},
        )
        engine = store.get_engine(args.engine)

    if not engine:
        print(
            f"Error: engine '{args.engine}' not registered. "
            "Run `register-engine` + `build-engine`, or pass `--bench-bin`.",
            file=sys.stderr,
        )
        return 1

    adapter = get_adapter(engine["engine_type"])
    build_id: int | None = None

    if args.bench_bin:
        bench_path = Path(args.bench_bin).resolve()
        artifact = BuildArtifact(
            engine_name=args.engine,
            engine_type=engine["engine_type"],
            repo_path=Path(engine["repo_path"]),
            build_dir=bench_path.parent,
            backend=hw.recommended_backend(),
            git_commit=None,
            git_dirty=False,
            cmake_flags=[],
            binaries={"llama-bench": str(bench_path)},
        )
    else:
        build_row = store.get_latest_build(args.engine, hw.fingerprint())
        if not build_row:
            print(
                f"Error: no build found for '{args.engine}' on hardware {hw.fingerprint()}. "
                "Run `build-engine` first.",
                file=sys.stderr,
            )
            return 1
        build_id = int(build_row["id"])
        artifact = BuildArtifact(
            engine_name=args.engine,
            engine_type=engine["engine_type"],
            repo_path=Path(engine["repo_path"]),
            build_dir=Path(build_row["build_dir"]),
            backend=str(build_row["backend"]),
            git_commit=build_row["git_commit"],
            git_dirty=bool(build_row["git_dirty"]),
            cmake_flags=list(build_row["cmake_flags"]),
            binaries=dict(build_row["binaries"]),
        )

    mode_label = (
        "openai_session"
        if isinstance(suite, OpenAISessionSuite)
        else ("agentic" if isinstance(suite, AgenticSuite) else "bench")
    )
    print(
        f"Running baseline suite '{suite.name}' on '{args.engine}' "
        f"(model={model_path.name}, reps={suite.repetitions}, mode={mode_label})..."
    )
    if isinstance(suite, OpenAISessionSuite):
        summary = run_openai_session_suite(
            artifact=artifact,
            model_path=model_path,
            suite=suite,
            hardware=hw,
            store=store,
            build_id=build_id,
        )
    elif isinstance(suite, AgenticSuite):
        summary = run_agentic_suite(
            artifact=artifact,
            model_path=model_path,
            suite=suite,
            hardware=hw,
            store=store,
            build_id=build_id,
        )
    else:
        summary = run_baseline_suite(
            adapter=adapter,
            artifact=artifact,
            model_path=model_path,
            suite=suite,
            hardware=hw,
            store=store,
            build_id=build_id,
        )
    print(f"Baseline Run #{summary['run_id']} completed:")
    print(f"  Weighted Prefill : {summary['weighted_prefill_tps']:.2f} tok/s")
    print(f"  Weighted Decode  : {summary['weighted_decode_tps']:.2f} tok/s")
    print(f"  Weighted Time    : {summary['weighted_total_time_s']:.3f} s")
    if "weighted_cache_hit_ratio" in summary:
        print(f"  Prefix Cache Hit : {summary['weighted_cache_hit_ratio'] * 100:.1f}%")
    elif "cache_hit_ratio" in summary:
        print(f"  Prefix Cache Hit : {summary['cache_hit_ratio'] * 100:.1f}%")
    if "mean_ttft_ms" in summary:
        print(f"  Mean TTFT        : {summary['mean_ttft_ms']:.1f} ms")
    if "final_test_status" in summary:
        print(f"  Agentic Quality  : {summary['final_test_status']}")
    for wl in summary["workloads"]:
        pp = wl["prefill_tps"]["mean"] if wl["prefill_tps"] else 0.0
        tg = wl["decode_tps"]["mean"] if wl["decode_tps"] else 0.0
        extra = (
            f" | cache={wl['cache_hit_ratio'] * 100:4.1f}% | ttft={wl['ttft_cold_ms']:.0f}->{wl['ttft_warm_ms']:.0f}ms"
            if "cache_hit_ratio" in wl
            else ""
        )
        print(f"    - {wl['workload']:22s} pp={pp:8.2f} t/s | tg={tg:7.2f} t/s{extra}")
    return 0


def cmd_leaderboard(args: argparse.Namespace, paths: WorkspacePaths) -> int:
    if not paths.db_path.exists():
        print("No experiments database found yet. Run `discover-hardware` or `baseline` first.")
        return 0
    store = ExperimentStore(paths.db_path)
    runs = store.list_benchmark_runs(limit=args.limit)
    if not runs:
        print("No benchmark runs recorded yet.")
        return 0

    header = (
        f"{'ID':>4} {'Kind':<10} {'Engine':<12} {'Backend':<7} {'HW':<10} "
        f"{'Model':<24} {'Decode t/s':>10} {'Prefill t/s':>11} {'Status':<10}"
    )
    print(header)
    print("-" * len(header))
    for r in runs:
        s = r["summary"]
        tg = s.get("weighted_decode_tps")
        pp = s.get("weighted_prefill_tps")
        tg_str = f"{tg:.2f}" if isinstance(tg, (int, float)) else "-"
        pp_str = f"{pp:.2f}" if isinstance(pp, (int, float)) else "-"
        print(
            f"{r['id']:>4} {r['run_kind']:<10} {r['engine_name']:<12} "
            f"{(r.get('backend') or '-'):<7} {r['hardware_fingerprint'][:10]:<10} "
            f"{r['model_name'][:24]:<24} {tg_str:>10} {pp_str:>11} {r['status']:<10}"
        )
    return 0


def cmd_propose_experiment(args: argparse.Namespace, paths: WorkspacePaths) -> int:
    paths.ensure_dirs()
    store = ExperimentStore(paths.db_path)
    hw = _load_or_discover_hardware(paths, store)
    exp = propose_experiment(
        store=store,
        paths=paths,
        hardware=hw,
        engine_name=args.engine,
        hypothesis=args.hypothesis,
        proposed_change=args.change,
        optimization_class=args.opt_class,
        scope=args.scope or [],
        parent_experiment_id=args.parent,
    )
    print(f"Created experiment {exp['id']} (class={exp['optimization_class']})")
    print(f"  Worktree : {exp['worktree_path']}")
    print(f"  Branch   : {exp['branch_name']} (base {exp['base_commit'][:10]})")
    print(f"  Next     : edit code in the worktree (or run `./optimizer run-agent --exp {exp['id']} --agent ...`)")
    return 0


def cmd_add_idea(args: argparse.Namespace, paths: WorkspacePaths) -> int:
    paths.ensure_dirs()
    store = ExperimentStore(paths.db_path)
    if not store.get_engine(args.engine):
        print(f"Error: engine '{args.engine}' is not registered.", file=sys.stderr)
        return 1
    hw = _load_or_discover_hardware(paths, store)
    model_name = Path(args.model).name if args.model else ""
    idea = store.add_backlog_idea(
        engine_name=args.engine,
        hardware_fingerprint=hw.fingerprint(),
        title=args.title,
        hypothesis=args.hypothesis,
        proposed_change=args.change,
        model_name=model_name,
        optimization_class=args.opt_class,
        scope=args.scope or [],
        priority=args.priority,
        expected_gain=args.expected_gain or "",
        evidence=args.evidence or "",
        notes=args.notes or "",
    )
    print(f"Saved backlog idea #{idea['id']} [P{idea['priority']}] ({idea['status']})")
    print(f"  Title   : {idea['title']}")
    print(f"  Engine  : {idea['engine_name']} | HW: {idea['hardware_fingerprint'][:12]}" + (f" | Model: {idea['model_name']}" if idea["model_name"] else ""))
    if idea["scope"]:
        print(f"  Scope   : {', '.join(idea['scope'])}")
    if idea["expected_gain"]:
        print(f"  Gain    : {idea['expected_gain']}")
    print(f"  Promote : ./optimizer promote-idea --id {idea['id']} [--parent <exp_id> | --from-best]")
    return 0


def cmd_list_ideas(args: argparse.Namespace, paths: WorkspacePaths) -> int:
    paths.ensure_dirs()
    store = ExperimentStore(paths.db_path)
    hw_fp = None
    if not args.any_hardware:
        hw = _load_or_discover_hardware(paths, store)
        hw_fp = hw.fingerprint()
    model_name = Path(args.model).name if args.model else None
    ideas = store.list_backlog_ideas(
        engine_name=args.engine,
        hardware_fingerprint=hw_fp,
        model_name=model_name,
        status=args.status,
        limit=args.limit,
    )
    if args.json:
        print(json.dumps(ideas, indent=2))
        return 0
    if not ideas:
        print("No backlog ideas found matching the filter.")
        return 0
    for idea in ideas:
        promo = f" -> {idea['promoted_experiment_id']}" if idea.get("promoted_experiment_id") else ""
        gain = f" | est={idea['expected_gain']}" if idea.get("expected_gain") else ""
        model_tag = f" | model={idea['model_name']}" if idea.get("model_name") else ""
        print(f"#{idea['id']:<3d} [P{idea['priority']:<2d}] {idea['status']:<9s}{promo} | {idea['engine_name']}{model_tag}{gain}")
        print(f"     Title     : {idea['title']}")
        print(f"     Hypothesis: {idea['hypothesis']}")
        print(f"     Change    : {idea['proposed_change']}")
        if idea["scope"]:
            print(f"     Scope     : {', '.join(idea['scope'])}")
        if idea.get("evidence"):
            print(f"     Evidence  : {idea['evidence']}")
        if idea.get("notes"):
            print(f"     Notes     : {idea['notes']}")
    return 0


def cmd_update_idea(args: argparse.Namespace, paths: WorkspacePaths) -> int:
    paths.ensure_dirs()
    store = ExperimentStore(paths.db_path)
    existing = store.get_backlog_idea(args.id)
    if not existing:
        print(f"Error: backlog idea #{args.id} not found.", file=sys.stderr)
        return 1
    notes = args.notes
    if args.append_note:
        prev = existing.get("notes") or ""
        notes = f"{prev}\n{args.append_note}".strip() if prev else args.append_note
    updated = store.update_backlog_idea(
        args.id,
        status=args.status,
        priority=args.priority,
        title=args.title,
        hypothesis=args.hypothesis,
        proposed_change=args.change,
        scope=args.scope,
        expected_gain=args.expected_gain,
        evidence=args.evidence,
        notes=notes,
    )
    assert updated is not None
    print(f"Updated backlog idea #{updated['id']} [P{updated['priority']}] ({updated['status']}): {updated['title']}")
    return 0


def cmd_promote_idea(args: argparse.Namespace, paths: WorkspacePaths) -> int:
    paths.ensure_dirs()
    store = ExperimentStore(paths.db_path)
    idea = store.get_backlog_idea(args.id)
    if not idea:
        print(f"Error: backlog idea #{args.id} not found.", file=sys.stderr)
        return 1
    if idea["status"] == "promoted" and idea.get("promoted_experiment_id") and not args.force:
        print(
            f"Error: backlog idea #{args.id} was already promoted to {idea['promoted_experiment_id']} "
            f"(use --force to promote again).",
            file=sys.stderr,
        )
        return 1
    hw = _load_or_discover_hardware(paths, store)
    parent_id = args.parent
    if args.from_best and not parent_id:
        accepted = store.list_experiments(
            limit=100,
            engine_name=idea["engine_name"],
            status="accepted",
            model_name=idea["model_name"] or None,
        )
        accepted_hw = [
            e for e in accepted
            if e.get("hardware_fingerprint") == hw.fingerprint() and e.get("score_s") is not None
        ]
        if accepted_hw:
            accepted_hw.sort(key=lambda e: (float(e["score_s"]), e["created_at"]), reverse=True)
            parent_id = accepted_hw[0]["id"]
    exp = propose_experiment(
        store=store,
        paths=paths,
        hardware=hw,
        engine_name=idea["engine_name"],
        hypothesis=idea["hypothesis"],
        proposed_change=idea["proposed_change"],
        optimization_class=idea["optimization_class"],
        scope=idea["scope"],
        parent_experiment_id=parent_id,
    )
    store.update_backlog_idea(
        idea["id"],
        status="promoted",
        promoted_experiment_id=exp["id"],
    )
    print(f"Promoted backlog idea #{idea['id']} -> {exp['id']} (class={exp['optimization_class']})")
    if parent_id:
        print(f"  Parent   : {parent_id}")
    print(f"  Worktree : {exp['worktree_path']}")
    print(f"  Branch   : {exp['branch_name']} (base {exp['base_commit'][:10]})")
    return 0


def cmd_run_agent(args: argparse.Namespace, paths: WorkspacePaths) -> int:
    paths.ensure_dirs()
    store = ExperimentStore(paths.db_path)
    exp = store.get_experiment(args.exp)
    if not exp:
        print(f"Error: experiment '{args.exp}' not found.", file=sys.stderr)
        return 1
    wt_raw = exp.get("worktree_path")
    if not wt_raw or not Path(wt_raw).exists():
        print(f"Error: worktree does not exist for '{args.exp}': {wt_raw}", file=sys.stderr)
        return 1

    hw = _load_or_discover_hardware(paths, store)
    history = store.search_experiments(exp["hypothesis"], limit=args.history_limit)
    history = [h for h in history if h["id"] != exp["id"]]
    prompt = build_implementer_prompt(
        experiment=exp,
        hardware=hw,
        history=history,
        template_path=paths.prompts_dir / "implementer.md",
    )

    store.update_experiment(exp["id"], status="implementing")
    res = run_coding_agent(
        agent=args.agent,
        worktree_path=Path(wt_raw),
        prompt=prompt,
        prompt_dir=paths.workspace_dir / "prompts",
        exp_id=exp["id"],
        custom_cmd=args.cmd,
        timeout=args.timeout,
        dry_run=args.dry_run,
    )
    print(f"Prompt saved to: {res.prompt_path}")
    if res.dry_run:
        print(f"[dry-run] Command: {' '.join(res.command[:4])} ...")
        return 0
    if res.returncode != 0:
        print(f"Agent '{args.agent}' exited with code {res.returncode}", file=sys.stderr)
        if res.stderr:
            print(res.stderr[-1500:], file=sys.stderr)
        return res.returncode
    print(f"Agent '{args.agent}' completed successfully in {wt_raw}")
    return 0


def cmd_evaluate_experiment(args: argparse.Namespace, paths: WorkspacePaths) -> int:
    paths.ensure_dirs()
    store = ExperimentStore(paths.db_path)
    hw = _load_or_discover_hardware(paths, store)
    model_path = Path(args.model).resolve()
    if not model_path.exists():
        print(f"Error: model file not found: {model_path}", file=sys.stderr)
        return 1

    suite = _load_suite(args.config, args.repetitions, args.warmup)
    exp_row = store.get_experiment(args.exp)
    effective_baseline = args.baseline_run
    extra_server_args: list[str] | None = None
    if exp_row:
        best_rt = store.get_best_runtime_config(
            engine_name=exp_row["engine_name"],
            hardware_fingerprint=hw.fingerprint(),
            suite_name=suite.name,
            model_name=model_path.name,
        )
        if best_rt and best_rt.get("extra_args"):
            rt_run_id = best_rt.get("run_id")
            if effective_baseline is None and rt_run_id:
                effective_baseline = int(rt_run_id)
                extra_server_args = list(best_rt["extra_args"])
                print(
                    f"Using active tuned runtime args (ref Run #{effective_baseline}): "
                    f"{' '.join(extra_server_args)}"
                )
            elif effective_baseline is not None and rt_run_id and int(effective_baseline) == int(rt_run_id):
                extra_server_args = list(best_rt["extra_args"])
                print(
                    f"Using active tuned runtime args (ref Run #{effective_baseline}): "
                    f"{' '.join(extra_server_args)}"
                )

    result = evaluate_experiment(
        store=store,
        paths=paths,
        hardware=hw,
        exp_id=args.exp,
        model_path=model_path,
        suite=suite,
        backend=args.backend,
        baseline_run_id=effective_baseline,
        extra_cmake_flags=args.cmake_arg or [],
        min_speedup=args.min_speedup,
        skip_correctness=args.skip_correctness,
        extra_server_args=extra_server_args,
    )
    print(f"Experiment {result['experiment_id']} -> {result['status'].upper()} (S(E)={result['score_s']:.4f})")
    print(f"  Correctness : {result['correctness']['reason']}")
    print(f"  Decision    : {result['decision_reason']}")
    for wl in result["comparison"]["per_workload"]:
        pp_s = f"{wl['pp_speedup']:.3f}x" if wl.get("pp_speedup") else "-"
        tg_s = f"{wl['tg_speedup']:.3f}x" if wl.get("tg_speedup") else "-"
        print(f"    - {wl['workload']:16s} pp={pp_s:>7} | tg={tg_s:>7}")
    return 0


def cmd_history(args: argparse.Namespace, paths: WorkspacePaths) -> int:
    if not paths.db_path.exists():
        print("No experiments database found yet.")
        return 0
    store = ExperimentStore(paths.db_path)
    rows = (
        store.search_experiments(args.query, limit=args.limit)
        if args.query
        else store.list_experiments(limit=args.limit, engine_name=args.engine, status=args.status)
    )
    if not rows:
        print("No experiments matched.")
        return 0

    header = f"{'ID':<9} {'Parent':<9} {'Status':<10} {'Class':<14} {'S(E)':>7} {'Hypothesis'}"
    print(header)
    print("-" * 88)
    for e in rows:
        s_str = f"{e['score_s']:.4f}" if isinstance(e.get("score_s"), (int, float)) else "-"
        parent = e.get("parent_experiment_id") or "-"
        hyp = e["hypothesis"].replace("\n", " ")[:48]
        print(f"{e['id']:<9} {parent:<9} {e['status']:<10} {e['optimization_class']:<14} {s_str:>7} {hyp}")
    return 0


def cmd_cleanup_worktree(args: argparse.Namespace, paths: WorkspacePaths) -> int:
    store = ExperimentStore(paths.db_path)
    cleanup_experiment_worktree(store, args.exp)
    print(f"Cleaned up worktree for experiment '{args.exp}' (records & diff preserved in SQLite).")
    return 0


def cmd_optimize(args: argparse.Namespace, paths: WorkspacePaths) -> int:
    paths.ensure_dirs()
    store = ExperimentStore(paths.db_path)
    hw = _load_or_discover_hardware(paths, store)
    model_path = Path(args.model).resolve()
    if not model_path.exists():
        print(f"Error: model file not found: {model_path}", file=sys.stderr)
        return 1

    suite = _load_suite(args.config, args.repetitions, args.warmup)

    budget = OptimizationBudget(
        max_experiments=args.max_experiments,
        max_hours=args.max_hours,
        max_consecutive_failures=args.max_failures,
        min_speedup=args.min_speedup,
        max_build_retries=args.max_build_retries,
        agent_timeout_s=args.timeout,
        reasoning_effort=args.reasoning_effort,
        researcher_reasoning_effort=args.researcher_reasoning_effort,
        search_strategy=args.strategy,
        beam_width=args.beam_width,
        allow_stepping_stones=args.allow_stepping_stones,
        enable_crossover=not args.no_crossover,
        retune_on_accept=args.retune_on_accept,
        web_search=args.web_search,
        keep_rejected_worktrees=args.keep_rejected,
        agent_gpu_access=args.agent_gpu_access,
    )
    summary = run_optimization_loop(
        store=store,
        paths=paths,
        hardware=hw,
        engine_name=args.engine,
        model_path=model_path,
        suite=suite,
        budget=budget,
        agent=args.agent,
        agent_cmd=args.cmd,
        researcher_agent=args.researcher_agent,
        researcher_cmd=args.researcher_cmd,
        backend=args.backend,
        baseline_run_id=args.baseline_run,
        extra_cmake_flags=args.cmake_arg or [],
        skip_correctness=args.skip_correctness,
    )
    print("\n=== Optimization Session Summary ===")
    print(f"  Stop reason : {summary.stop_reason}")
    print(
        f"  Experiments : {summary.experiments_attempted} "
        f"(accepted={summary.accepted}, rejected={summary.rejected}, failed={summary.failed})"
    )
    print(f"  Best exp    : {summary.best_experiment_id or 'baseline'} (S(E)={summary.best_score_s:.4f})")
    print(f"  Elapsed     : {summary.elapsed_seconds:.1f}s")
    return 0


def cmd_export_best(args: argparse.Namespace, paths: WorkspacePaths) -> int:
    if not paths.db_path.exists():
        print("Error: no experiments database found.", file=sys.stderr)
        return 1
    store = ExperimentStore(paths.db_path)
    hw_fp = None if args.any_hardware else _load_or_discover_hardware(paths, store).fingerprint()
    out_path = Path(args.output) if args.output else None
    model_name = Path(args.model).name if args.model else None
    try:
        info = export_best_patch(
            store=store,
            engine_name=args.engine,
            hardware_fingerprint=hw_fp,
            output_path=out_path,
            model_name=model_name,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if out_path:
        print(
            f"Exported best patch from {info['experiment_id']} "
            f"(S(E)={info['score_s']:.4f}, base={info['base_commit'] or 'n/a'}) -> {out_path}"
        )
    else:
        print(info["patch_diff"])
    return 0


def cmd_profile(args: argparse.Namespace, paths: WorkspacePaths) -> int:
    paths.ensure_dirs()
    store = ExperimentStore(paths.db_path)
    hw = _load_or_discover_hardware(paths, store)
    model_path = Path(args.model).resolve()
    if not model_path.exists():
        print(f"Error: model file not found: {model_path}", file=sys.stderr)
        return 1

    engine = store.get_engine(args.engine)
    if not engine:
        print(f"Error: engine '{args.engine}' not registered.", file=sys.stderr)
        return 1

    build_row = store.get_latest_build(args.engine, hw.fingerprint())
    if not build_row:
        print(
            f"Error: no build found for '{args.engine}' on hardware {hw.fingerprint()}. "
            "Run `build-engine` first.",
            file=sys.stderr,
        )
        return 1

    artifact = BuildArtifact(
        engine_name=args.engine,
        engine_type=engine["engine_type"],
        repo_path=Path(engine["repo_path"]),
        build_dir=Path(build_row["build_dir"]),
        backend=str(build_row["backend"]),
        git_commit=build_row["git_commit"],
        git_dirty=bool(build_row["git_dirty"]),
        cmake_flags=list(build_row["cmake_flags"]),
        binaries=dict(build_row["binaries"]),
    )

    openai_suite: OpenAISessionSuite | None = None
    if args.config and not args.classic:
        cfg_p = Path(args.config)
        if not cfg_p.is_absolute():
            cfg_p = paths.root / cfg_p
        if is_openai_session_config(cfg_p):
            openai_suite = OpenAISessionSuite.from_file(cfg_p)
            best_rt = store.get_best_runtime_config(
                engine_name=args.engine,
                hardware_fingerprint=hw.fingerprint(),
                suite_name=openai_suite.name,
                model_name=model_path.name,
            )
            if best_rt and best_rt.get("extra_args"):
                openai_suite.extra_server_args = [
                    *openai_suite.extra_server_args,
                    *list(best_rt["extra_args"]),
                ]
                print(
                    f"Applying active tuned runtime args (from autotune Run #{best_rt.get('run_id')}): "
                    f"{' '.join(best_rt['extra_args'])}"
                )

    if openai_suite is not None:
        print(
            f"Profiling '{args.engine}' ({artifact.backend}) on {model_path.name} "
            f"(profiler={args.profiler}, mode=openai_session '{openai_suite.name}', "
            f"max_turns={openai_suite.max_turns}, target={openai_suite.target_seconds:.0f}s)..."
        )
    else:
        print(
            f"Profiling '{args.engine}' ({artifact.backend}) on {model_path.name} "
            f"(profiler={args.profiler}, p={args.prompt_tokens}, n={args.output_tokens})..."
        )
    report = collect_profile(
        artifact=artifact,
        model_path=model_path,
        hardware=hw,
        profiles_dir=paths.profiles_dir,
        profiler=args.profiler,
        prompt_tokens=args.prompt_tokens,
        output_tokens=args.output_tokens,
        build_id=int(build_row["id"]),
        openai_session_suite=openai_suite,
    )
    prof_id = store.save_profile(report.to_dict())

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0

    print(f"\nProfile #{prof_id} saved (profiler={report.profiler})")
    print(f"  Bottlenecks : {', '.join(report.bottleneck_tags) or 'none'}")
    print(f"  Summary     : {report.bottleneck_summary}")
    if report.raw_report_path:
        print(f"  Raw Trace   : {report.raw_report_path}")

    if report.top_kernels:
        print("\nTop Kernels / Symbols:")
        print(f"  {'Time%':>6}  {'Total(ms)':>10}  {'Calls':>8}  {'Avg(us)':>9}  Name")
        print("  " + "-" * 78)
        for k in report.top_kernels[: args.top]:
            print(
                f"  {k.time_pct:5.1f}%  {k.total_time_ms:10.2f}  {k.instances:8d}  "
                f"{k.avg_us:9.2f}  {k.name[:56]}"
            )
    if report.memcpy_ops:
        print("\nGPU Memory Transfers:")
        for m in report.memcpy_ops[:5]:
            print(
                f"  {m.time_pct:5.1f}%  {m.total_time_ms:10.2f} ms  "
                f"({m.instances} calls)  {m.name}"
            )
    if report.osrt_ops:
        print("\nOS Runtime / CPU Syscalls (osrt):")
        for o in report.osrt_ops[:6]:
            print(
                f"  {o.time_pct:5.1f}%  {o.total_time_ms:10.2f} ms  "
                f"({o.instances} calls)  {o.name}"
            )
    if report.cpu_hotspots:
        print("\nCPU Hotspots (perf):")
        for c in report.cpu_hotspots[:8]:
            print(f"  {c.time_pct:5.1f}%  {c.name[:68]}")
    if report.notes:
        print(f"\nNote: {report.notes}")
    return 0


def cmd_combine_experiments(args: argparse.Namespace, paths: WorkspacePaths) -> int:
    paths.ensure_dirs()
    store = ExperimentStore(paths.db_path)
    hw = _load_or_discover_hardware(paths, store)
    combined = combine_experiments(
        store=store,
        paths=paths,
        hardware=hw,
        exp_a_id=args.exp_a,
        exp_b_id=args.exp_b,
    )
    print(f"Created crossover experiment {combined['id']} ({args.exp_a} + {args.exp_b})")
    print(f"  Worktree : {combined['worktree_path']}")
    if args.model:
        model_path = Path(args.model).resolve()
        suite = WorkloadSuite.from_file(args.config)
        res = evaluate_experiment(
            store=store,
            paths=paths,
            hardware=hw,
            exp_id=combined["id"],
            model_path=model_path,
            suite=suite,
            backend=args.backend,
            min_speedup=args.min_speedup,
            skip_correctness=args.skip_correctness,
        )
        print(f"  Result   : {res['status'].upper()} (S(E)={res['score_s']:.4f}) - {res['decision_reason']}")
    return 0


def cmd_tree(args: argparse.Namespace, paths: WorkspacePaths) -> int:
    if not paths.db_path.exists():
        print("No experiments database found yet.")
        return 0
    store = ExperimentStore(paths.db_path)
    exps = store.list_experiments(limit=args.limit, engine_name=args.engine)
    print(format_experiment_tree(exps))
    return 0


def cmd_validate_quality(args: argparse.Namespace, paths: WorkspacePaths) -> int:
    paths.ensure_dirs()
    store = ExperimentStore(paths.db_path)
    hw = _load_or_discover_hardware(paths, store)
    model_path = Path(args.model).resolve()
    if not model_path.exists():
        print(f"Error: model file not found: {model_path}", file=sys.stderr)
        return 1
    engine = store.get_engine(args.engine)
    if not engine:
        print(f"Error: engine '{args.engine}' not registered.", file=sys.stderr)
        return 1
    build_row = store.get_latest_build(args.engine, hw.fingerprint())
    if not build_row:
        print(f"Error: no build found for '{args.engine}'. Run `build-engine` first.", file=sys.stderr)
        return 1

    artifact = BuildArtifact(
        engine_name=args.engine,
        engine_type=engine["engine_type"],
        repo_path=Path(engine["repo_path"]),
        build_dir=Path(build_row["build_dir"]),
        backend=str(build_row["backend"]),
        git_commit=build_row["git_commit"],
        git_dirty=bool(build_row["git_dirty"]),
        cmake_flags=list(build_row["cmake_flags"]),
        binaries=dict(build_row["binaries"]),
    )
    cases = load_jsonl_quality_cases(args.dataset, max_cases=args.max_cases) if args.dataset else None
    ppl_file = Path(args.perplexity_file).resolve() if args.perplexity_file else None

    print(f"Validating cognitive quality of '{args.engine}' on {model_path.name}...")
    report = validate_quality_suite(
        artifact=artifact,
        model_path=model_path,
        hardware=hw,
        cases=cases,
        min_pass_rate=args.min_pass_rate,
        perplexity_file=ppl_file,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0 if report.passed else 1

    print(f"  Status       : {'PASSED' if report.passed else 'FAILED'}")
    print(f"  Summary      : {report.reason}")
    if report.perplexity is not None:
        print(f"  Perplexity   : {report.perplexity:.4f}")
    for cat, st in sorted(report.category_scores.items()):
        print(f"    - {cat:16s} {st['passed']}/{st['total']} passed")
    for d in report.details:
        flag = "OK" if d["passed"] else ("DEGEN" if d["degenerated"] else "FAIL")
        print(f"      [{flag:5s}] {d['case_id']:24s} -> {d['output_preview'][:60]}")
    return 0 if report.passed else 1


def cmd_autotune(args: argparse.Namespace, paths: WorkspacePaths) -> int:
    paths.ensure_dirs()
    store = ExperimentStore(paths.db_path)
    hw = _load_or_discover_hardware(paths, store)
    model_path = Path(args.model).resolve()
    if not model_path.exists():
        print(f"Error: model file not found: {model_path}", file=sys.stderr)
        return 1

    engine = store.get_engine(args.engine)
    if not engine:
        print(f"Error: engine '{args.engine}' not registered.", file=sys.stderr)
        return 1

    build_row = store.get_latest_build(args.engine, hw.fingerprint())
    if not build_row:
        print(f"Error: no build found for '{args.engine}'. Run `build-engine` first.", file=sys.stderr)
        return 1

    artifact = BuildArtifact(
        engine_name=args.engine,
        engine_type=engine["engine_type"],
        repo_path=Path(engine["repo_path"]),
        build_dir=Path(build_row["build_dir"]),
        backend=str(build_row["backend"]),
        git_commit=build_row["git_commit"],
        git_dirty=bool(build_row["git_dirty"]),
        cmake_flags=list(build_row["cmake_flags"]),
        binaries=dict(build_row["binaries"]),
    )
    suite = _load_suite(args.config, args.repetitions, args.warmup)
    summary = run_agentic_autotune(
        store=store,
        paths=paths,
        hardware=hw,
        artifact=artifact,
        model_path=model_path,
        suite=suite,
        agent=args.agent,
        agent_cmd=args.cmd,
        max_trials=args.max_trials,
        min_speedup=args.min_speedup,
        reasoning_effort=args.reasoning_effort,
        web_search=args.web_search,
        build_id=int(build_row["id"]),
        baseline_run_id=args.baseline_run,
        validate_quality=not args.skip_quality,
        timeout=args.timeout,
    )
    print("\n=== Agentic Autotune Summary ===")
    print(f"  Trials      : {summary.trials_run} (accepted={summary.accepted}, rejected={summary.rejected}, failed={summary.failed})")
    print(f"  Best S(E)   : {summary.best_score_s:.4f}")
    print(f"  Best Flags  : {' '.join(summary.best_extra_args) if summary.best_extra_args else '(baseline defaults)'}")
    return 0


def cmd_compare_engines(args: argparse.Namespace, paths: WorkspacePaths) -> int:
    if not paths.db_path.exists():
        print("No experiments database found yet.")
        return 0
    store = ExperimentStore(paths.db_path)
    hw_fp = None if args.any_hardware else _load_or_discover_hardware(paths, store).fingerprint()
    model_filter = Path(args.model).name if args.model else None

    runs = store.list_benchmark_runs(limit=500)
    best_by_engine: dict[tuple[str, str, str], dict[str, object]] = {}
    for r in runs:
        if r["status"] != "completed":
            continue
        if hw_fp and r["hardware_fingerprint"] != hw_fp:
            continue
        if model_filter and r["model_name"] != model_filter:
            continue
        if args.suite and r["suite_name"] != args.suite:
            continue
        key = (str(r["engine_name"]), str(r["model_name"]), str(r["suite_name"]))
        tg = float((r.get("summary") or {}).get("weighted_decode_tps") or 0.0)
        prev = best_by_engine.get(key)
        if prev is None or tg > float(prev["decode_tps"]):
            best_by_engine[key] = {
                "run_id": r["id"],
                "engine": r["engine_name"],
                "backend": r.get("backend") or "-",
                "model": r["model_name"],
                "suite": r["suite_name"],
                "kind": r["run_kind"],
                "decode_tps": tg,
                "prefill_tps": float((r.get("summary") or {}).get("weighted_prefill_tps") or 0.0),
                "time_s": float((r.get("summary") or {}).get("weighted_total_time_s") or 0.0),
            }

    if not best_by_engine:
        print("No completed benchmark runs matched the filter.")
        return 0

    rows = sorted(best_by_engine.values(), key=lambda x: (str(x["model"]), str(x["suite"]), -float(x["decode_tps"])))
    header = (
        f"{'Engine':<14} {'Backend':<7} {'Kind':<10} {'Suite':<15} "
        f"{'Model':<26} {'Decode t/s':>10} {'Prefill t/s':>11} {'Time(s)':>8}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{str(row['engine']):<14} {str(row['backend']):<7} {str(row['kind']):<10} "
            f"{str(row['suite'])[:15]:<15} {str(row['model'])[:26]:<26} "
            f"{float(row['decode_tps']):>10.2f} {float(row['prefill_tps']):>11.2f} {float(row['time_s']):>8.2f}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="optimizer",
        description="Hardware-aware LLM Inference Optimization Harness (Phase 1 & 2 MVP)",
    )
    parser.add_argument(
        "--root",
        default=None,
        help="Project root directory (defaults to current working directory).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_hw = sub.add_parser("discover-hardware", help="Inspect machine hardware and run microbenchmarks.")
    p_hw.add_argument(
        "--measure",
        action="store_true",
        help="Compile and run local CPU/GPU bandwidth & PCIe microbenchmarks.",
    )
    p_hw.add_argument("--output", default=None, help="Output JSON path for hardware profile.")
    p_hw.add_argument("--json", action="store_true", help="Print full JSON profile to stdout.")
    p_hw.add_argument("--no-db", action="store_true", help="Do not persist profile into SQLite.")

    p_reg = sub.add_parser("register-engine", help="Register a local inference engine repository.")
    p_reg.add_argument(
        "--type",
        required=True,
        choices=["llama_cpp", "ik_llama_cpp", "strata", "vllm", "custom"],
    )
    p_reg.add_argument("--path", required=True, help="Path to local engine repository.")
    p_reg.add_argument("--name", default=None, help="Logical name for the registered engine.")

    p_bld = sub.add_parser("build-engine", help="Build a registered engine for the current hardware.")
    p_bld.add_argument("--engine", required=True, help="Registered engine name.")
    p_bld.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "cuda", "metal", "rocm", "vulkan", "cpu"],
        help="Target compute backend (default: auto).",
    )
    p_bld.add_argument(
        "--cmake-arg",
        action="append",
        default=[],
        help="Extra CMake flag (repeatable).",
    )

    p_base = sub.add_parser("baseline", help="Run a reproducible baseline benchmark suite.")
    p_base.add_argument("--engine", required=True, help="Registered engine name.")
    p_base.add_argument("--model", required=True, help="Path to GGUF model file.")
    p_base.add_argument(
        "--config",
        default="configs/agentic_long_session.json",
        help="Workload suite JSON/TOML file (default: configs/agentic_long_session.json).",
    )
    p_base.add_argument("--repetitions", type=int, default=None, help="Override repetitions per workload.")
    p_base.add_argument("--warmup", type=int, default=None, help="Override warmup runs.")
    p_base.add_argument(
        "--bench-bin",
        default=None,
        help="Optional path to an existing llama-bench binary (skips build lookup).",
    )

    p_lb = sub.add_parser("leaderboard", help="Display recorded baseline and benchmark runs.")
    p_lb.add_argument("--limit", type=int, default=20, help="Maximum rows to display.")

    # Phase 2 commands
    p_prop = sub.add_parser("propose-experiment", help="Register a hypothesis and create an isolated Git worktree.")
    p_prop.add_argument("--engine", required=True, help="Registered engine name.")
    p_prop.add_argument("--hypothesis", required=True, help="Explicit, testable optimization hypothesis.")
    p_prop.add_argument("--change", required=True, help="Proposed code or build modification.")
    p_prop.add_argument(
        "--class",
        dest="opt_class",
        default="A_equivalent",
        choices=["A_equivalent", "B_approximate", "C_algorithmic"],
        help="Optimization correctness class (default: A_equivalent).",
    )
    p_prop.add_argument("--scope", action="append", default=[], help="Target subsystem/file (repeatable).")
    p_prop.add_argument("--parent", default=None, help="Optional parent experiment ID to branch from.")

    p_ag = sub.add_parser("run-agent", help="Invoke a coding agent inside an experiment's isolated worktree.")
    p_ag.add_argument("--exp", required=True, help="Experiment ID (e.g. exp_0001).")
    p_ag.add_argument(
        "--agent",
        required=True,
        choices=["codex", "agy", "claude", "opencode", "custom"],
        help="Coding agent CLI to invoke.",
    )
    p_ag.add_argument("--cmd", default=None, help="Command template for --agent custom ({worktree}, {prompt_file}).")
    p_ag.add_argument("--timeout", type=float, default=1800.0, help="Agent timeout in seconds.")
    p_ag.add_argument("--history-limit", type=int, default=5, help="Max related past experiments in prompt.")
    p_ag.add_argument("--dry-run", action="store_true", help="Render prompt and show command without executing.")

    p_eval = sub.add_parser("evaluate-experiment", help="Build, validate, benchmark, and decide an experiment.")
    p_eval.add_argument("--exp", required=True, help="Experiment ID (e.g. exp_0001).")
    p_eval.add_argument("--model", required=True, help="Path to GGUF model file.")
    p_eval.add_argument("--config", default="configs/agentic_long_session.json", help="Workload suite JSON/TOML file (default: configs/agentic_long_session.json).")
    p_eval.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "cuda", "metal", "rocm", "vulkan", "cpu"],
    )
    p_eval.add_argument("--baseline-run", type=int, default=None, help="Explicit baseline run ID.")
    p_eval.add_argument("--repetitions", type=int, default=None, help="Override repetitions per workload.")
    p_eval.add_argument("--warmup", type=int, default=None, help="Override warmup runs.")
    p_eval.add_argument(
        "--min-speedup",
        type=_parse_min_speedup,
        default="auto",
        help="Min S(E) to accept: 'auto' (statistical noise floor) or float like 1.01 (default: auto).",
    )
    p_eval.add_argument("--cmake-arg", action="append", default=[], help="Extra CMake flag (repeatable).")
    p_eval.add_argument("--skip-correctness", action="store_true", help="Skip llama-cli equivalence check.")

    p_hist = sub.add_parser("history", help="Query experimental memory (SQLite FTS5).")
    p_hist.add_argument("--query", default=None, help="Full-text search query across hypotheses/changes/decisions.")
    p_hist.add_argument("--engine", default=None, help="Filter by engine name.")
    p_hist.add_argument("--status", default=None, help="Filter by experiment status.")
    p_hist.add_argument("--limit", type=int, default=20, help="Maximum experiments to show.")

    p_clean = sub.add_parser("cleanup-worktree", help="Remove an experiment's isolated Git worktree.")
    p_clean.add_argument("--exp", required=True, help="Experiment ID (e.g. exp_0001).")

    # Phase 3 commands
    p_opt = sub.add_parser("optimize", help="Run autonomous optimization loop within budget constraints.")
    p_opt.add_argument("--engine", required=True, help="Registered engine name.")
    p_opt.add_argument("--model", required=True, help="Path to GGUF model file.")
    p_opt.add_argument(
        "--agent",
        required=True,
        choices=["codex", "agy", "claude", "opencode", "custom"],
        help="Coding agent CLI used for implementation (and research by default).",
    )
    p_opt.add_argument("--cmd", default=None, help="Command template when --agent custom is used.")
    p_opt.add_argument(
        "--researcher-agent",
        default=None,
        choices=["codex", "agy", "claude", "opencode", "custom"],
        help="Optional separate agent CLI for hypothesis generation.",
    )
    p_opt.add_argument("--researcher-cmd", default=None, help="Command template for --researcher-agent custom.")
    p_opt.add_argument("--config", default="configs/agentic_long_session.json", help="Workload suite JSON/TOML file (default: configs/agentic_long_session.json).")
    p_opt.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "cuda", "metal", "rocm", "vulkan", "cpu"],
    )
    p_opt.add_argument("--baseline-run", type=int, default=None, help="Explicit baseline run ID.")
    p_opt.add_argument("--max-experiments", type=int, default=10, help="Max experiments to run (default: 10).")
    p_opt.add_argument("--max-hours", type=float, default=2.0, help="Max wall-clock hours (default: 2.0).")
    p_opt.add_argument("--max-failures", type=int, default=3, help="Stop after N consecutive failures (default: 3).")
    p_opt.add_argument("--max-build-retries", type=int, default=3, help="Build/correctness self-repair retries (default: 3).")
    p_opt.add_argument(
        "--min-speedup",
        type=_parse_min_speedup,
        default="auto",
        help="Min relative S(E) gain to accept: 'auto' (statistical) or float like 1.01 (default: auto).",
    )
    p_opt.add_argument("--timeout", type=float, default=1800.0, help="Per-agent invocation timeout in seconds.")
    p_opt.add_argument(
        "--reasoning-effort",
        default="medium",
        choices=["low", "medium", "high"],
        help="Reasoning effort for supported agents like codex (default: medium).",
    )
    p_opt.add_argument(
        "--researcher-reasoning-effort",
        default=None,
        choices=["low", "medium", "high"],
        help="Optional separate reasoning effort for the Researcher (defaults to --reasoning-effort).",
    )
    p_opt.add_argument(
        "--strategy",
        default="beam",
        choices=["beam", "greedy"],
        help="Search strategy for parent selection (default: beam).",
    )
    p_opt.add_argument("--beam-width", type=int, default=3, help="Elite population size for beam search (default: 3).")
    p_opt.add_argument(
        "--allow-stepping-stones",
        action="store_true",
        help="Allow slight regressions (>= 0.97) in elite beam to escape local optima.",
    )
    p_opt.add_argument("--no-crossover", action="store_true", help="Disable automatic patch crossover in beam search.")
    p_opt.add_argument(
        "--retune-on-accept",
        type=int,
        default=0,
        help="Run N agentic runtime autotune trials whenever a code experiment is accepted (default: 0).",
    )
    p_opt.add_argument(
        "--web-search",
        action="store_true",
        help="Enable live web search for Researcher and Autotuner agents (e.g. `codex --search`).",
    )
    p_opt.add_argument("--repetitions", type=int, default=None, help="Override repetitions per workload.")
    p_opt.add_argument("--warmup", type=int, default=None, help="Override warmup runs.")
    p_opt.add_argument("--cmake-arg", action="append", default=[], help="Extra CMake flag (repeatable).")
    p_opt.add_argument("--skip-correctness", action="store_true", help="Skip llama-cli equivalence check.")
    p_opt.add_argument("--keep-rejected", action="store_true", help="Keep rejected/failed worktrees on disk.")
    p_opt.add_argument(
        "--agent-gpu-access",
        action="store_true",
        help="Grant Implementer direct GPU/device access (e.g. codex danger-full-access) with control-plane integrity checks.",
    )

    p_exp = sub.add_parser("export-best", help="Export cumulative patch of the best accepted experiment.")
    p_exp.add_argument("--engine", required=True, help="Registered engine name.")
    p_exp.add_argument("--model", default=None, help="Optional model path/name to filter accepted experiments.")
    p_exp.add_argument("--output", default=None, help="Destination patch file (prints to stdout if omitted).")
    p_exp.add_argument("--any-hardware", action="store_true", help="Ignore current hardware fingerprint filter.")

    # Phase 4 commands
    p_prof = sub.add_parser("profile", help="Collect CPU/GPU kernel hotspots (nsys, perf, or fallback).")
    p_prof.add_argument("--engine", required=True, help="Registered engine name.")
    p_prof.add_argument("--model", required=True, help="Path to GGUF model file.")
    p_prof.add_argument(
        "--profiler",
        default="auto",
        choices=["auto", "nsys", "perf", "fallback"],
        help="Profiler backend (default: auto).",
    )
    p_prof.add_argument(
        "--config",
        default="configs/agentic_long_session.json",
        help="OpenAI multi-turn session JSON for realistic profiling (default: configs/agentic_long_session.json).",
    )
    p_prof.add_argument(
        "--classic",
        action="store_true",
        help="Use classic single-shot bench profiling (--prompt-tokens/--output-tokens) instead of OpenAI multi-turn session.",
    )
    p_prof.add_argument("--prompt-tokens", type=int, default=512, help="Prompt tokens for --classic profiling run.")
    p_prof.add_argument("--output-tokens", type=int, default=128, help="Output tokens for --classic profiling run.")
    p_prof.add_argument("--top", type=int, default=10, help="Number of top kernels to display.")
    p_prof.add_argument("--json", action="store_true", help="Print full JSON profile report.")

    # Phase 5 commands
    p_comb = sub.add_parser("combine-experiments", help="Combine patches from two independent experiments (crossover).")
    p_comb.add_argument("--exp-a", required=True, help="First experiment ID.")
    p_comb.add_argument("--exp-b", required=True, help="Second experiment ID.")
    p_comb.add_argument("--model", default=None, help="Optional GGUF model path to immediately evaluate combined patch.")
    p_comb.add_argument("--config", default="configs/agentic_long_session.json", help="Workload suite JSON/TOML file (default: configs/agentic_long_session.json).")
    p_comb.add_argument("--backend", default="auto", choices=["auto", "cuda", "metal", "rocm", "vulkan", "cpu"])
    p_comb.add_argument("--min-speedup", type=float, default=1.01, help="Min S(E) to accept.")
    p_comb.add_argument("--skip-correctness", action="store_true", help="Skip llama-cli equivalence check.")

    p_tree = sub.add_parser("tree", help="Display the experiment DAG tree with scores and statuses.")
    p_tree.add_argument("--engine", default=None, help="Filter by engine name.")
    p_tree.add_argument("--limit", type=int, default=100, help="Maximum experiments to include.")

    p_qual = sub.add_parser(
        "validate-quality",
        help="Run cognitive & anti-degeneration quality suite (tool-calling, coding, math, QA, perplexity).",
    )
    p_qual.add_argument("--engine", required=True, help="Registered engine name.")
    p_qual.add_argument("--model", required=True, help="Path to GGUF model file.")
    p_qual.add_argument("--dataset", default=None, help="Optional external JSONL dataset (generic or GSM8K format).")
    p_qual.add_argument("--max-cases", type=int, default=50, help="Max cases to load from --dataset.")
    p_qual.add_argument("--perplexity-file", default=None, help="Optional text file for llama-perplexity.")
    p_qual.add_argument("--min-pass-rate", type=float, default=0.80, help="Min pass rate (default: 0.80).")
    p_qual.add_argument("--json", action="store_true", help="Print full JSON quality report.")

    p_tune = sub.add_parser(
        "autotune",
        help="Agentic runtime flag autotuning (B1) without recompilation.",
    )
    p_tune.add_argument("--engine", required=True, help="Registered engine name.")
    p_tune.add_argument("--model", required=True, help="Path to GGUF model file.")
    p_tune.add_argument(
        "--config",
        default="configs/agentic_long_session.json",
        help="Workload suite JSON/TOML file (default: configs/agentic_long_session.json).",
    )
    p_tune.add_argument("--agent", required=True, choices=["codex", "agy", "claude", "opencode", "custom"])
    p_tune.add_argument("--cmd", default=None, help="Command template when --agent custom is used.")
    p_tune.add_argument("--max-trials", type=int, default=5, help="Max runtime flag sets to test (default: 5).")
    p_tune.add_argument("--min-speedup", type=_parse_min_speedup, default="auto", help="'auto' or float threshold.")
    p_tune.add_argument("--reasoning-effort", default="medium", choices=["low", "medium", "high"])
    p_tune.add_argument("--baseline-run", type=int, default=None, help="Explicit baseline run ID.")
    p_tune.add_argument("--repetitions", type=int, default=None, help="Override repetitions per workload.")
    p_tune.add_argument("--warmup", type=int, default=None, help="Override warmup runs.")
    p_tune.add_argument("--timeout", type=float, default=600.0, help="Agent timeout in seconds.")
    p_tune.add_argument("--skip-quality", action="store_true", help="Skip quality suite check on runtime trials.")
    p_tune.add_argument(
        "--web-search",
        action="store_true",
        help="Enable live web search for the Autotuner agent (e.g. `codex --search`).",
    )

    # Phase 6 commands
    p_cmp = sub.add_parser("compare-engines", help="Compare best results across multiple registered engines.")
    p_cmp.add_argument("--model", default=None, help="Optional model path/name filter.")
    p_cmp.add_argument("--suite", default=None, help="Optional workload suite name filter.")
    p_cmp.add_argument("--any-hardware", action="store_true", help="Compare across all hardware fingerprints.")

    # Hypothesis backlog commands (Agent-Driven Lab Mode)
    p_add_idea = sub.add_parser("add-idea", help="Register a prioritized optimization hypothesis in the SQLite backlog (without creating a worktree yet).")
    p_add_idea.add_argument("--engine", required=True, help="Registered engine name.")
    p_add_idea.add_argument("--title", required=True, help="Short descriptive title of the optimization idea.")
    p_add_idea.add_argument("--hypothesis", required=True, help="Explicit, testable optimization hypothesis.")
    p_add_idea.add_argument("--change", required=True, help="Proposed architectural or code modification.")
    p_add_idea.add_argument("--model", default=None, help="Optional GGUF model path or filename.")
    p_add_idea.add_argument(
        "--class",
        dest="opt_class",
        default="A_equivalent",
        choices=["A_equivalent", "B_approximate", "C_algorithmic"],
        help="Optimization correctness class (default: A_equivalent).",
    )
    p_add_idea.add_argument("--scope", action="append", default=[], help="Target subsystem/file (repeatable).")
    p_add_idea.add_argument("--priority", type=int, default=50, help="Priority rank (lower = higher priority, default: 50).")
    p_add_idea.add_argument("--expected-gain", default="", help="Estimated speedup or Roofline gain (e.g. '+3% to +5% decode').")
    p_add_idea.add_argument("--evidence", default="", help="Measured profiling/Roofline evidence supporting this idea.")
    p_add_idea.add_argument("--notes", default="", help="Optional notes, caveats, or lessons learned.")

    p_list_ideas = sub.add_parser("list-ideas", help="List optimization hypotheses in the SQLite backlog.")
    p_list_ideas.add_argument("--engine", default=None, help="Filter by registered engine name.")
    p_list_ideas.add_argument("--model", default=None, help="Filter by model path or filename.")
    p_list_ideas.add_argument(
        "--status",
        default="open",
        choices=["open", "promoted", "dismissed", "all"],
        help="Filter by idea status (default: open).",
    )
    p_list_ideas.add_argument("--any-hardware", action="store_true", help="Include ideas from all hardware fingerprints.")
    p_list_ideas.add_argument("--limit", type=int, default=50, help="Maximum ideas to display (default: 50).")
    p_list_ideas.add_argument("--json", action="store_true", help="Output raw JSON.")

    p_upd_idea = sub.add_parser("update-idea", help="Update status, priority, or notes on a backlog idea.")
    p_upd_idea.add_argument("--id", type=int, required=True, help="Backlog idea ID.")
    p_upd_idea.add_argument("--status", default=None, choices=["open", "promoted", "dismissed"])
    p_upd_idea.add_argument("--priority", type=int, default=None, help="Updated priority rank (lower = higher).")
    p_upd_idea.add_argument("--title", default=None)
    p_upd_idea.add_argument("--hypothesis", default=None)
    p_upd_idea.add_argument("--change", default=None)
    p_upd_idea.add_argument("--scope", action="append", default=None, help="Replace target scopes (repeatable).")
    p_upd_idea.add_argument("--expected-gain", default=None)
    p_upd_idea.add_argument("--evidence", default=None)
    p_upd_idea.add_argument("--notes", default=None, help="Replace notes text.")
    p_upd_idea.add_argument("--append-note", default=None, help="Append a line to existing notes.")

    p_prom_idea = sub.add_parser("promote-idea", help="Promote a backlog idea into an isolated experiment worktree.")
    p_prom_idea.add_argument("--id", type=int, required=True, help="Backlog idea ID.")
    p_prom_idea.add_argument("--parent", default=None, help="Optional parent experiment ID to branch from.")
    p_prom_idea.add_argument(
        "--from-best",
        action="store_true",
        help="Automatically branch from the highest-scoring accepted experiment for this engine and hardware.",
    )
    p_prom_idea.add_argument("--force", action="store_true", help="Allow promoting an already-promoted idea again.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    paths = WorkspacePaths.from_root(args.root)

    dispatch = {
        "discover-hardware": cmd_discover_hardware,
        "register-engine": cmd_register_engine,
        "build-engine": cmd_build_engine,
        "baseline": cmd_baseline,
        "leaderboard": cmd_leaderboard,
        "propose-experiment": cmd_propose_experiment,
        "add-idea": cmd_add_idea,
        "list-ideas": cmd_list_ideas,
        "update-idea": cmd_update_idea,
        "promote-idea": cmd_promote_idea,
        "run-agent": cmd_run_agent,
        "evaluate-experiment": cmd_evaluate_experiment,
        "history": cmd_history,
        "cleanup-worktree": cmd_cleanup_worktree,
        "optimize": cmd_optimize,
        "export-best": cmd_export_best,
        "profile": cmd_profile,
        "combine-experiments": cmd_combine_experiments,
        "tree": cmd_tree,
        "validate-quality": cmd_validate_quality,
        "autotune": cmd_autotune,
        "compare-engines": cmd_compare_engines,
    }
    return dispatch[args.command](args, paths)


if __name__ == "__main__":
    raise SystemExit(main())

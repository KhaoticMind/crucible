"""Agentic runtime parameter autotuner (B1 stage + automatic re-tuning on new best builds)."""
from __future__ import annotations

import json
import re
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from optimizer.adapters import BuildArtifact, get_adapter
from optimizer.agents.researcher import VALID_OPT_CLASSES, _compact_hw
from optimizer.agents.runner import build_agent_env, run_coding_agent
from optimizer.config import WorkloadSuite, WorkspacePaths
from optimizer.evaluation import (
    AgenticSuite,
    OpenAISessionSuite,
    compare_runs,
    run_agentic_suite,
    run_baseline_suite,
    run_openai_session_suite,
)
from optimizer.evaluation.agentic import _estimate_model_size_gib
from optimizer.hardware.schema import HardwareProfile
from optimizer.storage import ExperimentStore
from optimizer.validation import validate_quality_suite

FORBIDDEN_FLAGS = {"-m", "--model", "--host", "--port", "-p", "-n", "-o", "--output-format"}


@dataclass
class ProposedRuntimeConfig:
    hypothesis: str
    extra_args: list[str]
    optimization_class: str = "A_equivalent"
    raw_output: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AutotuneSummary:
    engine_name: str
    suite_name: str
    baseline_run_id: int
    trials_run: int = 0
    accepted: int = 0
    rejected: int = 0
    failed: int = 0
    best_score_s: float = 1.0
    best_extra_args: list[str] = field(default_factory=list)
    best_config_id: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_HELP_KEYWORDS = (
    "moe",
    "fit",
    "override-tensor",
    "flash",
    "cache",
    "checkpoint",
    "slot",
    "spec",
    "draft",
    "ngram",
    "lookup",
    "batch",
    "ubatch",
    "thread",
    "mmap",
    "mlock",
    "numa",
    "kv",
    "swa",
    "defrag",
    "poll",
    "n-gpu-layers",
)


def capture_binary_help(
    binary_path: Path,
    max_chars: int = 12000,
    env: dict[str, str] | None = None,
) -> str:
    """Capture performance-relevant `--help` sections from an engine binary."""
    if not binary_path.exists():
        return "(binary --help unavailable; inspect the engine CLI parser in the repository)"
    try:
        proc = subprocess.run(
            [str(binary_path), "--help"],
            capture_output=True,
            text=True,
            timeout=10.0,
            env=env,
            check=False,
        )
        text = (proc.stdout or proc.stderr or "").strip()
        if proc.returncode != 0 and len(text) < 200:
            return (
                f"(binary --help exited with code {proc.returncode}: {text!r}; "
                "inspect the CLI argument parser in the engine repository directly)"
            )
        if len(text) <= max_chars:
            return text
        lines = text.splitlines()
        kept: list[str] = []
        keep_next = 0
        for line in lines:
            low = line.lower()
            if any(kw in low for kw in _HELP_KEYWORDS):
                kept.append(line)
                keep_next = 2
            elif keep_next > 0 and line.startswith(" "):
                kept.append(line)
                keep_next -= 1
            else:
                keep_next = 0
        filtered = "\n".join(kept).strip()
        return (filtered or text)[:max_chars]
    except (OSError, subprocess.TimeoutExpired):
        return "(binary --help unavailable; inspect the engine CLI parser in the repository)"


def parse_runtime_config_json(text: str) -> ProposedRuntimeConfig:
    """Extract and sanitize a ProposedRuntimeConfig JSON payload from agent output."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Autotuner agent returned empty output")

    candidates: list[str] = []
    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL | re.IGNORECASE):
        candidates.append(m.group(1))
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidates.append(cleaned[start : end + 1])

    parsed: dict[str, Any] | None = None
    last_err: Exception | None = None
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and "hypothesis" in obj and "extra_args" in obj:
                parsed = obj
                break
        except json.JSONDecodeError as exc:
            last_err = exc

    if parsed is None:
        raise ValueError(f"Could not parse runtime config JSON: {last_err or cleaned[:200]}")

    raw_args = parsed.get("extra_args")
    if not isinstance(raw_args, list) or not raw_args:
        raise ValueError("'extra_args' must be a non-empty list of CLI flag strings")
    extra_args = [str(a).strip() for a in raw_args if str(a).strip()]
    for token in extra_args:
        if token in FORBIDDEN_FLAGS:
            raise ValueError(f"Forbidden runtime flag proposed by autotuner: {token}")

    opt_class = str(parsed.get("optimization_class", "A_equivalent"))
    if opt_class not in VALID_OPT_CLASSES:
        opt_class = "A_equivalent"

    return ProposedRuntimeConfig(
        hypothesis=str(parsed["hypothesis"]).strip(),
        extra_args=extra_args,
        optimization_class=opt_class,
        raw_output=cleaned,
    )


def build_autotuner_prompt(
    engine_name: str,
    binary_name: str,
    hardware: HardwareProfile,
    baseline_summary: dict[str, Any],
    tried_configs: list[dict[str, Any]],
    help_excerpt: str,
    template_path: Path | None = None,
) -> str:
    default_tpl = Path(__file__).resolve().parents[3] / "prompts" / "autotuner.md"
    tpl_file = template_path or default_tpl
    if tpl_file.exists():
        template = tpl_file.read_text(encoding="utf-8")
    else:
        template = (
            "Propose JSON extra_args for {engine_name} ({binary_name}).\n"
            "Hardware:\n{hardware_summary}\nBaseline:\n{baseline_summary}\n"
            "Tried:\n{tried_configs}\nHelp:\n{help_excerpt}\n"
        )

    if not tried_configs:
        tried_text = "Nenhuma configuração testada ainda."
    else:
        lines = []
        for c in tried_configs[:15]:
            s_str = f"S(E)={c['score_s']:.4f}" if isinstance(c.get("score_s"), (int, float)) else "S(E)=n/a"
            status = "ACCEPTED" if c.get("accepted") else "REJECTED"
            tel = c.get("runtime_telemetry") or {}
            tel_parts: list[str] = []
            if tel.get("vram_used_peak_mib") is not None:
                tot = tel.get("vram_total_mib") or "?"
                free = tel.get("vram_free_min_mib")
                tel_parts.append(
                    f"vram_peak={tel['vram_used_peak_mib']}/{tot}MiB"
                    + (f"(min_free={free}MiB)" if free is not None else "")
                )
            if tel.get("gpu_util_mean_pct") is not None:
                tel_parts.append(f"gpu_util={tel['gpu_util_mean_pct']}%")
            tel_str = f" | {' '.join(tel_parts)}" if tel_parts else ""
            lines.append(
                f"- [{status}, {s_str}{tel_str}] args={c['extra_args']} | {c['hypothesis'][:120]} | {c.get('decision_reason', '')}"
            )
        tried_text = "\n".join(lines)

    return template.format(
        engine_name=engine_name,
        binary_name=binary_name,
        hardware_summary=json.dumps(_compact_hw(hardware), indent=2),
        baseline_summary=json.dumps(baseline_summary, indent=2),
        tried_configs=tried_text,
        help_excerpt=help_excerpt,
    )


def run_agentic_autotune(
    store: ExperimentStore,
    paths: WorkspacePaths,
    hardware: HardwareProfile,
    artifact: BuildArtifact,
    model_path: Path,
    suite: WorkloadSuite | AgenticSuite,
    agent: str = "codex",
    agent_cmd: str | None = None,
    max_trials: int = 5,
    min_speedup: float | str = "auto",
    reasoning_effort: str | None = "medium",
    web_search: bool = False,
    build_id: int | None = None,
    baseline_run_id: int | None = None,
    validate_quality: bool = True,
    timeout: float = 600.0,
    log_fn: Callable[[str], None] = print,
    proposer_fn: Callable[..., ProposedRuntimeConfig] | None = None,
) -> AutotuneSummary:
    """Run an agentic runtime-parameter autotuning loop (B1) without recompiling."""
    paths.ensure_dirs()
    is_agentic = isinstance(suite, (AgenticSuite, OpenAISessionSuite))

    if baseline_run_id is not None:
        baseline_run = store.get_benchmark_run(baseline_run_id)
    else:
        baseline_run = store.get_latest_baseline_run(
            engine_name=artifact.engine_name,
            hardware_fingerprint=hardware.fingerprint(),
            model_name=model_path.name,
            suite_name=suite.name,
        )
    if not baseline_run:
        raise RuntimeError(
            f"No matching baseline run found for suite='{suite.name}'. Run `./optimizer baseline` first."
        )

    preferred_bins = (
        ("llama-server", "strata-q4-lite", "strata-server", "strata")
        if is_agentic
        else ("llama-bench", "strata-q4-lite", "strata-bench", "strata")
    )
    binary_name = next((b for b in preferred_bins if b in artifact.binaries), next(iter(artifact.binaries), "engine"))
    bin_path = Path(artifact.binaries.get(binary_name, ""))
    help_excerpt = capture_binary_help(bin_path, env=build_agent_env(hardware))

    best_existing = store.get_best_runtime_config(
        artifact.engine_name, hardware.fingerprint(), suite.name, model_path.name
    )
    summary = AutotuneSummary(
        engine_name=artifact.engine_name,
        suite_name=suite.name,
        baseline_run_id=int(baseline_run["id"]),
        best_score_s=float(best_existing["score_s"]) if best_existing and best_existing.get("score_s") else 1.0,
        best_extra_args=list(best_existing["extra_args"]) if best_existing else [],
        best_config_id=int(best_existing["id"]) if best_existing else None,
    )

    log_fn(
        f"[autotune] Starting agentic runtime tuning on '{artifact.engine_name}' "
        f"(suite={suite.name}, baseline=#{baseline_run['id']}, trials={max_trials}, best_S={summary.best_score_s:.4f})"
    )

    adapter = get_adapter(artifact.engine_type)
    prompt_dir = paths.workspace_dir / "prompts"

    for trial in range(1, max_trials + 1):
        tried = store.list_runtime_configs(
            artifact.engine_name,
            hardware.fingerprint(),
            suite_name=suite.name,
            model_name=model_path.name,
            limit=20,
        )
        log_fn(f"\n[autotune] Trial {trial}/{max_trials} (best_S={summary.best_score_s:.4f})")

        enriched_baseline = {
            **baseline_run["summary"],
            "model_name": model_path.name,
            "model_size_gib": round(_estimate_model_size_gib(model_path), 2),
        }

        try:
            if proposer_fn is not None:
                proposal = proposer_fn(trial=trial, tried=tried, baseline_summary=enriched_baseline)
            else:
                prompt = build_autotuner_prompt(
                    engine_name=artifact.engine_name,
                    binary_name=binary_name,
                    hardware=hardware,
                    baseline_summary=enriched_baseline,
                    tried_configs=tried,
                    help_excerpt=help_excerpt,
                    template_path=paths.prompts_dir / "autotuner.md",
                )
                res = run_coding_agent(
                    agent=agent,
                    worktree_path=artifact.repo_path,
                    prompt=prompt,
                    prompt_dir=prompt_dir,
                    exp_id=f"autotune_{suite.name}_{trial:02d}",
                    custom_cmd=agent_cmd,
                    timeout=timeout,
                    dry_run=False,
                    read_only=True,
                    reasoning_effort=reasoning_effort,
                    env=build_agent_env(hardware),
                    web_search=web_search,
                )
                if res.returncode != 0:
                    raise RuntimeError(f"Autotuner agent exited with code {res.returncode}")
                proposal = parse_runtime_config_json(res.stdout)
        except Exception as exc:
            summary.failed += 1
            log_fn(f"[autotune] Trial {trial} proposal failed: {exc}")
            continue

        summary.trials_run += 1
        log_fn(f"[autotune] Proposed args: {proposal.extra_args} | {proposal.hypothesis[:110]}")

        # Benchmark the proposed runtime args
        try:
            if isinstance(suite, OpenAISessionSuite):
                bench = run_openai_session_suite(
                    artifact=artifact,
                    model_path=model_path,
                    suite=suite,
                    hardware=hardware,
                    store=store,
                    build_id=build_id,
                    run_kind="autotune",
                    extra_server_args=proposal.extra_args,
                )
            elif isinstance(suite, AgenticSuite):
                bench = run_agentic_suite(
                    artifact=artifact,
                    model_path=model_path,
                    suite=suite,
                    hardware=hardware,
                    store=store,
                    build_id=build_id,
                    run_kind="autotune",
                    extra_server_args=proposal.extra_args,
                )
            else:
                # Apply extra_args to a shallow copy of workloads
                cloned = WorkloadSuite(
                    name=suite.name,
                    workloads=[
                        type(w)(
                            **{
                                **w.__dict__,
                                "extra_args": [*w.extra_args, *proposal.extra_args],
                            }
                        )
                        for w in suite.workloads
                    ],
                    repetitions=suite.repetitions,
                    warmup_runs=suite.warmup_runs,
                    cooldown_seconds=suite.cooldown_seconds,
                )
                bench = run_baseline_suite(
                    adapter=adapter,
                    artifact=artifact,
                    model_path=model_path,
                    suite=cloned,
                    hardware=hardware,
                    store=store,
                    build_id=build_id,
                    run_kind="autotune",
                )
        except Exception as exc:
            summary.failed += 1
            store.save_runtime_config(
                engine_name=artifact.engine_name,
                build_id=build_id,
                hardware_fingerprint=hardware.fingerprint(),
                suite_name=suite.name,
                model_name=model_path.name,
                hypothesis=proposal.hypothesis,
                extra_args=proposal.extra_args,
                accepted=False,
                decision_reason=f"Runtime failed: {exc}",
            )
            log_fn(f"[autotune] Trial {trial} failed at runtime: {exc}")
            continue

        cand_run_id = int(bench["run_id"])

        # Quality check (for agentic / server args, ensures no degeneration or quality drop)
        quality_ok = True
        quality_note = ""
        if validate_quality and is_agentic and artifact.binaries.get("llama-server"):
            try:
                q_rep = validate_quality_suite(
                    artifact=artifact,
                    model_path=model_path,
                    hardware=hardware,
                    extra_server_args=proposal.extra_args,
                )
                quality_ok = q_rep.passed
                quality_note = q_rep.reason
            except Exception as exc:
                quality_ok = False
                quality_note = f"Quality check error: {exc}"

        threshold: float | str = (
            "auto"
            if (min_speedup == "auto" and summary.best_score_s <= 1.0)
            else (
                round(summary.best_score_s * 1.003, 4)
                if min_speedup == "auto"
                else round(summary.best_score_s * float(min_speedup), 4)
            )
        )
        comp = compare_runs(
            store=store,
            baseline_run_id=int(baseline_run["id"]),
            candidate_run_id=cand_run_id,
            correctness_passed=quality_ok,
            min_speedup=threshold,
        )
        reason = comp.decision_reason + (f" ({quality_note})" if quality_note and not quality_ok else "")
        cfg_id = store.save_runtime_config(
            engine_name=artifact.engine_name,
            build_id=build_id,
            hardware_fingerprint=hardware.fingerprint(),
            suite_name=suite.name,
            model_name=model_path.name,
            hypothesis=proposal.hypothesis,
            extra_args=proposal.extra_args,
            run_id=cand_run_id,
            score_s=comp.score_s,
            quality_passed=quality_ok,
            accepted=comp.accepted,
            decision_reason=reason,
        )

        rt_tel = bench.get("runtime_telemetry") or {}
        tel_log = ""
        if rt_tel.get("vram_used_peak_mib") is not None:
            tel_log = (
                f" [vram_peak={rt_tel['vram_used_peak_mib']}/{rt_tel.get('vram_total_mib', '?')}MiB, "
                f"min_free={rt_tel.get('vram_free_min_mib', '?')}MiB, "
                f"gpu_util={rt_tel.get('gpu_util_mean_pct', '?')}%]"
            )

        if comp.accepted:
            summary.accepted += 1
            if comp.score_s > summary.best_score_s:
                summary.best_score_s = comp.score_s
                summary.best_extra_args = list(proposal.extra_args)
                summary.best_config_id = cfg_id
            log_fn(f"[autotune] Trial {trial} ACCEPTED (S(E)={comp.score_s:.4f}){tel_log} args={proposal.extra_args}")
        else:
            summary.rejected += 1
            log_fn(f"[autotune] Trial {trial} REJECTED (S(E)={comp.score_s:.4f}){tel_log}: {reason}")

    return summary

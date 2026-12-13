"""Pluggable coding agent runner (Codex CLI, Claude Code, OpenCode, or custom)."""
from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from optimizer.hardware.schema import HardwareProfile


def build_agent_env(hardware: HardwareProfile | None, ccache_dir: Path | None = None) -> dict[str, str]:
    """Build subprocess environment with CUDA/profiler tools in PATH and writable CCACHE_DIR."""
    env = os.environ.copy()
    if hardware and hardware.toolchain.cuda_home:
        cuda_bin = str(Path(hardware.toolchain.cuda_home) / "bin")
        if cuda_bin not in env.get("PATH", "").split(os.pathsep):
            env["PATH"] = cuda_bin + os.pathsep + env.get("PATH", "")
    if ccache_dir is not None and "CCACHE_DIR" not in env:
        ccache_dir.mkdir(parents=True, exist_ok=True)
        env["CCACHE_DIR"] = str(ccache_dir)
    return env


@dataclass
class AgentInvocationResult:
    agent: str
    command: list[str]
    returncode: int
    stdout: str
    stderr: str
    prompt_path: str
    log_path: str | None = None
    dry_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _format_history(experiments: list[dict[str, Any]]) -> str:
    if not experiments:
        return "Nenhum experimento anterior registrado para este contexto."
    lines: list[str] = []
    for exp in experiments:
        score = f"S(E)={exp['score_s']:.4f}" if exp.get("score_s") is not None else "S(E)=n/a"
        lines.append(
            f"- [{exp['id']}] ({exp['status']}, {score}) Hipótese: {exp['hypothesis']} "
            f"| Mudança: {exp['proposed_change']} | Decisão: {exp.get('decision_reason') or 'pendente'}"
        )
    return "\n".join(lines)


def build_implementer_prompt(
    experiment: dict[str, Any],
    hardware: HardwareProfile,
    history: list[dict[str, Any]],
    template_path: Path | None = None,
    raw_profile_path: str | None = None,
    active_runtime_args: list[str] | None = None,
) -> str:
    """Render the implementation prompt with hardware, hypothesis, and FTS5 history."""
    default_tpl = Path(__file__).resolve().parents[3] / "prompts" / "implementer.md"
    tpl_file = template_path or default_tpl
    if tpl_file.exists():
        template = tpl_file.read_text(encoding="utf-8")
    else:
        template = (
            "Experiment {experiment_id} on {engine_name} ({worktree_path})\n"
            "Class: {optimization_class}\n"
            "Hypothesis: {hypothesis}\n"
            "Proposed change: {proposed_change}\n"
            "Scope: {scope}\n"
            "Hardware:\n{hardware_summary}\n"
            "History:\n{history_summary}\n"
        )

    primary = hardware.primary_gpu()
    hw_compact = {
        "fingerprint": hardware.fingerprint(),
        "os": hardware.os.distro or hardware.os.system,
        "cpu": {
            "model": hardware.cpu.model,
            "cores": f"{hardware.cpu.physical_cores}C/{hardware.cpu.logical_cores}T",
            "isa": hardware.cpu.isa,
            "ram_bw_gbps": hardware.cpu.memory_bandwidth_gbps,
        },
        "gpu": (
            {
                "name": primary.name,
                "vram_gib": primary.vram_gib,
                "compute_capability": primary.compute_capability,
                "sm_count": primary.sm_count,
                "vram_bw_gbps": primary.memory_bandwidth_gbps,
            }
            if primary
            else None
        ),
        "interconnect": {
            "pcie_h2d_gbps": hardware.interconnect.pcie_h2d_gbps,
            "pcie_d2h_gbps": hardware.interconnect.pcie_d2h_gbps,
            "transfer_latency_us": hardware.interconnect.transfer_latency_us,
        },
        "recommended_backend": hardware.recommended_backend(),
    }

    return template.format(
        experiment_id=experiment["id"],
        engine_name=experiment["engine_name"],
        worktree_path=experiment.get("worktree_path") or "",
        optimization_class=experiment.get("optimization_class", "A_equivalent"),
        hypothesis=experiment["hypothesis"],
        proposed_change=experiment["proposed_change"],
        scope=", ".join(experiment.get("scope") or []) or "não especificado",
        hardware_summary=json.dumps(hw_compact, indent=2),
        history_summary=_format_history(history),
        raw_profile_path=raw_profile_path or "nenhum trace disponível",
        active_runtime_args=" ".join(active_runtime_args) if active_runtime_args else "(default, no extra flags)",
    )


def build_agent_command(
    agent: str,
    worktree_path: Path,
    prompt: str,
    prompt_file: Path,
    custom_cmd: str | None = None,
    read_only: bool = False,
    reasoning_effort: str | None = None,
    web_search: bool = False,
    agent_gpu_access: bool = False,
) -> list[str]:
    """Construct the CLI command for a supported coding agent."""
    name = agent.lower()
    if name == "codex":
        if read_only:
            sandbox_mode = "read-only"
        elif agent_gpu_access:
            sandbox_mode = "danger-full-access"
        else:
            sandbox_mode = "workspace-write"
        cmd = ["codex"]
        if web_search:
            cmd.append("--search")
        cmd.extend(
            [
                "exec",
                "-c",
                'approval_policy="never"',
                "-c",
                "shell_environment_policy.inherit=all",
            ]
        )
        if reasoning_effort:
            cmd.extend(["-c", f'model_reasoning_effort="{reasoning_effort}"'])
        cmd.extend(
            [
                "--sandbox",
                sandbox_mode,
                "--ephemeral",
                "--skip-git-repo-check",
                "-C",
                str(worktree_path),
                prompt,
            ]
        )
        return cmd
    if name == "agy":
        cmd = [
            "agy",
            "--dangerously-skip-permissions",
            "--disable-slash-commands",
            "--output-format",
            "text",
        ]
        if custom_cmd:
            stripped = custom_cmd.strip()
            if stripped.startswith("-"):
                cmd.extend(shlex.split(stripped))
            else:
                cmd.extend(["--model", stripped])
        if reasoning_effort:
            cmd.extend(["--effort", reasoning_effort])
        cmd.extend(["--mode", "plan" if read_only else "auto"])
        cmd.extend(["-p", prompt])
        return cmd
    if name == "claude":
        return ["claude", "-p", prompt]
    if name == "opencode":
        return ["opencode", "run", prompt]
    if name == "custom":
        if not custom_cmd:
            raise ValueError("--cmd is required when --agent custom is selected")
        formatted = custom_cmd.format(
            worktree=str(worktree_path),
            prompt_file=str(prompt_file),
            prompt=prompt,
        )
        return shlex.split(formatted)
    raise ValueError(f"Unsupported agent '{agent}'. Choose from: codex, agy, claude, opencode, custom.")


def run_coding_agent(
    agent: str,
    worktree_path: Path,
    prompt: str,
    prompt_dir: Path,
    exp_id: str,
    custom_cmd: str | None = None,
    timeout: float = 1800.0,
    dry_run: bool = False,
    read_only: bool = False,
    reasoning_effort: str | None = None,
    env: dict[str, str] | None = None,
    web_search: bool = False,
    agent_gpu_access: bool = False,
) -> AgentInvocationResult:
    """Invoke a coding agent inside an isolated Git worktree."""
    prompt_dir.mkdir(parents=True, exist_ok=True)
    prompt_file = (prompt_dir / f"{exp_id}_prompt.md").resolve()
    prompt_file.write_text(prompt, encoding="utf-8")

    cmd = build_agent_command(
        agent=agent,
        worktree_path=worktree_path,
        prompt=prompt,
        prompt_file=prompt_file,
        custom_cmd=custom_cmd,
        read_only=read_only,
        reasoning_effort=reasoning_effort,
        web_search=web_search,
        agent_gpu_access=agent_gpu_access,
    )

    if dry_run:
        return AgentInvocationResult(
            agent=agent,
            command=cmd,
            returncode=0,
            stdout="",
            stderr="",
            prompt_path=str(prompt_file),
            dry_run=True,
        )

    binary = cmd[0]
    if not shutil.which(binary) and not Path(binary).exists():
        raise FileNotFoundError(
            f"Agent binary '{binary}' not found in PATH. Install it or use `--agent custom --cmd ...`."
        )

    proc = subprocess.run(
        cmd,
        cwd=str(worktree_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    log_file = (prompt_dir / f"{exp_id}_agent.log").resolve()
    log_file.write_text(
        f"COMMAND: {cmd[:-1]} <prompt:{prompt_file.name}>\n"
        f"EXIT_CODE: {proc.returncode}\n\n"
        f"=== STDOUT ===\n{proc.stdout}\n\n"
        f"=== STDERR ===\n{proc.stderr}\n",
        encoding="utf-8",
    )
    return AgentInvocationResult(
        agent=agent,
        command=cmd,
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
        prompt_path=str(prompt_file),
        log_path=str(log_file),
        dry_run=False,
    )

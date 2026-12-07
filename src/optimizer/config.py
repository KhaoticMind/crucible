"""Configuration loading utilities (TOML & JSON, zero external dependencies)."""
from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def load_structured_file(path: str | Path) -> dict[str, Any]:
    """Load a TOML or JSON config file into a dictionary."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Config file not found: {file_path}")

    suffix = file_path.suffix.lower()
    raw = file_path.read_bytes()

    if suffix == ".toml":
        return tomllib.loads(raw.decode("utf-8"))
    if suffix == ".json":
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in {file_path}")
        return data
    if suffix in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                f"YAML config requested ({file_path}) but PyYAML is not installed. "
                "Use .toml or .json configs, or install pyyaml."
            ) from exc
        data = yaml.safe_load(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Expected YAML mapping in {file_path}")
        return data

    raise ValueError(f"Unsupported config format '{suffix}' for {file_path}. Use .toml or .json.")


@dataclass
class WorkloadSpec:
    name: str
    prompt_tokens: int
    output_tokens: int
    weight: float = 1.0
    batch_size: int = 512
    ubatch_size: int = 512
    n_gpu_layers: int | None = None
    threads: int | None = None
    flash_attn: bool | None = None
    extra_args: list[str] = field(default_factory=list)


@dataclass
class WorkloadSuite:
    name: str
    workloads: list[WorkloadSpec]
    repetitions: int = 3
    warmup_runs: int = 1
    cooldown_seconds: float = 2.0

    @classmethod
    def from_file(cls, path: str | Path) -> "WorkloadSuite":
        data = load_structured_file(path)
        suite_cfg = data.get("suite", {})
        raw_workloads = data.get("workloads", [])
        if not raw_workloads:
            raise ValueError(f"No [[workloads]] defined in {path}")

        workloads = [
            WorkloadSpec(
                name=str(w["name"]),
                prompt_tokens=int(w["prompt_tokens"]),
                output_tokens=int(w["output_tokens"]),
                weight=float(w.get("weight", 1.0)),
                batch_size=int(w.get("batch_size", 512)),
                ubatch_size=int(w.get("ubatch_size", 512)),
                n_gpu_layers=w.get("n_gpu_layers"),
                threads=w.get("threads"),
                flash_attn=w.get("flash_attn"),
                extra_args=list(w.get("extra_args", [])),
            )
            for w in raw_workloads
        ]
        return cls(
            name=str(suite_cfg.get("name", Path(path).stem)),
            workloads=workloads,
            repetitions=int(suite_cfg.get("repetitions", 3)),
            warmup_runs=int(suite_cfg.get("warmup_runs", 1)),
            cooldown_seconds=float(suite_cfg.get("cooldown_seconds", 2.0)),
        )


@dataclass
class WorkspacePaths:
    root: Path
    workspace_dir: Path
    db_path: Path
    hardware_profile_path: Path
    artifacts_dir: Path
    worktrees_dir: Path
    profiles_dir: Path
    prompts_dir: Path

    @classmethod
    def from_root(cls, root: str | Path | None = None) -> "WorkspacePaths":
        base = Path(root).resolve() if root else Path.cwd().resolve()
        ws = base / "workspace"
        return cls(
            root=base,
            workspace_dir=ws,
            db_path=ws / "experiments.db",
            hardware_profile_path=ws / "hardware_profile.json",
            artifacts_dir=ws / "artifacts",
            worktrees_dir=ws / "worktrees",
            profiles_dir=ws / "profiles",
            prompts_dir=base / "prompts",
        )

    def ensure_dirs(self) -> None:
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.worktrees_dir.mkdir(parents=True, exist_ok=True)
        self.profiles_dir.mkdir(parents=True, exist_ok=True)

"""Generic declarative adapter (`custom`) for any user-defined or experimental engine.

Place a `custom_engine.toml` (or `.json`) in the engine repository root:

    [engine]
    supported_backends = ["cuda", "cpu"]
    supports_gguf = true
    build_cmd = "make -C {repo} OUT={build_dir} BACKEND={backend}"
    bench_cmd = "{build_dir}/bench --model {model} --p {prompt_tokens} --n {output_tokens}"

`bench_cmd` must print a JSON object (or list of objects) to stdout containing at least
`total_time_s` (and optionally `prefill_tps`, `decode_tps`).
"""
from __future__ import annotations

import json
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any

from optimizer.adapters.base import (
    BenchmarkSample,
    BuildArtifact,
    EngineCapabilities,
)
from optimizer.adapters.llama_cpp import _git_info
from optimizer.config import WorkloadSpec, load_structured_file
from optimizer.hardware.schema import HardwareProfile


def _load_custom_manifest(repo_path: Path) -> dict[str, Any]:
    for fname in ("custom_engine.toml", "custom_engine.json"):
        cand = repo_path / fname
        if cand.exists():
            data = load_structured_file(cand)
            return data.get("engine", data)
    raise FileNotFoundError(
        f"Custom engine manifest not found in {repo_path}. "
        "Create `custom_engine.toml` with `build_cmd` and `bench_cmd`."
    )


class CustomAdapter:
    """EngineAdapter driven by declarative `custom_engine.toml` commands."""

    engine_type = "custom"

    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            engine_type=self.engine_type,
            supported_backends=["cuda", "metal", "rocm", "vulkan", "cpu"],
            supports_gguf=True,
            supports_bench_json=True,
        )

    def build(
        self,
        engine_name: str,
        repo_path: Path,
        build_dir: Path,
        hardware: HardwareProfile,
        backend: str = "auto",
        extra_cmake_flags: list[str] | None = None,
    ) -> BuildArtifact:
        repo = Path(repo_path).resolve()
        out_dir = Path(build_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        resolved = hardware.recommended_backend() if backend == "auto" else backend.lower()
        manifest = _load_custom_manifest(repo)

        build_tpl = str(manifest.get("build_cmd", "")).strip()
        extra_str = " ".join(extra_cmake_flags or [])
        if build_tpl:
            rendered = build_tpl.format(
                repo=str(repo),
                build_dir=str(out_dir),
                backend=resolved,
                jobs=str(max(1, hardware.cpu.logical_cores)),
                extra_flags=extra_str,
            )
            proc = subprocess.run(
                shlex.split(rendered),
                cwd=str(repo),
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Custom build failed (exit {proc.returncode}):\n"
                    f"{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}"
                )

        git_commit, git_dirty = _git_info(repo) if (repo / ".git").exists() else (None, False)
        return BuildArtifact(
            engine_name=engine_name,
            engine_type=self.engine_type,
            repo_path=repo,
            build_dir=out_dir,
            backend=resolved,
            git_commit=git_commit,
            git_dirty=git_dirty,
            cmake_flags=list(extra_cmake_flags or []),
            binaries={"bench_cmd": str(manifest.get("bench_cmd", ""))},
        )

    def benchmark_workload(
        self,
        artifact: BuildArtifact,
        model_path: Path,
        workload: WorkloadSpec,
        hardware: HardwareProfile,
        repetitions: int = 3,
        warmup_runs: int = 1,
    ) -> list[BenchmarkSample]:
        bench_tpl = artifact.binaries.get("bench_cmd") or _load_custom_manifest(artifact.repo_path).get("bench_cmd", "")
        if not bench_tpl:
            raise ValueError("`bench_cmd` is required in custom_engine.toml")

        threads = workload.threads or hardware.cpu.physical_cores or hardware.cpu.logical_cores

        def _run_once() -> BenchmarkSample:
            rendered = str(bench_tpl).format(
                repo=str(artifact.repo_path),
                build_dir=str(artifact.build_dir),
                backend=artifact.backend,
                model=str(model_path),
                prompt_tokens=workload.prompt_tokens,
                output_tokens=workload.output_tokens,
                batch_size=workload.batch_size,
                threads=threads,
                extra_args=" ".join(workload.extra_args),
            )
            t0 = time.perf_counter()
            proc = subprocess.run(
                shlex.split(rendered),
                cwd=str(artifact.repo_path),
                capture_output=True,
                text=True,
                check=False,
            )
            elapsed = time.perf_counter() - t0
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Custom bench_cmd failed for '{workload.name}' (exit {proc.returncode}): {proc.stderr[-1000:]}"
                )
            text = proc.stdout.strip()
            start, end = text.find("{"), text.rfind("}")
            if start != -1 and end > start:
                data: dict[str, Any] = json.loads(text[start : end + 1])
                pp = float(data["prefill_tps"]) if data.get("prefill_tps") is not None else None
                tg = float(data["decode_tps"]) if data.get("decode_tps") is not None else None
                tot = float(data.get("total_time_s", elapsed))
                return BenchmarkSample(
                    prefill_tps=round(pp, 4) if pp is not None else None,
                    decode_tps=round(tg, 4) if tg is not None else None,
                    total_time_s=round(tot, 6),
                    raw=data,
                )
            return BenchmarkSample(total_time_s=round(elapsed, 6), raw={"stdout": text[:400]})

        for _ in range(warmup_runs):
            _run_once()
        return [_run_once() for _ in range(repetitions)]

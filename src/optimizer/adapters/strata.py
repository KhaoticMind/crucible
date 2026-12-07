"""Adapter for Strata (MoE-specialized LLM inference engine, Rust/Cargo or CMake)."""
from __future__ import annotations

import json
import os
import platform
import shutil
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
from optimizer.config import WorkloadSpec
from optimizer.hardware.schema import HardwareProfile


def _find_strata_binary(search_dirs: list[Path], names: tuple[str, ...]) -> dict[str, str]:
    suffix = ".exe" if platform.system() == "Windows" else ""
    found: dict[str, str] = {}
    for name in names:
        exe = f"{name}{suffix}"
        for d in search_dirs:
            cand = d / exe
            if cand.exists() and cand.is_file():
                found[name] = str(cand.resolve())
                break
    return found


class StrataAdapter:
    """EngineAdapter implementation for Strata."""

    engine_type = "strata"

    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            engine_type=self.engine_type,
            supported_backends=["cuda", "metal", "vulkan", "cpu"],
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

        env = os.environ.copy()
        if resolved == "cuda" and hardware.toolchain.cuda_home:
            cuda_bin = str(Path(hardware.toolchain.cuda_home) / "bin")
            env["PATH"] = cuda_bin + os.pathsep + env.get("PATH", "")

        build_flags: list[str] = list(extra_cmake_flags or [])

        if (repo / "Cargo.toml").exists():
            cargo = shutil.which("cargo")
            if not cargo:
                raise FileNotFoundError("Cargo (Rust toolchain) not found in PATH for Strata build.")
            env["CARGO_TARGET_DIR"] = str(out_dir)
            cmd = [cargo, "build", "--release"]
            if resolved in {"cuda", "metal", "vulkan"}:
                cmd.extend(["--features", resolved])
                build_flags.extend(["--features", resolved])
            if extra_cmake_flags:
                cmd.extend(extra_cmake_flags)
            proc = subprocess.run(cmd, cwd=str(repo), env=env, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Cargo build failed (exit {proc.returncode}):\n"
                    f"{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}"
                )
            search_dirs = [out_dir / "release", out_dir]
        elif (repo / "CMakeLists.txt").exists():
            cfg = ["cmake", "-S", str(repo), "-B", str(out_dir), "-DCMAKE_BUILD_TYPE=Release", *build_flags]
            if "ninja" in hardware.toolchain.build_tools:
                cfg.extend(["-G", "Ninja"])
            p1 = subprocess.run(cfg, env=env, capture_output=True, text=True, check=False)
            if p1.returncode != 0:
                raise RuntimeError(f"CMake configure failed (exit {p1.returncode}): {p1.stderr[-1500:]}")
            p2 = subprocess.run(
                ["cmake", "--build", str(out_dir), "--config", "Release", "-j", str(max(1, hardware.cpu.logical_cores))],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if p2.returncode != 0:
                raise RuntimeError(f"CMake build failed (exit {p2.returncode}): {p2.stderr[-1500:]}")
            search_dirs = [out_dir / "bin", out_dir / "Release", out_dir]
        else:
            raise FileNotFoundError(f"Neither Cargo.toml nor CMakeLists.txt found in {repo}")

        binaries = _find_strata_binary(
            search_dirs, ("strata-bench", "strata-server", "strata", "strata-cli")
        )
        if not binaries:
            raise FileNotFoundError(f"Built Strata but no known binary found in {out_dir}")

        git_commit, git_dirty = _git_info(repo)
        return BuildArtifact(
            engine_name=engine_name,
            engine_type=self.engine_type,
            repo_path=repo,
            build_dir=out_dir,
            backend=resolved,
            git_commit=git_commit,
            git_dirty=git_dirty,
            cmake_flags=build_flags,
            binaries=binaries,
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
        bench_bin = artifact.binaries.get("strata-bench") or artifact.binaries.get("strata")
        if not bench_bin or not Path(bench_bin).exists():
            raise FileNotFoundError(f"Strata benchmark binary not found: {bench_bin}")
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        def _run_once() -> BenchmarkSample:
            cmd = [
                bench_bin,
                "--model",
                str(model_path),
                "--prompt-tokens",
                str(workload.prompt_tokens),
                "--output-tokens",
                str(workload.output_tokens),
                "--json",
                *workload.extra_args,
            ]
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            elapsed = time.perf_counter() - t0
            if proc.returncode != 0:
                raise RuntimeError(
                    f"strata benchmark failed for '{workload.name}' (exit {proc.returncode}): {proc.stderr[-1000:]}"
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

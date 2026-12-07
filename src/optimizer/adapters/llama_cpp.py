"""Adapter for llama.cpp (and compatible forks such as ik_llama.cpp)."""
from __future__ import annotations

import json
import os
import platform
import subprocess
from pathlib import Path
from typing import Any

from optimizer.adapters.base import (
    BenchmarkSample,
    BuildArtifact,
    EngineCapabilities,
)
from optimizer.config import WorkloadSpec
from optimizer.hardware.schema import HardwareProfile


def _git_info(repo_path: Path) -> tuple[str | None, bool]:
    try:
        commit = subprocess.run(
            ["git", "-C", str(repo_path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        sha = commit.stdout.strip() if commit.returncode == 0 else None
        status = subprocess.run(
            ["git", "-C", str(repo_path), "status", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        dirty = bool(status.stdout.strip()) if status.returncode == 0 else False
        return sha, dirty
    except (OSError, subprocess.TimeoutExpired):
        return None, False


def _find_binary(build_dir: Path, name: str) -> Path | None:
    exe = f"{name}.exe" if platform.system() == "Windows" else name
    candidates = [
        build_dir / "bin" / exe,
        build_dir / "bin" / "Release" / exe,
        build_dir / "Release" / exe,
        build_dir / exe,
    ]
    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand
    return None


def select_cmake_flags(
    hardware: HardwareProfile,
    backend: str = "auto",
    build_type: str = "Release",
    use_ccache: bool = True,
    extra_flags: list[str] | None = None,
) -> tuple[str, list[str]]:
    """Compute portable, hardware-aware CMake flags for llama.cpp."""
    resolved = hardware.recommended_backend() if backend == "auto" else backend.lower()
    flags: list[str] = [
        f"-DCMAKE_BUILD_TYPE={build_type}",
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=ON",
    ]

    if use_ccache and "ccache" in hardware.toolchain.build_tools:
        flags.append("-DCMAKE_C_COMPILER_LAUNCHER=ccache")
        flags.append("-DCMAKE_CXX_COMPILER_LAUNCHER=ccache")

    if resolved == "cuda":
        flags.append("-DGGML_CUDA=ON")
        if hardware.toolchain.nvcc_path:
            flags.append(f"-DCMAKE_CUDA_COMPILER={hardware.toolchain.nvcc_path}")
        primary = hardware.primary_gpu()
        if primary and primary.compute_capability:
            cc = primary.compute_capability.replace(".", "")
            if cc.isdigit():
                flags.append(f"-DCMAKE_CUDA_ARCHITECTURES={cc}")
    elif resolved == "metal":
        flags.append("-DGGML_METAL=ON")
    elif resolved == "rocm":
        flags.append("-DGGML_HIP=ON")
        primary = hardware.primary_gpu()
        if primary and primary.compute_capability:
            flags.append(f"-DAMDGPU_TARGETS={primary.compute_capability}")
    elif resolved == "vulkan":
        flags.append("-DGGML_VULKAN=ON")
    elif resolved == "cpu":
        flags.append("-DGGML_CUDA=OFF")
        flags.append("-DGGML_METAL=OFF")
        flags.append("-DGGML_VULKAN=OFF")
    else:
        raise ValueError(f"Unsupported backend '{resolved}' for llama.cpp")

    if extra_flags:
        flags.extend(extra_flags)

    return resolved, flags


def parse_llama_bench_json(
    stdout: str,
    prompt_tokens: int,
    output_tokens: int,
) -> list[BenchmarkSample]:
    """Parse `llama-bench -o json` output into paired BenchmarkSample objects."""
    text = stdout.strip()
    if not text:
        return []
    # llama-bench may print logs before the JSON array; locate the JSON array safely.
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"Could not locate JSON array in llama-bench output: {text[:200]}")

    rows: list[dict[str, Any]] = json.loads(text[start : end + 1])

    pp_samples: list[tuple[float, dict[str, Any]]] = []
    tg_samples: list[tuple[float, dict[str, Any]]] = []

    for row in rows:
        n_prompt = int(row.get("n_prompt", 0))
        n_gen = int(row.get("n_gen", 0))
        raw_samples = row.get("samples_ts")
        if isinstance(raw_samples, list) and raw_samples:
            tps_list = [float(x) for x in raw_samples]
        elif "avg_ts" in row:
            tps_list = [float(row["avg_ts"])]
        else:
            continue

        if n_prompt > 0 and n_gen == 0:
            for val in tps_list:
                pp_samples.append((val, row))
        elif n_gen > 0 and n_prompt == 0:
            for val in tps_list:
                tg_samples.append((val, row))
        else:
            # Combined row fallback
            for val in tps_list:
                tg_samples.append((val, row))

    count = max(len(pp_samples), len(tg_samples))
    samples: list[BenchmarkSample] = []
    for i in range(count):
        pp_tps = pp_samples[i][0] if i < len(pp_samples) else None
        tg_tps = tg_samples[i][0] if i < len(tg_samples) else None

        pp_time = (prompt_tokens / pp_tps) if (pp_tps and pp_tps > 0 and prompt_tokens > 0) else 0.0
        tg_time = (output_tokens / tg_tps) if (tg_tps and tg_tps > 0 and output_tokens > 0) else 0.0
        total_time = (pp_time + tg_time) if (pp_tps or tg_tps) else None

        samples.append(
            BenchmarkSample(
                prefill_tps=round(pp_tps, 4) if pp_tps is not None else None,
                decode_tps=round(tg_tps, 4) if tg_tps is not None else None,
                prefill_time_s=round(pp_time, 6) if pp_tps is not None else None,
                decode_time_s=round(tg_time, 6) if tg_tps is not None else None,
                total_time_s=round(total_time, 6) if total_time is not None else None,
                raw={
                    "pp": pp_samples[i][1] if i < len(pp_samples) else None,
                    "tg": tg_samples[i][1] if i < len(tg_samples) else None,
                },
            )
        )
    return samples


class LlamaCppAdapter:
    """EngineAdapter implementation for llama.cpp."""

    engine_type = "llama_cpp"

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
        if not (repo / "CMakeLists.txt").exists():
            raise FileNotFoundError(f"CMakeLists.txt not found in {repo}")

        out_dir = Path(build_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        resolved_backend, cmake_flags = select_cmake_flags(
            hardware=hardware,
            backend=backend,
            extra_flags=extra_cmake_flags,
        )

        configure_cmd = ["cmake", "-S", str(repo), "-B", str(out_dir)]
        if "ninja" in hardware.toolchain.build_tools:
            configure_cmd.extend(["-G", "Ninja"])
        configure_cmd.extend(cmake_flags)

        env = os.environ.copy()
        if "ccache" in hardware.toolchain.build_tools and "CCACHE_DIR" not in env:
            ccache_dir = out_dir.parent / ".ccache"
            ccache_dir.mkdir(parents=True, exist_ok=True)
            env["CCACHE_DIR"] = str(ccache_dir)
        if resolved_backend == "cuda" and hardware.toolchain.cuda_home:
            cuda_bin = str(Path(hardware.toolchain.cuda_home) / "bin")
            env["PATH"] = cuda_bin + os.pathsep + env.get("PATH", "")

        cfg_proc = subprocess.run(configure_cmd, env=env, capture_output=True, text=True, check=False)
        if cfg_proc.returncode != 0:
            raise RuntimeError(
                f"CMake configure failed (exit {cfg_proc.returncode}):\n"
                f"{cfg_proc.stdout[-1500:]}\n{cfg_proc.stderr[-1500:]}"
            )

        jobs = str(max(1, hardware.cpu.logical_cores))
        build_cmd = [
            "cmake",
            "--build",
            str(out_dir),
            "--config",
            "Release",
            "--target",
            "llama-bench",
            "llama-cli",
            "llama-server",
            "llama-perplexity",
            "-j",
            jobs,
        ]
        bld_proc = subprocess.run(build_cmd, env=env, capture_output=True, text=True, check=False)
        if bld_proc.returncode != 0:
            raise RuntimeError(
                f"CMake build failed (exit {bld_proc.returncode}):\n"
                f"{bld_proc.stdout[-1500:]}\n{bld_proc.stderr[-1500:]}"
            )

        binaries: dict[str, str] = {}
        for bin_name in ("llama-bench", "llama-cli", "llama-server", "llama-perplexity"):
            found = _find_binary(out_dir, bin_name)
            if found:
                binaries[bin_name] = str(found)

        if "llama-bench" not in binaries:
            raise FileNotFoundError(f"Built successfully but 'llama-bench' binary not found in {out_dir}")

        git_commit, git_dirty = _git_info(repo)
        return BuildArtifact(
            engine_name=engine_name,
            engine_type=self.engine_type,
            repo_path=repo,
            build_dir=out_dir,
            backend=resolved_backend,
            git_commit=git_commit,
            git_dirty=git_dirty,
            cmake_flags=cmake_flags,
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
        bench_bin = artifact.binaries.get("llama-bench")
        if not bench_bin or not Path(bench_bin).exists():
            raise FileNotFoundError(f"llama-bench binary not found: {bench_bin}")
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        def _build_cmd(reps: int) -> list[str]:
            cmd = [
                bench_bin,
                "-m",
                str(model_path),
                "-p",
                str(workload.prompt_tokens),
                "-n",
                str(workload.output_tokens),
                "-b",
                str(workload.batch_size),
                "-ub",
                str(workload.ubatch_size),
                "-r",
                str(reps),
                "-o",
                "json",
            ]
            if workload.n_gpu_layers is not None:
                cmd.extend(["-ngl", str(workload.n_gpu_layers)])
            elif artifact.backend != "cpu":
                cmd.extend(["-ngl", "99"])
            else:
                cmd.extend(["-ngl", "0"])

            threads = workload.threads or hardware.cpu.physical_cores or hardware.cpu.logical_cores
            cmd.extend(["-t", str(threads)])

            if workload.flash_attn is not None:
                cmd.extend(["-fa", "1" if workload.flash_attn else "0"])
            if workload.extra_args:
                cmd.extend(workload.extra_args)
            return cmd

        if warmup_runs > 0:
            subprocess.run(
                _build_cmd(warmup_runs),
                capture_output=True,
                text=True,
                check=False,
            )

        proc = subprocess.run(
            _build_cmd(repetitions),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"llama-bench failed for workload '{workload.name}' (exit {proc.returncode}):\n"
                f"{proc.stderr[-1500:]}"
            )

        return parse_llama_bench_json(
            proc.stdout,
            prompt_tokens=workload.prompt_tokens,
            output_tokens=workload.output_tokens,
        )

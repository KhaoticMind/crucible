"""Adapter for Strata (MoE-specialized LLM inference engine: strata-q4-lite, strata CMake, or Cargo)."""
from __future__ import annotations

import json
import os
import platform
import re
import shutil
import subprocess
import tempfile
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

_Q4_PROMPT_RE = re.compile(
    r"prompt\s+(\d+)\s+\((\d+)\s+tokens\):\s*prefill\s+([0-9.]+)\s*s;\s*"
    r"(?:plain|spec)\s+decode\s+(\d+)\s+tokens\s+([0-9.]+)\s*s\s*\(([0-9.]+)\s*tok/s\)",
    re.IGNORECASE,
)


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


def _cuda_arch_number(hardware: HardwareProfile) -> str | None:
    """Derive SM architecture digits (e.g. '86') from HardwareProfile without hardcoding."""
    for g in hardware.gpus:
        if g.vendor == "nvidia" and g.compute_capability:
            digits = g.compute_capability.replace(".", "").strip()
            if digits.isdigit():
                return digits
    return None


def _auto_find_ple_gguf(model_path: Path) -> Path | None:
    """Locate a companion PLE GGUF next to a .strata model if present."""
    parent = model_path.parent
    if not parent.is_dir():
        return None
    for pat in ("*PLE*.gguf", "*ple*.gguf", "*-00002-of-00002.gguf"):
        matches = sorted(parent.glob(pat))
        if matches:
            return matches[0]
    return None


def _has_flag(args: list[str], *names: str) -> bool:
    name_set = set(names)
    for tok in args:
        if tok in name_set or any(tok.startswith(f"{n}=") for n in names):
            return True
    return False


def _deterministic_token_line(n_tokens: int, seed_offset: int = 0) -> str:
    """Generate a deterministic CSV of safe non-special token IDs of exact length n_tokens."""
    # Avoid low special token IDs (< 100) and high special/EOS IDs; stay inside common ASCII/word vocab
    ids = [str(100 + ((i * 73 + seed_offset * 131) % 3000)) for i in range(max(1, n_tokens))]
    return ",".join(ids)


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
        ccache_dir = out_dir.parent / ".ccache"
        ccache_dir.mkdir(parents=True, exist_ok=True)
        env.setdefault("CCACHE_DIR", str(ccache_dir))

        nvcc_path: str | None = None
        if resolved == "cuda" and hardware.toolchain.cuda_home:
            cuda_bin = Path(hardware.toolchain.cuda_home) / "bin"
            env["PATH"] = str(cuda_bin) + os.pathsep + env.get("PATH", "")
            cand_nvcc = cuda_bin / ("nvcc.exe" if platform.system() == "Windows" else "nvcc")
            if cand_nvcc.exists():
                nvcc_path = str(cand_nvcc)

        raw_flags = list(extra_cmake_flags or [])
        force_main_strata = any(f.startswith("-DSTRATA_TARGET=strata") for f in raw_flags)
        build_flags = [f for f in raw_flags if not f.startswith("-DSTRATA_TARGET=")]

        q4lite_cmake = repo / "engine" / "src" / "q4lite" / "CMakeLists.txt"
        engine_cmake = repo / "engine" / "CMakeLists.txt"

        if q4lite_cmake.exists() and not force_main_strata:
            src_dir = q4lite_cmake.parent
            cfg = [
                "cmake",
                "-S",
                str(src_dir),
                "-B",
                str(out_dir),
                "-DCMAKE_BUILD_TYPE=Release",
            ]
            if "ninja" in hardware.toolchain.build_tools:
                cfg.extend(["-G", "Ninja"])
            if resolved == "cuda":
                arch = _cuda_arch_number(hardware)
                if arch and not any("Q4LITE_CUDA_ARCH" in f for f in build_flags):
                    build_flags.append(f"-DQ4LITE_CUDA_ARCH={arch}")
                if nvcc_path and not any("CMAKE_CUDA_COMPILER" in f for f in build_flags):
                    build_flags.append(f"-DCMAKE_CUDA_COMPILER={nvcc_path}")
            cfg.extend(build_flags)

            p1 = subprocess.run(cfg, env=env, capture_output=True, text=True, check=False)
            if p1.returncode != 0:
                raise RuntimeError(
                    f"CMake configure (strata-q4-lite) failed (exit {p1.returncode}):\n"
                    f"{p1.stdout[-1500:]}\n{p1.stderr[-1500:]}"
                )
            p2 = subprocess.run(
                [
                    "cmake",
                    "--build",
                    str(out_dir),
                    "--config",
                    "Release",
                    "--target",
                    "strata-q4-lite",
                    "-j",
                    str(max(1, hardware.cpu.logical_cores)),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if p2.returncode != 0:
                raise RuntimeError(
                    f"CMake build (strata-q4-lite) failed (exit {p2.returncode}):\n"
                    f"{p2.stdout[-1500:]}\n{p2.stderr[-1500:]}"
                )
            search_dirs = [out_dir, out_dir / "bin", out_dir / "Release"]
        elif engine_cmake.exists():
            src_dir = engine_cmake.parent
            cfg = [
                "cmake",
                "-S",
                str(src_dir),
                "-B",
                str(out_dir),
                "-DCMAKE_BUILD_TYPE=Release",
                "-DSTRATA_BUILD_TESTS=OFF",
            ]
            if "ninja" in hardware.toolchain.build_tools:
                cfg.extend(["-G", "Ninja"])
            if resolved == "cuda":
                if not any("STRATA_ENABLE_CUDA" in f for f in build_flags):
                    build_flags.append("-DSTRATA_ENABLE_CUDA=ON")
                if not any("STRATA_NATIVE_EXPERTS" in f for f in build_flags):
                    build_flags.append("-DSTRATA_NATIVE_EXPERTS=ON")
                if not any("STRATA_Q6K_EXPERTS" in f for f in build_flags):
                    build_flags.append("-DSTRATA_Q6K_EXPERTS=ON")
                arch = _cuda_arch_number(hardware)
                if arch and not any("CMAKE_CUDA_ARCHITECTURES" in f for f in build_flags):
                    build_flags.append(f"-DCMAKE_CUDA_ARCHITECTURES={arch}")
                if nvcc_path and not any("CMAKE_CUDA_COMPILER" in f for f in build_flags):
                    build_flags.append(f"-DCMAKE_CUDA_COMPILER={nvcc_path}")
            cfg.extend(build_flags)

            p1 = subprocess.run(cfg, env=env, capture_output=True, text=True, check=False)
            if p1.returncode != 0:
                raise RuntimeError(
                    f"CMake configure (strata) failed (exit {p1.returncode}):\n"
                    f"{p1.stdout[-1500:]}\n{p1.stderr[-1500:]}"
                )
            p2 = subprocess.run(
                [
                    "cmake",
                    "--build",
                    str(out_dir),
                    "--config",
                    "Release",
                    "--target",
                    "strata",
                    "-j",
                    str(max(1, hardware.cpu.logical_cores)),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if p2.returncode != 0:
                raise RuntimeError(
                    f"CMake build (strata) failed (exit {p2.returncode}):\n"
                    f"{p2.stdout[-1500:]}\n{p2.stderr[-1500:]}"
                )
            search_dirs = [out_dir, out_dir / "bin", out_dir / "Release"]
        elif (repo / "Cargo.toml").exists():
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
            raise FileNotFoundError(
                f"Neither engine/src/q4lite/CMakeLists.txt, engine/CMakeLists.txt, Cargo.toml nor CMakeLists.txt found in {repo}"
            )

        binaries = _find_strata_binary(
            search_dirs,
            ("strata-q4-lite", "strata-bench", "strata-server", "strata", "strata-cli"),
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

    def _benchmark_q4_lite(
        self,
        bench_bin: str,
        model_path: Path,
        workload: WorkloadSpec,
        hardware: HardwareProfile,
        repetitions: int,
        warmup_runs: int,
    ) -> list[BenchmarkSample]:
        total_runs = max(1, warmup_runs + repetitions)
        extra = list(workload.extra_args)

        cmd: list[str] = [bench_bin, "--model", str(model_path)]
        if not _has_flag(extra, "--ple-gguf"):
            ple = _auto_find_ple_gguf(model_path)
            if ple is not None:
                cmd.extend(["--ple-gguf", str(ple)])

        if not _has_flag(extra, "--max-ctx", "--max-context"):
            needed_ctx = max(8192, workload.prompt_tokens + workload.output_tokens + 256)
            cmd.extend(["--max-ctx", str(needed_ctx)])

        if not _has_flag(extra, "--usage-profile"):
            cmd.extend(["--usage-profile", "off"])

        env = os.environ.copy()
        if hardware.toolchain.cuda_home:
            cuda_lib = str(Path(hardware.toolchain.cuda_home) / "lib64")
            env["LD_LIBRARY_PATH"] = cuda_lib + os.pathsep + env.get("LD_LIBRARY_PATH", "")

        with tempfile.NamedTemporaryFile(mode="w", suffix=".prompts.txt", delete=False, encoding="utf-8") as tf:
            prompts_file = Path(tf.name)
            for idx in range(total_runs):
                tf.write(_deterministic_token_line(workload.prompt_tokens, seed_offset=idx) + "\n")

        try:
            cmd.extend(
                [
                    "--prompts",
                    str(prompts_file),
                    "--gen",
                    str(workload.output_tokens),
                    *extra,
                ]
            )
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
            elapsed = time.perf_counter() - t0
            if proc.returncode != 0:
                raise RuntimeError(
                    f"strata-q4-lite benchmark failed for '{workload.name}' (exit {proc.returncode}):\n"
                    f"STDERR: {proc.stderr[-1200:]}\nSTDOUT: {proc.stdout[-800:]}"
                )

            combined = proc.stdout + "\n" + proc.stderr
            parsed_all: list[BenchmarkSample] = []
            for m in _Q4_PROMPT_RE.finditer(combined):
                p_tok = int(m.group(2))
                pf_s = float(m.group(3))
                gen_tok = int(m.group(4))
                dg_s = float(m.group(5))
                tg_tps = float(m.group(6))
                pp_tps = (p_tok / pf_s) if pf_s > 0 else None
                parsed_all.append(
                    BenchmarkSample(
                        prefill_tps=round(pp_tps, 4) if pp_tps is not None else None,
                        decode_tps=round(tg_tps, 4),
                        total_time_s=round(pf_s + dg_s, 6),
                        raw={
                            "prompt_tokens": p_tok,
                            "prefill_s": pf_s,
                            "ttft_ms": round(pf_s * 1000.0, 2),
                            "gen_tokens": gen_tok,
                            "decode_s": dg_s,
                            "decode_tps": tg_tps,
                            "wall_s": round(elapsed, 4),
                        },
                    )
                )

            if len(parsed_all) < repetitions:
                raise RuntimeError(
                    f"strata-q4-lite produced {len(parsed_all)} parsed prompt results "
                    f"(expected >= {repetitions}). Output tail:\n{combined[-1200:]}"
                )
            # Drop warmup runs from the front
            return parsed_all[-repetitions:]
        finally:
            try:
                prompts_file.unlink(missing_ok=True)
            except OSError:
                pass

    def benchmark_workload(
        self,
        artifact: BuildArtifact,
        model_path: Path,
        workload: WorkloadSpec,
        hardware: HardwareProfile,
        repetitions: int = 3,
        warmup_runs: int = 1,
    ) -> list[BenchmarkSample]:
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        q4_bin = artifact.binaries.get("strata-q4-lite")
        if q4_bin and Path(q4_bin).exists() and (
            model_path.suffix == ".strata" or "strata-bench" not in artifact.binaries
        ):
            return self._benchmark_q4_lite(
                bench_bin=q4_bin,
                model_path=model_path,
                workload=workload,
                hardware=hardware,
                repetitions=repetitions,
                warmup_runs=warmup_runs,
            )

        bench_bin = artifact.binaries.get("strata-bench") or artifact.binaries.get("strata")
        if not bench_bin or not Path(bench_bin).exists():
            raise FileNotFoundError(f"Strata benchmark binary not found: {bench_bin}")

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

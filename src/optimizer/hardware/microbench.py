"""Portable hardware microbenchmarks (CPU RAM bandwidth + CUDA VRAM/PCIe)."""
from __future__ import annotations

import json
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

from optimizer.hardware.schema import HardwareProfile


def _default_microbench_dir() -> Path:
    # Repo root / benchmarks / micro
    return Path(__file__).resolve().parents[3] / "benchmarks" / "micro"


def _find_cxx_compiler(profile: HardwareProfile) -> str | None:
    for name in ("g++", "clang++"):
        if name in profile.toolchain.compilers:
            found = shutil.which(name)
            if found:
                return found
    return shutil.which("g++") or shutil.which("clang++")


def measure_cpu_memory_bandwidth(
    profile: HardwareProfile,
    source_path: Path,
    timeout: float = 60.0,
) -> float | None:
    """Compile and run the portable C++ STREAM Triad microbenchmark."""
    cxx = _find_cxx_compiler(profile)
    if not cxx or not source_path.exists():
        return None

    with tempfile.TemporaryDirectory(prefix="opt_cpu_mb_") as tmpdir:
        exe = Path(tmpdir) / ("cpu_mem_bw.exe" if platform.system() == "Windows" else "cpu_mem_bw")
        cmd = [cxx, "-O3", "-std=c++17", "-pthread", str(source_path), "-o", str(exe)]
        build = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        if build.returncode != 0:
            return None

        threads = str(profile.cpu.physical_cores or profile.cpu.logical_cores)
        run = subprocess.run(
            [str(exe), threads],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if run.returncode != 0:
            return None
        try:
            payload = json.loads(run.stdout.strip())
            bw = payload.get("memory_bandwidth_gbps")
            return round(float(bw), 2) if bw is not None else None
        except (json.JSONDecodeError, ValueError, TypeError):
            return None


def measure_cuda_hardware(
    profile: HardwareProfile,
    source_path: Path,
    timeout: float = 90.0,
) -> dict[str, float | int] | None:
    """Compile and run the portable CUDA VRAM & PCIe microbenchmark."""
    nvcc = profile.toolchain.nvcc_path
    if not nvcc or not source_path.exists() or not profile.gpus:
        return None
    primary = profile.primary_gpu()
    if not primary or primary.vendor != "nvidia":
        return None

    with tempfile.TemporaryDirectory(prefix="opt_cuda_mb_") as tmpdir:
        exe = Path(tmpdir) / ("cuda_mem_bw.exe" if platform.system() == "Windows" else "cuda_mem_bw")
        arch_flags: list[str] = []
        if primary.compute_capability:
            cc = primary.compute_capability.replace(".", "")
            if cc.isdigit():
                arch_flags = [f"-arch=sm_{cc}"]

        cmd = [nvcc, "-O3", *arch_flags, str(source_path), "-o", str(exe)]
        build = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        if build.returncode != 0:
            return None

        run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=timeout, check=False)
        if run.returncode != 0:
            return None
        try:
            return json.loads(run.stdout.strip())
        except json.JSONDecodeError:
            return None


def run_hardware_microbenchmarks(
    profile: HardwareProfile,
    microbench_dir: Path | None = None,
) -> HardwareProfile:
    """Run all applicable microbenchmarks and populate measured fields in place."""
    base_dir = microbench_dir or _default_microbench_dir()

    cpu_bw = measure_cpu_memory_bandwidth(profile, base_dir / "cpu_mem_bw.cpp")
    if cpu_bw is not None:
        profile.cpu.memory_bandwidth_gbps = cpu_bw

    cuda_metrics = measure_cuda_hardware(profile, base_dir / "cuda_mem_bw.cu")
    if cuda_metrics:
        primary = profile.primary_gpu()
        if primary:
            if "vram_bandwidth_gbps" in cuda_metrics:
                primary.memory_bandwidth_gbps = round(float(cuda_metrics["vram_bandwidth_gbps"]), 2)
            if "sm_count" in cuda_metrics:
                primary.sm_count = int(cuda_metrics["sm_count"])
            if "shared_mem_per_block_kb" in cuda_metrics:
                primary.shared_mem_per_block_kb = int(cuda_metrics["shared_mem_per_block_kb"])
        if "pcie_h2d_gbps" in cuda_metrics:
            profile.interconnect.pcie_h2d_gbps = round(float(cuda_metrics["pcie_h2d_gbps"]), 2)
        if "pcie_d2h_gbps" in cuda_metrics:
            profile.interconnect.pcie_d2h_gbps = round(float(cuda_metrics["pcie_d2h_gbps"]), 2)
        if "transfer_latency_us" in cuda_metrics:
            profile.interconnect.transfer_latency_us = round(float(cuda_metrics["transfer_latency_us"]), 2)

    profile.measurements_run = True
    return profile

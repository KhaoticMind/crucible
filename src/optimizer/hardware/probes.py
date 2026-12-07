"""Cross-platform hardware and toolchain probes (Linux, macOS, Windows)."""
from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import shutil
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from optimizer.hardware.schema import (
    CPUInfo,
    GPUInfo,
    HardwareProfile,
    InterconnectInfo,
    MemoryInfo,
    OSInfo,
    ToolchainInfo,
)

RELEVANT_ISA_FLAGS = {
    # x86_64
    "sse4_1",
    "sse4_2",
    "avx",
    "avx2",
    "fma",
    "f16c",
    "avx_vnni",
    "avx512f",
    "avx512bw",
    "avx512vl",
    "avx512_vnni",
    "avx512_bf16",
    "amx_bf16",
    "amx_int8",
    # ARM / Apple Silicon
    "asimd",
    "neon",
    "fp16",
    "fphp",
    "asimdhp",
    "asimddp",
    "dotprod",
    "i8mm",
    "bf16",
    "sve",
    "sve2",
    "sme",
    "sme2",
}


def _run_cmd(cmd: list[str], timeout: float = 10.0) -> str | None:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
        return None
    except (OSError, subprocess.TimeoutExpired):
        return None


def _parse_size_to_kb(value: str | None) -> int | None:
    if not value:
        return None
    text = value.strip()
    match = re.match(r"^([\d.]+)\s*(KiB|MiB|GiB|KB|MB|GB|K|M|G|B)?", text, re.IGNORECASE)
    if not match:
        return None
    num = float(match.group(1))
    unit = (match.group(2) or "B").lower()
    if unit in {"b"}:
        return int(num / 1024)
    if unit in {"k", "kb", "kib"}:
        return int(round(num))
    if unit in {"m", "mb", "mib"}:
        return int(round(num * 1024))
    if unit in {"g", "gb", "gib"}:
        return int(round(num * 1024 * 1024))
    return None


def probe_os() -> OSInfo:
    system = platform.system()
    release = platform.release()
    version = platform.version()
    machine = platform.machine()
    is_wsl = False
    distro: str | None = None
    hugepages_kb: int | None = None
    numa_nodes: int | None = None

    if system == "Linux":
        proc_version = Path("/proc/version")
        if proc_version.exists():
            txt = proc_version.read_text(errors="ignore").lower()
            is_wsl = "microsoft" in txt or "wsl" in txt

        os_release = Path("/etc/os-release")
        if os_release.exists():
            for line in os_release.read_text(errors="ignore").splitlines():
                if line.startswith("PRETTY_NAME="):
                    distro = line.split("=", 1)[1].strip().strip('"')
                    break

        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            for line in meminfo.read_text(errors="ignore").splitlines():
                if line.startswith("Hugepagesize:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        hugepages_kb = int(parts[1])
                    break

        numa_dir = Path("/sys/devices/system/node")
        if numa_dir.exists():
            nodes = [p for p in numa_dir.iterdir() if re.match(r"^node\d+$", p.name)]
            if nodes:
                numa_nodes = len(nodes)
    elif system == "Darwin":
        prod = _run_cmd(["sw_vers", "-productVersion"])
        distro = f"macOS {prod}" if prod else "macOS"
    elif system == "Windows":
        distro = f"Windows {release}"

    return OSInfo(
        system=system,
        release=release,
        version=version,
        machine=machine,
        is_wsl=is_wsl,
        distro=distro,
        kernel_hugepages_kb=hugepages_kb,
        numa_nodes=numa_nodes,
    )


def _probe_cpu_linux() -> CPUInfo:
    logical = os.cpu_count() or 1
    vendor = "unknown"
    model = platform.processor() or "unknown"
    arch = platform.machine() or "unknown"
    physical: int | None = None
    isa_flags: set[str] = set()
    l1d_kb: int | None = None
    l2_kb: int | None = None
    l3_kb: int | None = None
    max_mhz: float | None = None
    min_mhz: float | None = None
    governor: str | None = None

    lscpu_out = _run_cmd(["lscpu", "-J"])
    if lscpu_out:
        try:
            parsed = json.loads(lscpu_out)
            fields = {
                item.get("field", "").rstrip(":").lower(): item.get("data", "")
                for item in parsed.get("lscpu", [])
            }
            vendor = fields.get("vendor id", vendor) or vendor
            model = fields.get("model name", model) or model
            arch = fields.get("architecture", arch) or arch
            cores_per_socket = fields.get("core(s) per socket")
            sockets = fields.get("socket(s)")
            if cores_per_socket and sockets and cores_per_socket.isdigit() and sockets.isdigit():
                physical = int(cores_per_socket) * int(sockets)
            if "flags" in fields:
                for flag in fields["flags"].lower().split():
                    if flag in RELEVANT_ISA_FLAGS:
                        isa_flags.add(flag)
            l1d_kb = _parse_size_to_kb(fields.get("l1d cache"))
            l2_kb = _parse_size_to_kb(fields.get("l2 cache"))
            l3_kb = _parse_size_to_kb(fields.get("l3 cache"))
            if fields.get("cpu max mhz"):
                try:
                    max_mhz = float(fields["cpu max mhz"].replace(",", "."))
                except ValueError:
                    pass
            if fields.get("cpu min mhz"):
                try:
                    min_mhz = float(fields["cpu min mhz"].replace(",", "."))
                except ValueError:
                    pass
        except json.JSONDecodeError:
            pass

    cpuinfo_path = Path("/proc/cpuinfo")
    if cpuinfo_path.exists():
        text = cpuinfo_path.read_text(errors="ignore")
        if model == "unknown":
            m = re.search(r"model name\s*:\s*(.+)", text)
            if m:
                model = m.group(1).strip()
        if not isa_flags:
            m = re.search(r"(?:flags|Features)\s*:\s*(.+)", text)
            if m:
                for flag in m.group(1).lower().split():
                    if flag in RELEVANT_ISA_FLAGS:
                        isa_flags.add(flag)

    gov_path = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    if gov_path.exists():
        governor = gov_path.read_text(errors="ignore").strip() or None

    return CPUInfo(
        vendor=vendor,
        model=model,
        architecture=arch,
        physical_cores=physical,
        logical_cores=logical,
        isa=sorted(isa_flags),
        l1d_kb=l1d_kb,
        l2_kb=l2_kb,
        l3_kb=l3_kb,
        max_mhz=max_mhz,
        min_mhz=min_mhz,
        governor=governor,
    )


def _probe_cpu_macos() -> CPUInfo:
    logical = os.cpu_count() or 1
    model = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor() or "Apple Silicon"
    vendor = "Apple" if "apple" in model.lower() else (_run_cmd(["sysctl", "-n", "machdep.cpu.vendor"]) or "unknown")
    phys_raw = _run_cmd(["sysctl", "-n", "hw.physicalcpu"])
    physical = int(phys_raw) if phys_raw and phys_raw.isdigit() else None
    arch = platform.machine()
    isa_flags: set[str] = set()

    if arch in {"arm64", "aarch64"}:
        isa_flags.add("neon")
        for feat, flag in [
            ("hw.optional.arm.FEAT_DotProd", "dotprod"),
            ("hw.optional.arm.FEAT_I8MM", "i8mm"),
            ("hw.optional.arm.FEAT_BF16", "bf16"),
            ("hw.optional.arm.FEAT_FP16", "fp16"),
            ("hw.optional.arm.FEAT_SME", "sme"),
            ("hw.optional.arm.FEAT_SME2", "sme2"),
        ]:
            if _run_cmd(["sysctl", "-n", feat]) == "1":
                isa_flags.add(flag)
    else:
        feats = (_run_cmd(["sysctl", "-n", "machdep.cpu.features"]) or "") + " " + (
            _run_cmd(["sysctl", "-n", "machdep.cpu.leaf7_features"]) or ""
        )
        for token in feats.lower().split():
            norm = token.replace(".", "_")
            if norm in RELEVANT_ISA_FLAGS:
                isa_flags.add(norm)

    def _sysctl_kb(name: str) -> int | None:
        raw = _run_cmd(["sysctl", "-n", name])
        return int(raw) // 1024 if raw and raw.isdigit() else None

    return CPUInfo(
        vendor=vendor,
        model=model,
        architecture=arch,
        physical_cores=physical,
        logical_cores=logical,
        isa=sorted(isa_flags),
        l1d_kb=_sysctl_kb("hw.l1dcachesize"),
        l2_kb=_sysctl_kb("hw.l2cachesize"),
        l3_kb=_sysctl_kb("hw.l3cachesize"),
    )


def _probe_cpu_windows() -> CPUInfo:
    logical = os.cpu_count() or 1
    model = platform.processor() or "unknown"
    vendor = "unknown"
    physical: int | None = None
    max_mhz: float | None = None

    ps_out = _run_cmd(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_Processor | Select-Object Name,Manufacturer,NumberOfCores,MaxClockSpeed | ConvertTo-Json",
        ],
        timeout=10.0,
    )
    if ps_out:
        try:
            data = json.loads(ps_out)
            if isinstance(data, list) and data:
                data = data[0]
            if isinstance(data, dict):
                model = str(data.get("Name") or model).strip()
                vendor = str(data.get("Manufacturer") or vendor).strip()
                if data.get("NumberOfCores"):
                    physical = int(data["NumberOfCores"])
                if data.get("MaxClockSpeed"):
                    max_mhz = float(data["MaxClockSpeed"])
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

    return CPUInfo(
        vendor=vendor,
        model=model,
        architecture=platform.machine() or "AMD64",
        physical_cores=physical,
        logical_cores=logical,
        max_mhz=max_mhz,
    )


def probe_cpu() -> CPUInfo:
    system = platform.system()
    if system == "Linux":
        return _probe_cpu_linux()
    if system == "Darwin":
        return _probe_cpu_macos()
    if system == "Windows":
        return _probe_cpu_windows()
    return CPUInfo(
        vendor="unknown",
        model=platform.processor() or "unknown",
        architecture=platform.machine() or "unknown",
        physical_cores=None,
        logical_cores=os.cpu_count() or 1,
    )


def probe_memory() -> MemoryInfo:
    system = platform.system()
    if system == "Linux":
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            vals: dict[str, int] = {}
            for line in meminfo.read_text(errors="ignore").splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    vals[parts[0].rstrip(":")] = int(parts[1])
            kb_to_gib = 1024.0 * 1024.0
            return MemoryInfo(
                total_gib=round(vals["MemTotal"] / kb_to_gib, 2) if "MemTotal" in vals else None,
                available_gib=round(vals["MemAvailable"] / kb_to_gib, 2) if "MemAvailable" in vals else None,
                swap_total_gib=round(vals["SwapTotal"] / kb_to_gib, 2) if "SwapTotal" in vals else None,
            )
    elif system == "Darwin":
        raw = _run_cmd(["sysctl", "-n", "hw.memsize"])
        if raw and raw.isdigit():
            return MemoryInfo(total_gib=round(int(raw) / (1024.0**3), 2))
    elif system == "Windows":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
            return MemoryInfo(
                total_gib=round(stat.ullTotalPhys / (1024.0**3), 2),
                available_gib=round(stat.ullAvailPhys / (1024.0**3), 2),
            )
    return MemoryInfo(total_gib=None)


def _probe_nvidia_gpus() -> list[GPUInfo]:
    if not shutil.which("nvidia-smi"):
        return []
    out = _run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,driver_version,compute_cap,pcie.link.gen.max,pcie.link.width.max,power.limit",
            "--format=csv,noheader,nounits",
        ]
    )
    if not out:
        return []
    gpus: list[GPUInfo] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue

        def _float(val: str) -> float | None:
            try:
                return float(val)
            except ValueError:
                return None

        def _int(val: str) -> int | None:
            try:
                return int(val)
            except ValueError:
                return None

        mem_mib = _float(parts[2])
        gpus.append(
            GPUInfo(
                index=_int(parts[0]) or len(gpus),
                vendor="nvidia",
                name=parts[1],
                backend="cuda",
                vram_gib=round(mem_mib / 1024.0, 2) if mem_mib is not None else None,
                driver_version=parts[3] if parts[3] not in {"", "N/A"} else None,
                compute_capability=parts[4] if parts[4] not in {"", "N/A"} else None,
                pcie_gen_max=_int(parts[5]) if len(parts) > 5 else None,
                pcie_width_max=_int(parts[6]) if len(parts) > 6 else None,
                power_limit_w=_float(parts[7]) if len(parts) > 7 else None,
            )
        )
    return gpus


def _probe_rocm_gpus() -> list[GPUInfo]:
    if not shutil.which("rocminfo"):
        return []
    out = _run_cmd(["rocminfo"])
    if not out:
        return []
    gpus: list[GPUInfo] = []
    idx = 0
    for block in out.split("*******"):
        if "Device Type:" in block and "GPU" in block:
            name_m = re.search(r"Marketing Name:\s*(.+)", block)
            arch_m = re.search(r"Name:\s*(gfx\w+)", block)
            name = (name_m.group(1).strip() if name_m else None) or (
                arch_m.group(1).strip() if arch_m else "AMD GPU"
            )
            gpus.append(
                GPUInfo(
                    index=idx,
                    vendor="amd",
                    name=name,
                    backend="rocm",
                    compute_capability=arch_m.group(1).strip() if arch_m else None,
                )
            )
            idx += 1
    return gpus


def _probe_apple_gpus() -> list[GPUInfo]:
    if platform.system() != "Darwin":
        return []
    out = _run_cmd(["system_profiler", "SPDisplaysDataType", "-json"])
    if not out:
        return []
    try:
        data = json.loads(out)
        displays = data.get("SPDisplaysDataType", [])
    except json.JSONDecodeError:
        return []
    gpus: list[GPUInfo] = []
    for idx, item in enumerate(displays):
        name = str(item.get("sppci_model") or item.get("_name") or "Apple GPU")
        vendor = "apple" if "apple" in name.lower() else "unknown"
        gpus.append(
            GPUInfo(
                index=idx,
                vendor=vendor,
                name=name,
                backend="metal" if vendor == "apple" else "unknown",
            )
        )
    return gpus


def _probe_vulkan_gpus() -> list[GPUInfo]:
    if not shutil.which("vulkaninfo"):
        return []
    out = _run_cmd(["vulkaninfo", "--summary"])
    if not out:
        return []
    gpus: list[GPUInfo] = []
    for idx, m in enumerate(re.finditer(r"deviceName\s*=\s*(.+)", out)):
        name = m.group(1).strip()
        lower = name.lower()
        vendor = (
            "nvidia"
            if "nvidia" in lower
            else "amd"
            if ("amd" in lower or "radeon" in lower)
            else "intel"
            if "intel" in lower
            else "unknown"
        )
        gpus.append(GPUInfo(index=idx, vendor=vendor, name=name, backend="vulkan"))
    return gpus


def probe_gpus() -> list[GPUInfo]:
    gpus: list[GPUInfo] = []
    gpus.extend(_probe_nvidia_gpus())
    if not gpus:
        gpus.extend(_probe_rocm_gpus())
    if not gpus:
        gpus.extend(_probe_apple_gpus())
    if not gpus:
        gpus.extend(_probe_vulkan_gpus())
    return gpus


def find_cuda_toolkit() -> tuple[str | None, str | None]:
    """Locate CUDA_HOME and nvcc across Linux/Windows standard locations."""
    nvcc_in_path = shutil.which("nvcc")
    if nvcc_in_path:
        nvcc_path = Path(nvcc_in_path).resolve()
        return str(nvcc_path.parent.parent), str(nvcc_path)

    candidates: list[Path] = []
    for env_var in ("CUDA_HOME", "CUDA_PATH"):
        val = os.environ.get(env_var)
        if val:
            candidates.append(Path(val))

    if platform.system() == "Windows":
        base = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
        if base.exists():
            candidates.extend(sorted(base.iterdir(), reverse=True))
    else:
        candidates.extend([Path("/usr/local/cuda"), Path("/opt/cuda")])
        usr_local = Path("/usr/local")
        if usr_local.exists():
            candidates.extend(sorted(usr_local.glob("cuda-*"), reverse=True))

    exe_name = "nvcc.exe" if platform.system() == "Windows" else "nvcc"
    for root in candidates:
        nvcc = root / "bin" / exe_name
        if nvcc.exists():
            return str(root.resolve()), str(nvcc.resolve())

    return None, None


def _tool_version(path: str, args: list[str] | None = None) -> str:
    cmd = [path, *(args or ["--version"])]
    out = _run_cmd(cmd, timeout=5.0)
    if not out:
        return "available"
    first_line = out.splitlines()[0].strip()
    return first_line[:120]


def probe_toolchain() -> ToolchainInfo:
    cuda_home, nvcc_path = find_cuda_toolkit()

    compilers: dict[str, str] = {}
    for name in ("gcc", "g++", "clang", "clang++", "hipcc", "cl"):
        found = shutil.which(name)
        if found:
            compilers[name] = _tool_version(found)
    if nvcc_path:
        out = _run_cmd([nvcc_path, "--version"])
        ver_line = "available"
        if out:
            for line in out.splitlines():
                if "release" in line.lower():
                    ver_line = line.strip()
                    break
        compilers["nvcc"] = ver_line

    build_tools: dict[str, str] = {}
    for name in ("cmake", "ninja", "make", "ccache", "git"):
        found = shutil.which(name)
        if found:
            build_tools[name] = _tool_version(found)

    profilers: dict[str, str] = {}
    for name in ("perf", "ncu", "nsys", "rocprof"):
        found = shutil.which(name)
        if not found and cuda_home and name in {"ncu", "nsys"}:
            cand = Path(cuda_home) / "bin" / name
            if cand.exists():
                found = str(cand)
        if found:
            profilers[name] = _tool_version(found)

    return ToolchainInfo(
        python_version=platform.python_version(),
        compilers=compilers,
        build_tools=build_tools,
        profilers=profilers,
        cuda_home=cuda_home,
        nvcc_path=nvcc_path,
    )


def discover_hardware(measure: bool = False, microbench_dir: Path | None = None) -> HardwareProfile:
    """Discover static hardware characteristics and optionally run local microbenchmarks."""
    profile = HardwareProfile(
        schema_version="1.0",
        collected_at=datetime.now(timezone.utc).isoformat(),
        hostname=socket.gethostname(),
        os=probe_os(),
        cpu=probe_cpu(),
        memory=probe_memory(),
        gpus=probe_gpus(),
        interconnect=InterconnectInfo(),
        toolchain=probe_toolchain(),
        measurements_run=False,
    )

    if measure:
        from optimizer.hardware.microbench import run_hardware_microbenchmarks

        run_hardware_microbenchmarks(profile, microbench_dir=microbench_dir)

    return profile

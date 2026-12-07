"""Hardware profile data model (portable across OS, CPU, and GPU vendors)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass
class OSInfo:
    system: str  # Linux | Darwin | Windows
    release: str
    version: str
    machine: str  # x86_64 | arm64 | aarch64 | AMD64
    is_wsl: bool = False
    distro: str | None = None
    kernel_hugepages_kb: int | None = None
    numa_nodes: int | None = None


@dataclass
class CPUInfo:
    vendor: str
    model: str
    architecture: str
    physical_cores: int | None
    logical_cores: int
    isa: list[str] = field(default_factory=list)
    l1d_kb: int | None = None
    l2_kb: int | None = None
    l3_kb: int | None = None
    max_mhz: float | None = None
    min_mhz: float | None = None
    governor: str | None = None
    memory_bandwidth_gbps: float | None = None


@dataclass
class MemoryInfo:
    total_gib: float | None
    available_gib: float | None = None
    swap_total_gib: float | None = None


@dataclass
class GPUInfo:
    index: int
    vendor: str  # nvidia | amd | apple | intel | unknown
    name: str
    backend: str  # cuda | rocm | metal | vulkan | sycl | unknown
    vram_gib: float | None = None
    driver_version: str | None = None
    compute_capability: str | None = None
    sm_count: int | None = None
    shared_mem_per_block_kb: int | None = None
    pcie_gen_max: int | None = None
    pcie_width_max: int | None = None
    power_limit_w: float | None = None
    memory_bandwidth_gbps: float | None = None


@dataclass
class InterconnectInfo:
    pcie_h2d_gbps: float | None = None
    pcie_d2h_gbps: float | None = None
    transfer_latency_us: float | None = None


@dataclass
class ToolchainInfo:
    python_version: str
    compilers: dict[str, str] = field(default_factory=dict)
    build_tools: dict[str, str] = field(default_factory=dict)
    profilers: dict[str, str] = field(default_factory=dict)
    cuda_home: str | None = None
    nvcc_path: str | None = None


@dataclass
class HardwareProfile:
    schema_version: str
    collected_at: str
    hostname: str
    os: OSInfo
    cpu: CPUInfo
    memory: MemoryInfo
    gpus: list[GPUInfo]
    interconnect: InterconnectInfo
    toolchain: ToolchainInfo
    measurements_run: bool = False

    def fingerprint(self) -> str:
        """Stable identifier for this machine's hardware configuration."""
        key = {
            "os": self.os.system,
            "machine": self.os.machine,
            "cpu_model": self.cpu.model,
            "cpu_logical": self.cpu.logical_cores,
            "mem_gib": round(self.memory.total_gib or 0.0, 1),
            "gpus": [
                {
                    "vendor": g.vendor,
                    "name": g.name,
                    "vram_gib": round(g.vram_gib or 0.0, 1),
                    "cc": g.compute_capability,
                }
                for g in self.gpus
            ],
        }
        payload = json.dumps(key, sort_keys=True).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]

    def recommended_backend(self) -> str:
        """Select the best inference backend for this machine."""
        for gpu in self.gpus:
            if gpu.vendor == "nvidia" and self.toolchain.nvcc_path:
                return "cuda"
        for gpu in self.gpus:
            if gpu.vendor == "apple" and self.os.system == "Darwin":
                return "metal"
        for gpu in self.gpus:
            if gpu.vendor == "amd" and "hipcc" in self.toolchain.compilers:
                return "rocm"
        for gpu in self.gpus:
            if gpu.backend == "vulkan":
                return "vulkan"
        return "cpu"

    def primary_gpu(self) -> GPUInfo | None:
        return self.gpus[0] if self.gpus else None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["fingerprint"] = self.fingerprint()
        data["recommended_backend"] = self.recommended_backend()
        return data

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HardwareProfile":
        return cls(
            schema_version=str(data.get("schema_version", "1.0")),
            collected_at=str(
                data.get("collected_at", datetime.now(timezone.utc).isoformat())
            ),
            hostname=str(data.get("hostname", "unknown")),
            os=OSInfo(**data["os"]),
            cpu=CPUInfo(**data["cpu"]),
            memory=MemoryInfo(**data["memory"]),
            gpus=[GPUInfo(**g) for g in data.get("gpus", [])],
            interconnect=InterconnectInfo(**data.get("interconnect", {})),
            toolchain=ToolchainInfo(**data["toolchain"]),
            measurements_run=bool(data.get("measurements_run", False)),
        )

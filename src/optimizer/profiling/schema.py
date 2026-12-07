"""Structured profiling report schema and bottleneck classifier (Phase 4)."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class KernelHotspot:
    name: str
    time_pct: float
    total_time_ms: float
    instances: int = 0
    avg_us: float = 0.0
    category: str = "cuda_kernel"  # cuda_kernel | cuda_memcpy | cpu_symbol

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ProfileReport:
    profiler: str  # nsys | perf | fallback
    engine_name: str
    hardware_fingerprint: str
    model_name: str
    backend: str
    collected_at: str
    build_id: int | None = None
    experiment_id: str | None = None
    raw_report_path: str | None = None
    top_kernels: list[KernelHotspot] = field(default_factory=list)
    memcpy_ops: list[KernelHotspot] = field(default_factory=list)
    cuda_api_ops: list[KernelHotspot] = field(default_factory=list)
    osrt_ops: list[KernelHotspot] = field(default_factory=list)
    cpu_hotspots: list[KernelHotspot] = field(default_factory=list)
    wall_time_ms: float | None = None
    bottleneck_tags: list[str] = field(default_factory=list)
    bottleneck_summary: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "profiler": self.profiler,
            "engine_name": self.engine_name,
            "hardware_fingerprint": self.hardware_fingerprint,
            "model_name": self.model_name,
            "backend": self.backend,
            "collected_at": self.collected_at,
            "build_id": self.build_id,
            "experiment_id": self.experiment_id,
            "raw_report_path": self.raw_report_path,
            "top_kernels": [k.to_dict() for k in self.top_kernels],
            "memcpy_ops": [m.to_dict() for m in self.memcpy_ops],
            "cuda_api_ops": [a.to_dict() for a in self.cuda_api_ops],
            "osrt_ops": [o.to_dict() for o in self.osrt_ops],
            "cpu_hotspots": [c.to_dict() for c in self.cpu_hotspots],
            "wall_time_ms": self.wall_time_ms,
            "bottleneck_tags": list(self.bottleneck_tags),
            "bottleneck_summary": self.bottleneck_summary,
            "notes": self.notes,
        }

    def compact_for_agent(self, max_kernels: int = 10) -> dict[str, Any]:
        """Compact evidence dict injected into the Researcher prompt."""
        out: dict[str, Any] = {
            "profiler": self.profiler,
            "backend": self.backend,
            "model": self.model_name,
            "bottleneck_tags": self.bottleneck_tags,
            "bottleneck_summary": self.bottleneck_summary,
            "top_kernels": [k.to_dict() for k in self.top_kernels[:max_kernels]],
            "memcpy_ops": [m.to_dict() for m in self.memcpy_ops[:5]],
            "cuda_api_ops": [a.to_dict() for a in self.cuda_api_ops[:5]],
        }
        if self.wall_time_ms is not None and self.wall_time_ms > 0:
            gpu_kern_ms = round(sum(k.total_time_ms for k in self.top_kernels), 1)
            pcie_ms = round(sum(m.total_time_ms for m in self.memcpy_ops), 1)
            out["time_breakdown_ms"] = {
                "wall_time_ms": round(self.wall_time_ms, 1),
                "top_gpu_kernels_ms": gpu_kern_ms,
                "gpu_memcpy_ms": pcie_ms,
                "gpu_active_share_pct": round(min(100.0, ((gpu_kern_ms + pcie_ms) / self.wall_time_ms) * 100.0), 1),
            }
        if self.osrt_ops:
            out["osrt_ops"] = [o.to_dict() for o in self.osrt_ops[:6]]
        if self.cpu_hotspots:
            out["cpu_hotspots"] = [c.to_dict() for c in self.cpu_hotspots[:8]]
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProfileReport":
        return cls(
            profiler=str(data["profiler"]),
            engine_name=str(data["engine_name"]),
            hardware_fingerprint=str(data["hardware_fingerprint"]),
            model_name=str(data["model_name"]),
            backend=str(data["backend"]),
            collected_at=str(data["collected_at"]),
            build_id=data.get("build_id"),
            experiment_id=data.get("experiment_id"),
            raw_report_path=data.get("raw_report_path"),
            top_kernels=[KernelHotspot(**k) for k in data.get("top_kernels", [])],
            memcpy_ops=[KernelHotspot(**m) for m in data.get("memcpy_ops", [])],
            cuda_api_ops=[KernelHotspot(**a) for a in data.get("cuda_api_ops", [])],
            osrt_ops=[KernelHotspot(**o) for o in data.get("osrt_ops", [])],
            cpu_hotspots=[KernelHotspot(**c) for c in data.get("cpu_hotspots", [])],
            wall_time_ms=data.get("wall_time_ms"),
            bottleneck_tags=list(data.get("bottleneck_tags", [])),
            bottleneck_summary=str(data.get("bottleneck_summary", "")),
            notes=str(data.get("notes", "")),
        )


def classify_bottlenecks(
    top_kernels: list[KernelHotspot],
    memcpy_ops: list[KernelHotspot],
) -> tuple[list[str], str]:
    """Derive structured evidence tags and summary from profiled kernel & memcpy hotspots."""
    tags: list[str] = []
    observations: list[str] = []

    if top_kernels:
        top1 = top_kernels[0]
        top3_pct = sum(k.time_pct for k in top_kernels[:3])
        if top3_pct >= 65.0:
            tags.append("high_kernel_concentration")
            observations.append(
                f"Top 3 kernels account for {top3_pct:.1f}% of compute time "
                f"(dominant: {top1.name[:60]} at {top1.time_pct:.1f}%)."
            )

        tiny_launches = [k for k in top_kernels[:10] if k.instances >= 5000 and 0 < k.avg_us < 15.0]
        if tiny_launches:
            tags.append("small_kernel_launch_overhead")
            observations.append(
                f"{len(tiny_launches)} frequent small kernels (<15 us avg, >5k launches) — "
                "candidate for kernel fusion or CUDA Graphs."
            )

        names_joined = " ".join(k.name.lower() for k in top_kernels[:8])
        if "mul_mat_vec" in names_joined or "mmvq" in names_joined:
            tags.append("decode_mmvq_dominant")
        if "mul_mat_q" in names_joined or "mmq" in names_joined:
            tags.append("prefill_mmq_dominant")
        if "flash_attn" in names_joined or "fattn" in names_joined or "soft_max" in names_joined:
            tags.append("attention_hotspot")
        if "rms_norm" in names_joined or "rope" in names_joined:
            tags.append("elementwise_fusion_candidate")

    if memcpy_ops:
        h2d_d2h_ms = sum(
            m.total_time_ms
            for m in memcpy_ops
            if ("htod" in m.name.lower() or "dtoh" in m.name.lower() or "host-to-device" in m.name.lower() or "device-to-host" in m.name.lower())
        )
        total_kern_ms = sum(k.total_time_ms for k in top_kernels) or 1.0
        transfer_ratio = h2d_d2h_ms / (total_kern_ms + h2d_d2h_ms)
        if transfer_ratio >= 0.10:
            tags.append("pcie_transfer_overhead")
            observations.append(
                f"Host<->Device PCIe transfers represent {transfer_ratio * 100:.1f}% of GPU activity "
                f"({h2d_d2h_ms:.1f} ms) — candidate for async prefetch / pinned double buffering."
            )

    if not observations:
        observations.append("No single dominant hotspot detected; inspect top kernels list.")

    return tags, " ".join(observations)

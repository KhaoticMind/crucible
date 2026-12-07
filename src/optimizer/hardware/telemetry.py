"""Lightweight hardware telemetry snapshots and live during-run monitoring."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any


@dataclass
class TelemetrySnapshot:
    timestamp: str
    cpu_load_1m: float | None = None
    gpu_temp_c: float | None = None
    gpu_power_w: float | None = None
    gpu_sm_clock_mhz: int | None = None
    gpu_mem_clock_mhz: int | None = None
    gpu_vram_used_mib: int | None = None
    gpu_vram_free_mib: int | None = None
    gpu_vram_total_mib: int | None = None
    gpu_util_pct: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def capture_telemetry() -> TelemetrySnapshot:
    """Capture current thermal, clock, VRAM, utilization, and load telemetry (best-effort)."""
    snap = TelemetrySnapshot(timestamp=datetime.now(timezone.utc).isoformat())

    if hasattr(os, "getloadavg") and platform.system() != "Windows":
        try:
            snap.cpu_load_1m = round(os.getloadavg()[0], 2)
        except OSError:
            pass

    if shutil.which("nvidia-smi"):
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=temperature.gpu,power.draw,clocks.sm,clocks.mem,memory.used,memory.free,memory.total,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                first = proc.stdout.strip().splitlines()[0]
                parts = [p.strip() for p in first.split(",")]
                if len(parts) >= 8:
                    def _f(v: str) -> float | None:
                        try:
                            return float(v)
                        except ValueError:
                            return None

                    def _i(v: str) -> int | None:
                        try:
                            return int(float(v))
                        except ValueError:
                            return None

                    snap.gpu_temp_c = _f(parts[0])
                    snap.gpu_power_w = _f(parts[1])
                    snap.gpu_sm_clock_mhz = _i(parts[2])
                    snap.gpu_mem_clock_mhz = _i(parts[3])
                    snap.gpu_vram_used_mib = _i(parts[4])
                    snap.gpu_vram_free_mib = _i(parts[5])
                    snap.gpu_vram_total_mib = _i(parts[6])
                    snap.gpu_util_pct = _f(parts[7])
        except (OSError, subprocess.TimeoutExpired):
            pass

    return snap


def summarize_telemetry_samples(samples: list[TelemetrySnapshot]) -> dict[str, Any]:
    """Aggregate a sequence of TelemetrySnapshot samples into peak/mean runtime metrics."""
    if not samples:
        return {"samples": 0}

    vram_used = [s.gpu_vram_used_mib for s in samples if s.gpu_vram_used_mib is not None]
    vram_free = [s.gpu_vram_free_mib for s in samples if s.gpu_vram_free_mib is not None]
    vram_total = [s.gpu_vram_total_mib for s in samples if s.gpu_vram_total_mib is not None]
    gpu_util = [s.gpu_util_pct for s in samples if s.gpu_util_pct is not None]
    temps = [s.gpu_temp_c for s in samples if s.gpu_temp_c is not None]
    powers = [s.gpu_power_w for s in samples if s.gpu_power_w is not None]
    loads = [s.cpu_load_1m for s in samples if s.cpu_load_1m is not None]

    out: dict[str, Any] = {"samples": len(samples)}
    if vram_used:
        out["vram_used_peak_mib"] = max(vram_used)
    if vram_free:
        out["vram_free_min_mib"] = min(vram_free)
    if vram_total:
        out["vram_total_mib"] = max(vram_total)
    if gpu_util:
        out["gpu_util_mean_pct"] = round(sum(gpu_util) / len(gpu_util), 1)
        out["gpu_util_max_pct"] = round(max(gpu_util), 1)
    if temps:
        out["gpu_temp_max_c"] = round(max(temps), 1)
    if powers:
        out["gpu_power_mean_w"] = round(sum(powers) / len(powers), 1)
    if loads:
        out["cpu_load_max_1m"] = round(max(loads), 2)
    return out


class TelemetryMonitor:
    """Background context manager polling live GPU/CPU telemetry during a benchmark run."""

    def __init__(self, interval_s: float = 0.5) -> None:
        self.interval_s = max(0.1, interval_s)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[TelemetrySnapshot] = []
        self.summary: dict[str, Any] = {"samples": 0}

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            self.samples.append(capture_telemetry())
            self._stop_event.wait(self.interval_s)

    def __enter__(self) -> "TelemetryMonitor":
        self._stop_event.clear()
        self.samples = []
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        self.summary = summarize_telemetry_samples(self.samples)

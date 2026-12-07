"""Lightweight hardware telemetry snapshots before/after benchmark runs."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def capture_telemetry() -> TelemetrySnapshot:
    """Capture current thermal, clock, and load telemetry (best-effort, cross-platform)."""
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
                    "--query-gpu=temperature.gpu,power.draw,clocks.sm,clocks.mem,memory.used",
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
                if len(parts) >= 5:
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
        except (OSError, subprocess.TimeoutExpired):
            pass

    return snap

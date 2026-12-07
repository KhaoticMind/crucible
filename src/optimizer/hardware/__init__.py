"""Hardware discovery, microbenchmarking, and telemetry."""
from optimizer.hardware.probes import discover_hardware
from optimizer.hardware.schema import HardwareProfile
from optimizer.hardware.telemetry import (
    TelemetryMonitor,
    TelemetrySnapshot,
    capture_telemetry,
    summarize_telemetry_samples,
)

__all__ = [
    "HardwareProfile",
    "TelemetryMonitor",
    "TelemetrySnapshot",
    "capture_telemetry",
    "discover_hardware",
    "summarize_telemetry_samples",
]

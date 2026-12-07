"""Hardware discovery, microbenchmarking, and telemetry."""
from optimizer.hardware.probes import discover_hardware
from optimizer.hardware.schema import HardwareProfile
from optimizer.hardware.telemetry import TelemetrySnapshot, capture_telemetry

__all__ = [
    "HardwareProfile",
    "TelemetrySnapshot",
    "capture_telemetry",
    "discover_hardware",
]

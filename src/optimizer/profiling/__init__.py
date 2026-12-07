"""Automatic CPU/GPU profiling and hotspot analysis (Phase 4)."""
from optimizer.profiling.collectors import (
    collect_profile,
    find_profiler_binary,
    parse_nsys_csv_output,
    parse_perf_report_stdio,
    select_profiler,
)
from optimizer.profiling.schema import (
    KernelHotspot,
    ProfileReport,
    classify_bottlenecks,
)

__all__ = [
    "KernelHotspot",
    "ProfileReport",
    "classify_bottlenecks",
    "collect_profile",
    "find_profiler_binary",
    "parse_nsys_csv_output",
    "parse_perf_report_stdio",
    "select_profiler",
]

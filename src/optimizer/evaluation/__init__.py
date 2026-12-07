"""Benchmark evaluation runner, paired comparison, and statistical summaries."""
from optimizer.evaluation.agentic import (
    AgenticScenario,
    AgenticSuite,
    ManagedLlamaServer,
    is_agentic_config,
    run_agentic_suite,
)
from optimizer.evaluation.compare import (
    PairedComparisonResult,
    compare_runs,
    compute_adaptive_threshold,
)
from optimizer.evaluation.runner import run_baseline_suite
from optimizer.evaluation.stats import MetricSummary, summarize, weighted_geometric_speedup

__all__ = [
    "AgenticScenario",
    "AgenticSuite",
    "ManagedLlamaServer",
    "MetricSummary",
    "PairedComparisonResult",
    "compare_runs",
    "compute_adaptive_threshold",
    "is_agentic_config",
    "run_agentic_suite",
    "run_baseline_suite",
    "summarize",
    "weighted_geometric_speedup",
]

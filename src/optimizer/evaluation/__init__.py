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
from optimizer.evaluation.openai_session import (
    OpenAISessionSuite,
    execute_openai_session,
    is_openai_session_config,
    managed_openai_server,
    run_openai_session_suite,
)
from optimizer.evaluation.runner import run_baseline_suite
from optimizer.evaluation.stats import MetricSummary, summarize, weighted_geometric_speedup

__all__ = [
    "AgenticScenario",
    "AgenticSuite",
    "ManagedLlamaServer",
    "MetricSummary",
    "OpenAISessionSuite",
    "PairedComparisonResult",
    "compare_runs",
    "compute_adaptive_threshold",
    "execute_openai_session",
    "is_agentic_config",
    "is_openai_session_config",
    "managed_openai_server",
    "run_agentic_suite",
    "run_baseline_suite",
    "run_openai_session_suite",
    "summarize",
    "weighted_geometric_speedup",
]

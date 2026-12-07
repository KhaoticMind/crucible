"""Correctness and cognitive quality validation modules."""
from optimizer.validation.correctness import (
    DEFAULT_VALIDATION_PROMPTS,
    CorrectnessResult,
    clean_llama_cli_output,
    evaluate_outputs,
    validate_llama_cli_equivalence,
)
from optimizer.validation.quality import (
    DEFAULT_QUALITY_CASES,
    QualityCase,
    QualityReport,
    detect_degeneration,
    load_jsonl_quality_cases,
    score_quality_case,
    validate_quality_suite,
)

__all__ = [
    "DEFAULT_QUALITY_CASES",
    "DEFAULT_VALIDATION_PROMPTS",
    "CorrectnessResult",
    "QualityCase",
    "QualityReport",
    "clean_llama_cli_output",
    "detect_degeneration",
    "evaluate_outputs",
    "load_jsonl_quality_cases",
    "score_quality_case",
    "validate_llama_cli_equivalence",
    "validate_quality_suite",
]

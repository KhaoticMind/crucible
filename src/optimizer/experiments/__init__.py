"""Experiment lifecycle management."""
from optimizer.experiments.manager import (
    CorrectnessFailureError,
    cleanup_experiment_worktree,
    combine_experiments,
    evaluate_experiment,
    export_best_patch,
    propose_experiment,
)

__all__ = [
    "CorrectnessFailureError",
    "cleanup_experiment_worktree",
    "combine_experiments",
    "evaluate_experiment",
    "export_best_patch",
    "propose_experiment",
]

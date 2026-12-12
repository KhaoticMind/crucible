# Build / Runtime Self-Repair — Inference Optimizer

The compilation or execution of the worktree `{worktree_path}` for experiment `{experiment_id}` failed.

## Original Hypothesis
- **Hypothesis:** {hypothesis}
- **Proposed change:** {proposed_change}

## Compilation / Execution Error (Backtrace)
```text
{build_error}
```

## Instructions
1. Analyze the error (compilation, assert, runtime/CUDA crash, or OOM) and fix the root cause while preserving the intent of the proposed change.
2. Edit **only** files inside this worktree (`{worktree_path}`).
3. Do not remove files and do not modify the control plane.

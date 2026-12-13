# Build / Runtime / Correctness Self-Repair — Inference Optimizer

The compilation, execution, or deterministic correctness validation of the worktree `{worktree_path}` for experiment `{experiment_id}` failed.

## Original Hypothesis
- **Hypothesis:** {hypothesis}
- **Proposed change:** {proposed_change}

## Failure Details (Compiler / Runtime / Correctness Diff)
```text
{build_error}
```

## Instructions
1. Analyze the root cause (compilation error, template/type mismatch, CUDA/runtime crash, CUDA Graph capture/replay issue, OOM, or numerical/indexing bug causing output divergence) and fix it while preserving the core intent of the proposed optimization.
2. Edit **only** files inside this worktree (`{worktree_path}`). You may compile-check modified files with `nvcc`/`g++`/`cmake` if helpful; do not abort if live GPU access is unavailable in your sandbox, because the harness will rebuild and re-test on the real GPU immediately after you exit.
3. Do not remove unrelated files and do not modify the control plane.

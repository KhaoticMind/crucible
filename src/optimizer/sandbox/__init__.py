"""Sandbox utilities for isolated engine execution and Git worktrees."""
from optimizer.sandbox.worktree import (
    WorktreeInfo,
    apply_patch,
    capture_diff,
    create_worktree,
    get_head_commit,
    list_modified_files,
    remove_worktree,
)

__all__ = [
    "WorktreeInfo",
    "apply_patch",
    "capture_diff",
    "create_worktree",
    "get_head_commit",
    "list_modified_files",
    "remove_worktree",
]

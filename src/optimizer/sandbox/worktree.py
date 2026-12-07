"""Isolated Git worktree management for safe engine experimentation."""
from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass
class WorktreeInfo:
    experiment_id: str
    repo_path: Path
    worktree_path: Path
    branch_name: str
    base_commit: str


def _git(repo_or_wt: Path, args: list[str], timeout: float = 30.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_or_wt), *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def get_head_commit(repo_path: Path) -> str:
    proc = _git(repo_path, ["rev-parse", "HEAD"])
    if proc.returncode != 0:
        raise RuntimeError(f"Failed to read HEAD commit in {repo_path}: {proc.stderr.strip()}")
    return proc.stdout.strip()


def create_worktree(
    repo_path: Path,
    worktrees_root: Path,
    experiment_id: str,
    base_ref: str = "HEAD",
) -> WorktreeInfo:
    """Create an isolated Git worktree and branch `opt/<experiment_id>`."""
    repo = Path(repo_path).resolve()
    if not (repo / ".git").exists():
        raise ValueError(f"Not a git repository: {repo}")

    worktrees_root.mkdir(parents=True, exist_ok=True)
    wt_path = (worktrees_root / experiment_id).resolve()
    branch_name = f"opt/{experiment_id}"

    if wt_path.exists():
        raise FileExistsError(f"Worktree directory already exists: {wt_path}")

    # Resolve base commit SHA
    rev = _git(repo, ["rev-parse", base_ref])
    if rev.returncode != 0:
        raise RuntimeError(f"Cannot resolve base ref '{base_ref}' in {repo}: {rev.stderr.strip()}")
    base_commit = rev.stdout.strip()

    # Create branch & worktree atomically
    proc = _git(repo, ["worktree", "add", "-b", branch_name, str(wt_path), base_commit], timeout=60.0)
    if proc.returncode != 0:
        raise RuntimeError(f"git worktree add failed: {proc.stderr.strip()}")

    return WorktreeInfo(
        experiment_id=experiment_id,
        repo_path=repo,
        worktree_path=wt_path,
        branch_name=branch_name,
        base_commit=base_commit,
    )


def apply_patch(worktree_path: Path, patch_diff: str, three_way: bool = True) -> None:
    """Apply a unified diff patch inside a worktree (with optional 3-way merge fallback)."""
    if not patch_diff.strip():
        return
    proc = subprocess.run(
        ["git", "-C", str(worktree_path), "apply", "--whitespace=nowarn", "-"],
        input=patch_diff,
        capture_output=True,
        text=True,
        timeout=30.0,
        check=False,
    )
    if proc.returncode != 0 and three_way:
        proc = subprocess.run(
            ["git", "-C", str(worktree_path), "apply", "--3way", "--whitespace=nowarn", "-"],
            input=patch_diff,
            capture_output=True,
            text=True,
            timeout=30.0,
            check=False,
        )
    if proc.returncode != 0:
        raise RuntimeError(f"git apply failed in {worktree_path}: {proc.stderr.strip()}")


def capture_diff(worktree_path: Path, base_commit: str | None = None) -> str:
    """Capture unified diff of all tracked modifications (staged + unstaged) relative to base_commit."""
    target = base_commit or "HEAD"
    proc = _git(worktree_path, ["diff", target])
    if proc.returncode != 0:
        raise RuntimeError(f"git diff failed in {worktree_path}: {proc.stderr.strip()}")
    return proc.stdout


def list_modified_files(worktree_path: Path, base_commit: str | None = None) -> list[str]:
    """Return paths of modified or untracked files in the worktree."""
    target = base_commit or "HEAD"
    diff_proc = _git(worktree_path, ["diff", "--name-only", target])
    files = [line.strip() for line in diff_proc.stdout.splitlines() if line.strip()]
    untracked = _git(worktree_path, ["ls-files", "--others", "--exclude-standard"])
    for line in untracked.stdout.splitlines():
        name = line.strip()
        if name and name not in files:
            files.append(name)
    return files


def remove_worktree(
    repo_path: Path,
    worktree_path: Path,
    branch_name: str | None = None,
    force: bool = True,
) -> None:
    """Remove an isolated Git worktree and optionally delete its temporary branch."""
    repo = Path(repo_path).resolve()
    wt = Path(worktree_path).resolve()

    if wt.exists():
        args = ["worktree", "remove"]
        if force:
            args.append("--force")
        args.append(str(wt))
        proc = _git(repo, args, timeout=30.0)
        if proc.returncode != 0 and wt.exists():
            shutil.rmtree(wt, ignore_errors=True)
            _git(repo, ["worktree", "prune"])
    else:
        _git(repo, ["worktree", "prune"])

    if branch_name:
        _git(repo, ["branch", "-D", branch_name])

"""Git worktree management and GitHub PR creation via `gh`."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Protocol

from scripts.agent_loop.models import PRSpec


class GitOpsError(RuntimeError):
    """Raised when a git or GitHub CLI operation fails."""


class GitOps(Protocol):
    """Protocol for git worktree and PR operations."""

    def worktree_path(self, repo_root: Path, pr: PRSpec) -> Path: ...

    def ensure_worktree(
        self,
        repo_root: Path,
        worktree: Path,
        pr: PRSpec,
        *,
        env: dict[str, str],
    ) -> None: ...

    def has_commits_ahead(self, worktree: Path, base: str) -> bool: ...

    def working_tree_status(self, worktree: Path) -> str: ...

    def diff_stat(self, worktree: Path, base: str) -> str: ...

    def commit_log(self, worktree: Path, base: str) -> str: ...

    def push_and_create_pr(
        self,
        worktree: Path,
        pr: PRSpec,
        body_file: Path,
        *,
        draft: bool,
    ) -> str: ...


def _slugify(pr_id: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", pr_id.strip().lower()).strip("-")
    if not slug:
        raise ValueError(f"Invalid PR id for worktree path: {pr_id!r}")
    return slug


def _run(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str] | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    merged_env = {**os.environ, **(env or {})}
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=merged_env,
        capture_output=True,
        text=True,
    )
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise GitOpsError(
            f"Command `{' '.join(cmd)}` failed (exit {proc.returncode}): {detail}"
        )
    return proc


class SubprocessGitOps:
    """Real git + uv + gh implementation following AGENTS.md worktree rules."""

    def __init__(self) -> None:
        # Serialize `git worktree add` so parallel workers don't race on .git locks.
        self._worktree_lock = threading.Lock()

    def worktree_path(self, repo_root: Path, pr: PRSpec) -> Path:
        return repo_root / "worktrees" / _slugify(pr.id)

    def ensure_worktree(
        self,
        repo_root: Path,
        worktree: Path,
        pr: PRSpec,
        *,
        env: dict[str, str],
    ) -> None:
        base = pr.effective_base()
        with self._worktree_lock:
            if worktree.exists():
                current = _run(
                    ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=worktree
                ).stdout.strip()
                if current != pr.branch:
                    raise GitOpsError(
                        f"Existing worktree {worktree} is on branch {current!r}, "
                        f"expected {pr.branch!r}."
                    )
            else:
                worktree.parent.mkdir(parents=True, exist_ok=True)
                rel_wt = str(worktree.relative_to(repo_root))
                branch_exists = (
                    _run(
                        ["git", "show-ref", "--verify", f"refs/heads/{pr.branch}"],
                        cwd=repo_root,
                        check=False,
                    ).returncode
                    == 0
                )
                if branch_exists:
                    cmd = [
                        "git",
                        "worktree",
                        "add",
                        "--relative-paths",
                        rel_wt,
                        pr.branch,
                    ]
                else:
                    cmd = [
                        "git",
                        "worktree",
                        "add",
                        "--relative-paths",
                        rel_wt,
                        "-b",
                        pr.branch,
                        base,
                    ]
                _run(cmd, cwd=repo_root)

        if not (worktree / ".venv").exists():
            _run(
                ["uv", "sync", "--all-extras", "--dev", "--all-packages"],
                cwd=worktree,
                env=env,
            )

    def has_commits_ahead(self, worktree: Path, base: str) -> bool:
        out = _run(
            ["git", "rev-list", "--count", f"{base}..HEAD"], cwd=worktree
        ).stdout.strip()
        return int(out) > 0

    def working_tree_status(self, worktree: Path) -> str:
        return _run(["git", "status", "--porcelain"], cwd=worktree).stdout.strip()

    def diff_stat(self, worktree: Path, base: str) -> str:
        return _run(
            ["git", "diff", "--stat", f"{base}...HEAD"], cwd=worktree
        ).stdout.strip()

    def commit_log(self, worktree: Path, base: str) -> str:
        return _run(
            ["git", "log", "--oneline", f"{base}..HEAD"], cwd=worktree
        ).stdout.strip()

    def push_and_create_pr(
        self,
        worktree: Path,
        pr: PRSpec,
        body_file: Path,
        *,
        draft: bool,
    ) -> str:
        if shutil.which("gh") is None:
            raise GitOpsError(
                "GitHub CLI `gh` not found on PATH. Install `gh` and run "
                "`gh auth login`, or pass `--no-pr` to run locally without "
                "opening a PR."
            )

        _run(["git", "push", "-u", "origin", pr.branch], cwd=worktree)

        existing = _run(
            ["gh", "pr", "view", pr.branch, "--json", "url", "--jq", ".url"],
            cwd=worktree,
            check=False,
        )
        if existing.returncode == 0 and existing.stdout.strip():
            url = existing.stdout.strip()
            _run(
                ["gh", "pr", "edit", pr.branch, "--body-file", str(body_file)],
                cwd=worktree,
            )
            return url

        cmd = [
            "gh",
            "pr",
            "create",
            "--base",
            pr.effective_base(),
            "--head",
            pr.branch,
            "--title",
            f"{pr.id}: {pr.title}",
            "--body-file",
            str(body_file),
        ]
        if draft:
            cmd.append("--draft")
        created = _run(cmd, cwd=worktree)
        return created.stdout.strip().splitlines()[-1]

"""Deterministic CI verification mirroring .github/workflows/ci.yml."""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path
from typing import Protocol

from scripts.agent_loop.models import CheckResult, PRSpec


class Verifier(Protocol):
    """Protocol for running repository verification suites."""

    def run_all(
        self,
        worktree: Path,
        pr: PRSpec,
        *,
        env: dict[str, str],
    ) -> list[CheckResult]: ...


def default_checks(worktree: Path, pr: PRSpec) -> list[tuple[str, list[str], Path]]:
    """Return the exact checks enforced by CI plus any PR-specific extra checks."""
    checks: list[tuple[str, list[str], Path]] = [
        ("lint-imports", ["uv", "run", "lint-imports"], worktree),
        ("pytest-packages", ["uv", "run", "pytest", "packages/"], worktree),
        (
            "pytest-analyser",
            ["uv", "run", "pytest", "apps/portfolio_analyser/tests/"],
            worktree,
        ),
        ("pytest-fts", ["uv", "run", "pytest", "tests/"], worktree / "apps" / "fts"),
        (
            "pytest-workbench",
            ["uv", "run", "pytest", "apps/workbench/tests/"],
            worktree,
        ),
    ]
    for idx, extra in enumerate(pr.verify_extra, start=1):
        checks.append((f"extra-{idx}", shlex.split(extra), worktree))
    return checks


class SubprocessVerifier:
    """Runs lint-imports and all four pytest suites via subprocess."""

    def __init__(self, timeout_seconds: int = 900) -> None:
        self.timeout_seconds = timeout_seconds

    def run_all(
        self,
        worktree: Path,
        pr: PRSpec,
        *,
        env: dict[str, str],
    ) -> list[CheckResult]:
        merged_env = {**os.environ, **env}
        results: list[CheckResult] = []
        for name, cmd, cwd in default_checks(worktree, pr):
            proc = subprocess.run(
                cmd,
                cwd=str(cwd),
                env=merged_env,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
            combined = proc.stdout
            if proc.stderr:
                combined = (
                    f"{combined}\n--- stderr ---\n{proc.stderr}"
                    if combined
                    else proc.stderr
                )
            results.append(
                CheckResult(
                    name=name,
                    command=cmd,
                    cwd=str(cwd),
                    returncode=proc.returncode,
                    output=combined.strip(),
                )
            )
        return results


def all_passed(results: list[CheckResult]) -> bool:
    """Return True if every check exited with code 0."""
    return all(r.passed for r in results)


def format_failures(results: list[CheckResult], max_chars_per_check: int = 4000) -> str:
    """Format failing checks (tail of each output) for feeding back to an agent."""
    blocks: list[str] = []
    for res in results:
        if res.passed:
            continue
        tail = res.output[-max_chars_per_check:]
        if len(res.output) > max_chars_per_check:
            tail = "...(truncated)...\n" + tail
        blocks.append(
            f"### FAILED: {res.name} (exit {res.returncode})\n"
            f"Command: `{' '.join(res.command)}` (cwd: `{res.cwd}`)\n"
            f"```\n{tail}\n```"
        )
    return "\n\n".join(blocks)


def format_summary_table(results: list[CheckResult]) -> str:
    """Format a compact markdown summary table of verification results."""
    lines = ["| Check | Status |", "| --- | --- |"]
    for res in results:
        status = "PASS" if res.passed else f"FAIL (exit {res.returncode})"
        lines.append(f"| `{res.name}` | {status} |")
    return "\n".join(lines)

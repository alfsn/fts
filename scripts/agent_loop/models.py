"""Pydantic domain models for the agent PR loop."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field, model_validator

BackendName = Literal["agy", "claude", "codex"]
Severity = Literal["blocker", "major", "minor"]
VerdictKind = Literal["approve", "request_changes"]
Phase = Literal[
    "init",
    "implement",
    "verify",
    "review",
    "fix",
    "pr",
    "done",
    "needs_human",
]


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class PRSpec(BaseModel):
    """Declarative specification for one PR in the queue."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    branch: str = Field(..., min_length=1)
    base: str = "main"
    plan: str = Field(..., min_length=1)
    notes: str = ""
    verify_extra: list[str] = Field(default_factory=list)
    enabled: bool = True

    def plan_file_path(self) -> Path:
        """Return the plan markdown path without any #anchor fragment."""
        return Path(self.plan.split("#", 1)[0])


class QueueConfig(BaseModel):
    """Top-level PR queue file schema."""

    model_config = ConfigDict(extra="forbid")

    prs: list[PRSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_unique_ids_and_branches(self) -> QueueConfig:
        seen_ids: set[str] = set()
        seen_branches: set[str] = set()
        for pr in self.prs:
            if pr.id in seen_ids:
                raise ValueError(f"Duplicate PR id in queue: {pr.id!r}")
            if pr.branch in seen_branches:
                raise ValueError(f"Duplicate branch in queue: {pr.branch!r}")
            seen_ids.add(pr.id)
            seen_branches.add(pr.branch)
        return self


def load_queue(path: Path) -> QueueConfig:
    """Load and validate a YAML PR queue file."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        return QueueConfig(prs=[])
    return QueueConfig.model_validate(raw)


class ReviewFinding(BaseModel):
    """One concrete finding emitted by the adversarial reviewer."""

    model_config = ConfigDict(extra="forbid")

    severity: Severity
    file: str
    line: int | None = None
    issue: str
    required_fix: str


class ReviewVerdict(BaseModel):
    """Structured verdict returned by the adversarial reviewer."""

    model_config = ConfigDict(extra="forbid")

    verdict: VerdictKind
    summary: str
    findings: list[ReviewFinding] = Field(default_factory=list)

    def blocking_findings(self) -> list[ReviewFinding]:
        """Return findings that must be resolved before opening/approving."""
        return [f for f in self.findings if f.severity in ("blocker", "major")]

    def is_approved(self) -> bool:
        """True only when the verdict approves and zero blocker/major items exist."""
        return self.verdict == "approve" and not self.blocking_findings()


class RunnerConfig(BaseModel):
    """Configuration for invoking an external agent CLI."""

    model_config = ConfigDict(extra="forbid")

    backend: BackendName = "agy"
    model: str | None = None
    effort: str | None = None
    timeout_seconds: int = Field(default=1800, ge=1)
    sandbox: bool = False
    dangerously_skip_permissions: bool = False


class AgentInvocationResult(BaseModel):
    """Raw result of one CLI agent invocation."""

    model_config = ConfigDict(extra="forbid")

    backend: str
    command: list[str]
    returncode: int
    stdout: str
    stderr: str
    duration_seconds: float


class CheckResult(BaseModel):
    """Result of one deterministic verification command (lint-imports, pytest)."""

    model_config = ConfigDict(extra="forbid")

    name: str
    command: list[str]
    cwd: str
    returncode: int
    output: str

    @property
    def passed(self) -> bool:
        return self.returncode == 0


class RunState(BaseModel):
    """Persisted resumable state for one PR run under .agent-runs/<id>/state.json."""

    model_config = ConfigDict(extra="forbid")

    pr_id: str
    branch: str
    base: str
    worktree: str
    phase: Phase = "init"
    implement_attempts: int = 0
    review_round: int = 0
    last_verdict: ReviewVerdict | None = None
    pr_url: str | None = None
    error: str | None = None
    updated_at: str = Field(default_factory=utc_now_iso)

    def save(self, path: Path) -> None:
        self.updated_at = utc_now_iso()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> RunState:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))

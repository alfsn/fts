"""Pydantic domain models for the agent PR loop."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field, model_validator

BackendName = Literal["agy", "claude", "codex"]
EffortLevel = Literal["none", "low", "medium", "high", "xhigh", "max"]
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
    "blocked",
]


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class RoleOverride(BaseModel):
    """Partial per-role runner settings used in queue.yaml, PRs, and CLI flags."""

    model_config = ConfigDict(extra="forbid")

    backend: BackendName | None = None
    model: str | None = None
    effort: EffortLevel | None = None
    timeout_seconds: int | None = Field(default=None, ge=1)
    sandbox: bool | None = None
    dangerously_skip_permissions: bool | None = None


class RolesConfig(BaseModel):
    """Optional per-role overrides (implementer, reviewer, fixer)."""

    model_config = ConfigDict(extra="forbid")

    implementer: RoleOverride | None = None
    reviewer: RoleOverride | None = None
    fixer: RoleOverride | None = None


class RunnerConfig(BaseModel):
    """Fully resolved configuration for invoking an external agent CLI."""

    model_config = ConfigDict(extra="forbid")

    backend: BackendName = "agy"
    model: str | None = None
    effort: EffortLevel | None = None
    timeout_seconds: int = Field(default=1800, ge=1)
    sandbox: bool = False
    dangerously_skip_permissions: bool = False

    def describe(self) -> str:
        """Compact human-readable summary like `agy (model=..., effort=high)`."""
        details: list[str] = []
        if self.model:
            details.append(f"model={self.model}")
        if self.effort:
            details.append(f"effort={self.effort}")
        if not details:
            return self.backend
        return f"{self.backend} ({', '.join(details)})"


class ResolvedRoles(BaseModel):
    """Resolved runner configs for all three loop roles."""

    model_config = ConfigDict(extra="forbid")

    implementer: RunnerConfig
    reviewer: RunnerConfig
    fixer: RunnerConfig


def _apply_override(base: RunnerConfig, override: RoleOverride | None) -> RunnerConfig:
    if override is None:
        return base
    updates = {
        key: val for key, val in override.model_dump().items() if val is not None
    }
    return base.model_copy(update=updates)


def resolve_roles(
    *,
    defaults: RunnerConfig | None = None,
    queue_roles: RolesConfig | None = None,
    pr_roles: RolesConfig | None = None,
    cli_roles: RolesConfig | None = None,
) -> ResolvedRoles:
    """Resolve implementer/reviewer/fixer configs with precedence:

    defaults < queue_roles < pr_roles < cli_roles.
    `fixer` starts from the resolved `implementer` unless overridden.
    """
    base = defaults or RunnerConfig()

    impl = base
    rev = base
    for layer in (queue_roles, pr_roles, cli_roles):
        if layer is None:
            continue
        impl = _apply_override(impl, layer.implementer)
        rev = _apply_override(rev, layer.reviewer)

    fix = impl
    for layer in (queue_roles, pr_roles, cli_roles):
        if layer is None:
            continue
        fix = _apply_override(fix, layer.fixer)

    return ResolvedRoles(implementer=impl, reviewer=rev, fixer=fix)


class PRSpec(BaseModel):
    """Declarative specification for one PR in the queue."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    branch: str = Field(..., min_length=1)
    depends_on: list[str] = Field(default_factory=list)
    base: str | None = None
    plan: str = Field(..., min_length=1)
    notes: str = ""
    verify_extra: list[str] = Field(default_factory=list)
    roles: RolesConfig = Field(default_factory=RolesConfig)
    enabled: bool = True

    def effective_base(self) -> str:
        """Return resolved base branch (defaults to 'main' if standalone)."""
        return self.base or "main"

    def plan_file_path(self) -> Path:
        """Return the plan markdown path without any #anchor fragment."""
        return Path(self.plan.split("#", 1)[0])


class QueueConfig(BaseModel):
    """Top-level PR queue file schema with DAG validation."""

    model_config = ConfigDict(extra="forbid")

    max_parallel: int = Field(default=1, ge=1)
    roles: RolesConfig = Field(default_factory=RolesConfig)
    prs: list[PRSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_dag_and_resolve_bases(self) -> QueueConfig:
        by_id: dict[str, PRSpec] = {}
        seen_branches: set[str] = set()
        for pr in self.prs:
            if pr.id in by_id:
                raise ValueError(f"Duplicate PR id in queue: {pr.id!r}")
            if pr.branch in seen_branches:
                raise ValueError(f"Duplicate branch in queue: {pr.branch!r}")
            by_id[pr.id] = pr
            seen_branches.add(pr.branch)

        for pr in self.prs:
            if len(set(pr.depends_on)) != len(pr.depends_on):
                raise ValueError(
                    f"PR {pr.id!r} has duplicate entries in depends_on: "
                    f"{pr.depends_on!r}"
                )
            for dep in pr.depends_on:
                if dep == pr.id:
                    raise ValueError(f"PR {pr.id!r} cannot depend on itself.")
                if dep not in by_id:
                    raise ValueError(f"PR {pr.id!r} depends on unknown PR id {dep!r}.")
            if pr.base is None:
                if len(pr.depends_on) == 0:
                    pr.base = "main"
                elif len(pr.depends_on) == 1:
                    pr.base = by_id[pr.depends_on[0]].branch
                else:
                    raise ValueError(
                        f"PR {pr.id!r} has multiple depends_on ({pr.depends_on}); "
                        f"set an explicit `base:` branch."
                    )

        # Cycle check via 3-color DFS.
        visiting: set[str] = set()
        visited: set[str] = set()

        def dfs(node_id: str, trail: list[str]) -> None:
            if node_id in visited:
                return
            if node_id in visiting:
                cycle = " -> ".join([*trail, node_id])
                raise ValueError(f"Dependency cycle detected in queue: {cycle}")
            visiting.add(node_id)
            for dep in by_id[node_id].depends_on:
                dfs(dep, [*trail, node_id])
            visiting.remove(node_id)
            visited.add(node_id)

        for pr in self.prs:
            dfs(pr.id, [])

        return self


def compute_execution_waves(prs: list[PRSpec]) -> list[list[PRSpec]]:
    """Group PRs into topological waves; PRs within a wave can run in parallel."""
    selected_ids = {pr.id for pr in prs}
    remaining = list(prs)
    done_ids: set[str] = set()
    waves: list[list[PRSpec]] = []

    while remaining:
        wave = [
            pr
            for pr in remaining
            if all(dep in done_ids for dep in pr.depends_on if dep in selected_ids)
        ]
        if not wave:
            stuck = ", ".join(pr.id for pr in remaining)
            raise ValueError(f"Cannot compute execution waves (cycle?): {stuck}")
        waves.append(wave)
        done_ids.update(pr.id for pr in wave)
        remaining = [pr for pr in remaining if pr.id not in done_ids]

    return waves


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

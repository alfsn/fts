"""Unit tests for the CLI-agnostic agent PR loop."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from scripts.agent_loop.models import (
    AgentInvocationResult,
    CheckResult,
    PRSpec,
    QueueConfig,
    ReviewFinding,
    ReviewVerdict,
    RoleOverride,
    RolesConfig,
    RunnerConfig,
    RunState,
    load_queue,
    resolve_roles,
)
from scripts.agent_loop.orchestrator import LoopOptions, Orchestrator, main
from scripts.agent_loop.runners import (
    StructuredOutputError,
    build_command,
    extract_structured_output,
)


def _pr(pr_id: str = "P1", branch: str = "feat/p1", base: str = "main") -> PRSpec:
    return PRSpec(
        id=pr_id,
        title=f"Title for {pr_id}",
        branch=branch,
        base=base,
        plan="docs/plans/targets-and-positions.md#p1-design-position-policy",
    )


def _check(name: str, passed: bool = True, output: str = "ok") -> CheckResult:
    return CheckResult(
        name=name,
        command=["uv", "run", name],
        cwd="/tmp/wt",
        returncode=0 if passed else 1,
        output=output,
    )


class FakeRunner:
    """Scripted stand-in for SubprocessAgentRunner."""

    def __init__(self, responses: list[AgentInvocationResult]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def run(
        self,
        config: RunnerConfig,
        prompt: str,
        *,
        cwd: Path,
        env: dict[str, str],
        readonly: bool,
        schema_path: Path | None = None,
        output_file: Path | None = None,
    ) -> AgentInvocationResult:
        self.calls.append(
            {
                "backend": config.backend,
                "model": config.model,
                "effort": config.effort,
                "prompt": prompt,
                "cwd": cwd,
                "env": env,
                "readonly": readonly,
                "schema_path": schema_path,
                "output_file": output_file,
            }
        )
        assert self._responses, f"Unexpected extra agent call #{len(self.calls)}"
        return self._responses.pop(0)


class FakeVerifier:
    """Scripted stand-in for SubprocessVerifier."""

    def __init__(self, batches: list[list[CheckResult]]) -> None:
        self._batches = list(batches)
        self.calls = 0

    def run_all(
        self,
        worktree: Path,
        pr: PRSpec,
        *,
        env: dict[str, str],
    ) -> list[CheckResult]:
        self.calls += 1
        assert self._batches, f"Unexpected extra verify call #{self.calls}"
        return self._batches.pop(0)


class FakeGitOps:
    """In-memory stand-in for SubprocessGitOps."""

    def __init__(
        self,
        *,
        commits_ahead: bool = True,
        dirty_status: str = "",
        pr_url: str = "https://github.com/example/fts/pull/99",
    ) -> None:
        self.commits_ahead = commits_ahead
        self.dirty_status = dirty_status
        self.pr_url = pr_url
        self.created_prs: list[tuple[str, bool, str]] = []

    def worktree_path(self, repo_root: Path, pr: PRSpec) -> Path:
        return repo_root / "worktrees" / pr.id.lower()

    def ensure_worktree(
        self,
        repo_root: Path,
        worktree: Path,
        pr: PRSpec,
        *,
        env: dict[str, str],
    ) -> None:
        worktree.mkdir(parents=True, exist_ok=True)

    def has_commits_ahead(self, worktree: Path, base: str) -> bool:
        return self.commits_ahead

    def working_tree_status(self, worktree: Path) -> str:
        return self.dirty_status

    def diff_stat(self, worktree: Path, base: str) -> str:
        return " 2 files changed, 42 insertions(+)"

    def commit_log(self, worktree: Path, base: str) -> str:
        return "abc1234 feat: implement feature"

    def push_and_create_pr(
        self,
        worktree: Path,
        pr: PRSpec,
        body_file: Path,
        *,
        draft: bool,
    ) -> str:
        self.created_prs.append(
            (pr.branch, draft, body_file.read_text(encoding="utf-8"))
        )
        return self.pr_url


def _agent_ok(stdout: str = "done", backend: str = "agy") -> AgentInvocationResult:
    return AgentInvocationResult(
        backend=backend,
        command=[backend, "-p", "..."],
        returncode=0,
        stdout=stdout,
        stderr="",
        duration_seconds=1.2,
    )


class TestModels:
    def test_queue_rejects_unknown_fields_and_duplicates(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError):
            PRSpec(
                id="P1",
                title="T",
                branch="feat/p1",
                plan="docs/plans/x.md",
                unknown_field=123,  # type: ignore[call-arg]
            )

        with pytest.raises(ValidationError, match="Duplicate PR id"):
            QueueConfig(prs=[_pr("P1", "feat/a"), _pr("P1", "feat/b")])

        with pytest.raises(ValidationError, match="Duplicate branch"):
            QueueConfig(prs=[_pr("P1", "feat/same"), _pr("P2", "feat/same")])

        qfile = tmp_path / "queue.yaml"
        qfile.write_text(
            "prs:\n"
            "  - id: P1\n"
            "    title: Position policy\n"
            "    branch: feat/p1\n"
            "    plan: docs/plans/targets-and-positions.md#p1\n",
            encoding="utf-8",
        )
        loaded = load_queue(qfile)
        assert len(loaded.prs) == 1
        assert loaded.prs[0].plan_file_path() == Path(
            "docs/plans/targets-and-positions.md"
        )

    def test_review_verdict_approval_blocks_on_major_or_blocker(self) -> None:
        minor = ReviewFinding(
            severity="minor",
            file="a.py",
            line=10,
            issue="Nit",
            required_fix="Optional cleanup",
        )
        major = ReviewFinding(
            severity="major",
            file="b.py",
            line=20,
            issue="Missing extra=forbid",
            required_fix="Add ConfigDict(extra='forbid')",
        )
        assert ReviewVerdict(
            verdict="approve", summary="Clean", findings=[minor]
        ).is_approved()
        # Even if model says "approve", a major/blocker finding blocks approval.
        assert not ReviewVerdict(
            verdict="approve", summary="Oops", findings=[major]
        ).is_approved()
        assert not ReviewVerdict(
            verdict="request_changes", summary="Fix", findings=[minor]
        ).is_approved()

    def test_role_resolution_precedence_and_fixer_inheritance(self) -> None:
        resolved = resolve_roles(
            defaults=RunnerConfig(backend="agy", timeout_seconds=1200),
            queue_roles=RolesConfig(
                implementer=RoleOverride(model="neon", effort="high"),
                reviewer=RoleOverride(backend="claude", model="opus", effort="xhigh"),
            ),
            pr_roles=RolesConfig(
                implementer=RoleOverride(model="hydrogen", effort="low"),
                reviewer=RoleOverride(effort="max"),
            ),
            cli_roles=RolesConfig(
                fixer=RoleOverride(model="flash", effort="medium"),
            ),
        )
        assert resolved.implementer.backend == "agy"
        assert resolved.implementer.model == "hydrogen"
        assert resolved.implementer.effort == "low"
        assert resolved.reviewer.backend == "claude"
        assert resolved.reviewer.model == "opus"
        assert resolved.reviewer.effort == "max"
        # Fixer inherits implementer backend, overrides model/effort.
        assert resolved.fixer.backend == "agy"
        assert resolved.fixer.model == "flash"
        assert resolved.fixer.effort == "medium"

        # Without fixer override, fixer inherits implementer's model & effort.
        inherited = resolve_roles(
            queue_roles=RolesConfig(
                implementer=RoleOverride(model="neon", effort="high"),
            )
        )
        assert inherited.fixer.model == "neon"
        assert inherited.fixer.effort == "high"

        # Invalid effort string is rejected by Pydantic.
        with pytest.raises(ValidationError):
            RoleOverride(effort="turbo")  # type: ignore[arg-type]

    def test_run_state_round_trip(self, tmp_path: Path) -> None:
        state_file = tmp_path / "state.json"
        state = RunState(
            pr_id="P1",
            branch="feat/p1",
            base="main",
            worktree="/tmp/wt",
            phase="review",
            review_round=1,
        )
        state.save(state_file)
        loaded = RunState.load(state_file)
        assert loaded.pr_id == "P1"
        assert loaded.phase == "review"
        assert loaded.review_round == 1


class TestRunners:
    def test_build_commands_for_all_backends(self, tmp_path: Path) -> None:
        schema = tmp_path / "schema.json"
        schema.write_text('{"type": "object"}', encoding="utf-8")
        out_file = tmp_path / "out.json"

        agy_cmd = build_command(
            RunnerConfig(
                backend="agy",
                model="gemini",
                effort="high",
                timeout_seconds=600,
                sandbox=True,
                dangerously_skip_permissions=True,
            ),
            "hello",
            readonly=True,
            schema_path=schema,
        )
        assert agy_cmd[:5] == ["agy", "-p", "hello", "--output-format", "json"]
        assert "--mode" in agy_cmd and agy_cmd[agy_cmd.index("--mode") + 1] == "plan"
        assert "--json-schema" in agy_cmd and str(schema) in agy_cmd
        assert "--sandbox" in agy_cmd
        assert "--dangerously-skip-permissions" in agy_cmd

        claude_cmd = build_command(
            RunnerConfig(backend="claude", model="sonnet", effort="high"),
            "hello",
            readonly=False,
            schema_path=schema,
        )
        assert claude_cmd[:5] == ["claude", "-p", "hello", "--output-format", "json"]
        assert claude_cmd[claude_cmd.index("--permission-mode") + 1] == "acceptEdits"
        assert claude_cmd[claude_cmd.index("--effort") + 1] == "high"
        # Claude expects the schema JSON string inline.
        assert claude_cmd[claude_cmd.index("--json-schema") + 1] == '{"type": "object"}'

        codex_cmd = build_command(
            RunnerConfig(backend="codex", effort="medium"),
            "hello",
            readonly=True,
            schema_path=schema,
            output_file=out_file,
        )
        assert codex_cmd[:3] == ["codex", "exec", "hello"]
        assert codex_cmd[codex_cmd.index("--sandbox") + 1] == "read-only"
        assert "--output-schema" in codex_cmd and str(schema) in codex_cmd
        assert "--output-last-message" in codex_cmd and str(out_file) in codex_cmd
        assert "model_reasoning_effort=medium" in codex_cmd

    def test_extract_structured_output_variants(self) -> None:
        payload = {"verdict": "approve", "summary": "Looks solid.", "findings": []}

        # 1. Direct JSON
        v1 = extract_structured_output(json.dumps(payload), ReviewVerdict)
        assert v1.is_approved()

        # 2. Claude JSON envelope (`structured_output`)
        claude_env = json.dumps({"type": "result", "structured_output": payload})
        v2 = extract_structured_output(claude_env, ReviewVerdict)
        assert v2.is_approved()

        # 3. Text envelope with markdown-fenced JSON
        fenced = json.dumps(
            {"result": f"Here is the review:\n```json\n{json.dumps(payload)}\n```"}
        )
        v3 = extract_structured_output(fenced, ReviewVerdict)
        assert v3.is_approved()

        # 4. NDJSON stream ending in envelope
        ndjson = '{"type":"progress"}\n' + json.dumps({"response": payload})
        v4 = extract_structured_output(ndjson, ReviewVerdict)
        assert v4.is_approved()

        # 5. Unparseable output raises
        with pytest.raises(StructuredOutputError):
            extract_structured_output("just prose without json", ReviewVerdict)


class TestOrchestrator:
    def _options(self, tmp_path: Path, **overrides: Any) -> LoopOptions:
        defaults: dict[str, Any] = {
            "repo_root": tmp_path,
            "runs_dir": tmp_path / ".agent-runs",
            "queue_roles": RolesConfig(
                implementer=RoleOverride(backend="agy", model="neon", effort="high"),
                reviewer=RoleOverride(backend="claude", model="opus", effort="xhigh"),
                fixer=RoleOverride(backend="agy", model="hydrogen", effort="low"),
            ),
            "max_ci_retries": 1,
            "max_review_rounds": 2,
            "open_pr": True,
            "draft_pr": True,
        }
        defaults.update(overrides)
        return LoopOptions(**defaults)

    def test_happy_path_cross_cli_opens_draft_pr(self, tmp_path: Path) -> None:
        approve_json = json.dumps(
            {
                "structured_output": {
                    "verdict": "approve",
                    "summary": "All invariants hold.",
                    "findings": [
                        {
                            "severity": "minor",
                            "file": "x.py",
                            "line": 5,
                            "issue": "Docstring typo",
                            "required_fix": "Optional",
                        }
                    ],
                }
            }
        )
        runner = FakeRunner(
            [
                _agent_ok("implemented", backend="agy"),
                _agent_ok(approve_json, backend="claude"),
            ]
        )
        verifier = FakeVerifier([[_check("lint-imports"), _check("pytest-packages")]])
        git_ops = FakeGitOps()

        orch = Orchestrator(
            self._options(tmp_path),
            runner=runner,
            verifier=verifier,
            git_ops=git_ops,
        )
        state = orch.run_pr(_pr("P1"))

        assert state.phase == "done"
        assert state.review_round == 1
        assert state.pr_url == git_ops.pr_url
        assert len(runner.calls) == 2
        assert runner.calls[0]["backend"] == "agy" and not runner.calls[0]["readonly"]
        assert (
            runner.calls[0]["model"] == "neon" and runner.calls[0]["effort"] == "high"
        )
        assert runner.calls[1]["backend"] == "claude" and runner.calls[1]["readonly"]
        assert (
            runner.calls[1]["model"] == "opus" and runner.calls[1]["effort"] == "xhigh"
        )
        assert len(git_ops.created_prs) == 1
        branch, draft, body = git_ops.created_prs[0]
        assert branch == "feat/p1" and draft is True
        assert "All invariants hold." in body
        assert "lint-imports" in body

        # Re-running skips already-done PR without invoking agents again.
        state2 = orch.run_pr(_pr("P1"))
        assert state2.phase == "done"
        assert len(runner.calls) == 2

    def test_ci_retry_then_review_fix_cycle(self, tmp_path: Path) -> None:
        reject_r1 = json.dumps(
            {
                "verdict": "request_changes",
                "summary": "Found NaN fallback bug.",
                "findings": [
                    {
                        "severity": "blocker",
                        "file": "packages/quant_core/x.py",
                        "line": 42,
                        "issue": "Returns 0.0 instead of NaN",
                        "required_fix": "Return float('nan')",
                    },
                    {
                        "severity": "minor",
                        "file": "packages/quant_core/x.py",
                        "line": 1,
                        "issue": "Nitpick",
                        "required_fix": "Ignore",
                    },
                ],
            }
        )
        approve_r2 = json.dumps(
            {"verdict": "approve", "summary": "Fixed cleanly.", "findings": []}
        )

        runner = FakeRunner(
            [
                _agent_ok("initial impl"),
                _agent_ok("ci fix"),
                _agent_ok(reject_r1, backend="claude"),
                _agent_ok("review fix"),
                _agent_ok(approve_r2, backend="claude"),
            ]
        )
        verifier = FakeVerifier(
            [
                [_check("pytest-packages", passed=False, output="AssertionError")],
                [_check("pytest-packages", passed=True)],
                [_check("pytest-packages", passed=True)],
            ]
        )
        git_ops = FakeGitOps()

        orch = Orchestrator(
            self._options(tmp_path),
            runner=runner,
            verifier=verifier,
            git_ops=git_ops,
        )
        state = orch.run_pr(_pr("P1"))

        assert state.phase == "done"
        assert state.review_round == 2
        # Verify the review-fix prompt included only the blocker, not the minor nit.
        fix_prompt = runner.calls[3]["prompt"]
        assert "Returns 0.0 instead of NaN" in fix_prompt
        assert "Nitpick" not in fix_prompt

    def test_exhausted_review_rounds_marks_needs_human_and_halts_queue(
        self, tmp_path: Path
    ) -> None:
        reject = json.dumps(
            {
                "verdict": "request_changes",
                "summary": "Still broken.",
                "findings": [
                    {
                        "severity": "major",
                        "file": "a.py",
                        "line": 3,
                        "issue": "Missing guard",
                        "required_fix": "Add import-linter contract",
                    }
                ],
            }
        )
        runner = FakeRunner(
            [
                _agent_ok("impl"),
                _agent_ok(reject, backend="claude"),
                _agent_ok("attempted fix"),
                _agent_ok(reject, backend="claude"),
            ]
        )
        verifier = FakeVerifier([[_check("lint-imports")], [_check("lint-imports")]])
        git_ops = FakeGitOps()

        orch = Orchestrator(
            self._options(tmp_path, max_review_rounds=2, stop_on_failure=True),
            runner=runner,
            verifier=verifier,
            git_ops=git_ops,
        )
        states = orch.run_queue([_pr("P1", "feat/p1"), _pr("P2", "feat/p2")])

        assert len(states) == 1
        assert states[0].phase == "needs_human"
        assert states[0].review_round == 2
        assert git_ops.created_prs == []
        body_path = tmp_path / ".agent-runs" / "P1" / "pr_body.md"
        assert body_path.exists()
        assert "Missing guard" in body_path.read_text(encoding="utf-8")

    def test_dirty_worktree_blocks_before_review(self, tmp_path: Path) -> None:
        runner = FakeRunner([_agent_ok("impl")])
        verifier = FakeVerifier([[_check("lint-imports")]])
        git_ops = FakeGitOps(dirty_status=" M leftover.py")

        orch = Orchestrator(
            self._options(tmp_path),
            runner=runner,
            verifier=verifier,
            git_ops=git_ops,
        )
        state = orch.run_pr(_pr("P1"))
        assert state.phase == "needs_human"
        assert "uncommitted changes" in (state.error or "")
        assert len(runner.calls) == 1

    def test_cli_dry_run_validates_example_queue(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        rc = main(
            [
                "--queue",
                "scripts/agent_loop/queue.example.yaml",
                "--implementer",
                "agy",
                "--implementer-model",
                "neon",
                "--implementer-effort",
                "high",
                "--reviewer",
                "claude",
                "--reviewer-model",
                "opus",
                "--reviewer-effort",
                "max",
                "--fixer-model",
                "hydrogen",
                "--fixer-effort",
                "low",
                "--dry-run",
            ]
        )
        captured = capsys.readouterr()
        assert rc == 0
        assert "P1: Position policy" in captured.out
        assert "implementer: agy (model=neon, effort=high)" in captured.out
        assert "reviewer:    claude (model=opus, effort=max)" in captured.out
        assert "fixer:       agy (model=hydrogen, effort=low)" in captured.out

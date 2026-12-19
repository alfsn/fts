"""Orchestrator state machine and CLI entry point for the PR agent loop."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from scripts.agent_loop.git_ops import GitOps, SubprocessGitOps
from scripts.agent_loop.models import (
    AgentInvocationResult,
    CheckResult,
    PRSpec,
    ResolvedRoles,
    ReviewVerdict,
    RoleOverride,
    RolesConfig,
    RunnerConfig,
    RunState,
    load_queue,
    resolve_roles,
)
from scripts.agent_loop.runners import (
    AgentRunner,
    StructuredOutputError,
    SubprocessAgentRunner,
    build_command,
    extract_structured_output,
)
from scripts.agent_loop.verify import (
    SubprocessVerifier,
    Verifier,
    all_passed,
    format_failures,
    format_summary_table,
)

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
_EFFORT_CHOICES = ("none", "low", "medium", "high", "xhigh", "max")


class LoopOptions(BaseModel):
    """Runtime configuration for the orchestrator."""

    model_config = ConfigDict(extra="forbid")

    repo_root: Path
    runs_dir: Path
    defaults: RunnerConfig = Field(default_factory=RunnerConfig)
    queue_roles: RolesConfig = Field(default_factory=RolesConfig)
    cli_roles: RolesConfig = Field(default_factory=RolesConfig)
    max_ci_retries: int = Field(default=2, ge=0)
    max_review_rounds: int = Field(default=2, ge=1)
    open_pr: bool = True
    draft_pr: bool = True
    force: bool = False
    stop_on_failure: bool = True

    def roles_for(self, pr: PRSpec) -> ResolvedRoles:
        """Resolve effective implementer/reviewer/fixer configs for one PR."""
        return resolve_roles(
            defaults=self.defaults,
            queue_roles=self.queue_roles,
            pr_roles=pr.roles,
            cli_roles=self.cli_roles,
        )


def render_prompt(template_name: str, replacements: dict[str, str]) -> str:
    """Load a prompt template from prompts/ and apply safe literal substitutions."""
    text = (PROMPTS_DIR / template_name).read_text(encoding="utf-8")
    for key, value in replacements.items():
        text = text.replace("{{" + key + "}}", value)
    return text


def shared_cache_env(repo_root: Path) -> dict[str, str]:
    """Return environment overrides so worktrees share the root market_cache.db."""
    existing = os.environ.get("MARKET_CACHE_URL")
    if existing:
        return {"MARKET_CACHE_URL": existing}
    cache_path = (repo_root / "market_cache.db").resolve()
    return {"MARKET_CACHE_URL": f"sqlite:///{cache_path}"}


def _write_log(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _format_agent_log(res: AgentInvocationResult) -> str:
    return (
        f"backend: {res.backend}\n"
        f"returncode: {res.returncode}\n"
        f"duration_seconds: {res.duration_seconds}\n"
        f"--- stdout ---\n{res.stdout}\n"
        f"--- stderr ---\n{res.stderr}\n"
    )


def _format_ci_log(results: list[CheckResult]) -> str:
    parts: list[str] = []
    for res in results:
        parts.append(
            f"=== {res.name} (exit {res.returncode}) ===\n"
            f"cwd: {res.cwd}\n"
            f"cmd: {' '.join(res.command)}\n\n"
            f"{res.output}\n"
        )
    return "\n".join(parts)


class Orchestrator:
    """Runs PRs through implement -> verify -> adversarial review -> fix -> PR."""

    def __init__(
        self,
        options: LoopOptions,
        *,
        runner: AgentRunner | None = None,
        verifier: Verifier | None = None,
        git_ops: GitOps | None = None,
    ) -> None:
        self.options = options
        self.runner: AgentRunner = runner or SubprocessAgentRunner()
        self.verifier: Verifier = verifier or SubprocessVerifier()
        self.git_ops: GitOps = git_ops or SubprocessGitOps()

    def _run_dir(self, pr: PRSpec) -> Path:
        return self.options.runs_dir / pr.id

    def _state_path(self, pr: PRSpec) -> Path:
        return self._run_dir(pr) / "state.json"

    def _ensure_schema_file(self, run_dir: Path) -> Path:
        schema_path = run_dir / "review_schema.json"
        schema_path.parent.mkdir(parents=True, exist_ok=True)
        schema = ReviewVerdict.model_json_schema()
        schema_path.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")
        return schema_path

    def _write_pr_body(
        self,
        run_dir: Path,
        pr: PRSpec,
        roles: ResolvedRoles,
        worktree: Path,
        state: RunState,
        last_checks: list[CheckResult],
    ) -> Path:
        commits = self.git_ops.commit_log(worktree, pr.base)
        sections = [
            f"## {pr.id}: {pr.title}",
            "",
            f"- **Plan:** `{pr.plan}`",
            f"- **Base branch:** `{pr.base}`",
            f"- **Implementer:** `{roles.implementer.describe()}`",
            f"- **Adversarial reviewer:** `{roles.reviewer.describe()}`",
            f"- **Fixer:** `{roles.fixer.describe()}`",
            f"- **Review rounds completed:** {state.review_round}",
            "",
        ]
        if commits:
            sections.extend(["### Commits", "```", commits, "```", ""])

        if last_checks:
            sections.extend(
                ["### Verification", "", format_summary_table(last_checks), ""]
            )

        if state.last_verdict is not None:
            verdict = state.last_verdict
            sections.extend(
                [
                    "### Adversarial Review Summary",
                    "",
                    f"**Verdict:** `{verdict.verdict}` — {verdict.summary}",
                    "",
                ]
            )
            if verdict.findings:
                for f in verdict.findings:
                    loc = f"`{f.file}:{f.line}`" if f.line else f"`{f.file}`"
                    sections.append(
                        f"- **[{f.severity.upper()}]** {loc}: {f.issue} "
                        f"*(Fix: {f.required_fix})*"
                    )
                sections.append("")

        if state.error:
            sections.extend(["### Attention Needed", "", state.error, ""])

        body_path = run_dir / "pr_body.md"
        _write_log(body_path, "\n".join(sections))
        return body_path

    def _verify_with_retries(
        self,
        pr: PRSpec,
        worktree: Path,
        run_dir: Path,
        env: dict[str, str],
        *,
        stage_label: str,
        fixer_config: RunnerConfig,
    ) -> tuple[bool, list[CheckResult]]:
        checks = self.verifier.run_all(worktree, pr, env=env)
        _write_log(run_dir / f"ci_{stage_label}_0.log", _format_ci_log(checks))
        if all_passed(checks):
            return True, checks

        for attempt in range(1, self.options.max_ci_retries + 1):
            prompt = render_prompt(
                "fix.md",
                {
                    "PR_ID": pr.id,
                    "PR_TITLE": pr.title,
                    "PLAN_REF": pr.plan,
                    "BASE_BRANCH": pr.base,
                    "FEEDBACK_KIND": "CI verification failures",
                    "FEEDBACK_BODY": format_failures(checks),
                },
            )
            res = self.runner.run(
                fixer_config,
                prompt,
                cwd=worktree,
                env=env,
                readonly=False,
            )
            _write_log(
                run_dir / f"ci_fix_{stage_label}_{attempt}.log",
                _format_agent_log(res),
            )
            checks = self.verifier.run_all(worktree, pr, env=env)
            _write_log(
                run_dir / f"ci_{stage_label}_{attempt}.log", _format_ci_log(checks)
            )
            if all_passed(checks):
                return True, checks

        return False, checks

    def _fail_needs_human(
        self,
        pr: PRSpec,
        roles: ResolvedRoles,
        worktree: Path,
        run_dir: Path,
        state: RunState,
        checks: list[CheckResult],
        reason: str,
    ) -> RunState:
        state.phase = "needs_human"
        state.error = reason
        state.save(self._state_path(pr))
        self._write_pr_body(run_dir, pr, roles, worktree, state, checks)
        print(f"[{pr.id}] NEEDS HUMAN: {reason}", file=sys.stderr)
        return state

    def run_pr(self, pr: PRSpec) -> RunState:
        """Execute (or resume) the full lifecycle for a single PR."""
        run_dir = self._run_dir(pr)
        state_path = self._state_path(pr)
        worktree = self.git_ops.worktree_path(self.options.repo_root, pr)
        env = shared_cache_env(self.options.repo_root)
        roles = self.options.roles_for(pr)

        if state_path.exists() and not self.options.force:
            state = RunState.load(state_path)
            if state.phase == "done":
                print(f"[{pr.id}] Already done ({state.pr_url or 'no-pr'}); skipping.")
                return state
            if state.phase == "needs_human":
                print(
                    f"[{pr.id}] Previously stopped with needs_human ({state.error}). "
                    f"Use --force to restart or edit {state_path}."
                )
                return state
        else:
            state = RunState(
                pr_id=pr.id,
                branch=pr.branch,
                base=pr.base,
                worktree=str(worktree),
                phase="init",
            )

        schema_path = self._ensure_schema_file(run_dir)
        self.git_ops.ensure_worktree(self.options.repo_root, worktree, pr, env=env)
        state.worktree = str(worktree)
        state.save(state_path)

        last_checks: list[CheckResult] = []

        # 1. Implement
        if state.phase in ("init", "implement"):
            state.phase = "implement"
            state.implement_attempts += 1
            state.save(state_path)
            print(
                f"[{pr.id}] Implementing with {roles.implementer.describe()} "
                f"in {worktree}..."
            )
            prompt = render_prompt(
                "implement.md",
                {
                    "PR_ID": pr.id,
                    "PR_TITLE": pr.title,
                    "PLAN_REF": pr.plan,
                    "BASE_BRANCH": pr.base,
                    "NOTES": pr.notes or "(none)",
                },
            )
            res = self.runner.run(
                roles.implementer,
                prompt,
                cwd=worktree,
                env=env,
                readonly=False,
            )
            _write_log(
                run_dir / f"implement_attempt_{state.implement_attempts}.log",
                _format_agent_log(res),
            )
            if res.returncode != 0:
                return self._fail_needs_human(
                    pr,
                    roles,
                    worktree,
                    run_dir,
                    state,
                    last_checks,
                    f"Implementer CLI exited with code {res.returncode}.",
                )
            state.phase = "verify"
            state.save(state_path)

        # 2. Deterministic CI verification
        if state.phase == "verify":
            print(f"[{pr.id}] Running deterministic verification suite...")
            passed, last_checks = self._verify_with_retries(
                pr,
                worktree,
                run_dir,
                env,
                stage_label="initial",
                fixer_config=roles.fixer,
            )
            if not passed:
                return self._fail_needs_human(
                    pr,
                    roles,
                    worktree,
                    run_dir,
                    state,
                    last_checks,
                    "CI verification still failing after max_ci_retries.",
                )

            if not self.git_ops.has_commits_ahead(worktree, pr.base):
                return self._fail_needs_human(
                    pr,
                    roles,
                    worktree,
                    run_dir,
                    state,
                    last_checks,
                    f"No commits ahead of {pr.base!r}; nothing to review or open a PR.",
                )

            dirty = self.git_ops.working_tree_status(worktree)
            if dirty:
                return self._fail_needs_human(
                    pr,
                    roles,
                    worktree,
                    run_dir,
                    state,
                    last_checks,
                    f"Working tree has uncommitted changes after implementation:\n"
                    f"{dirty}",
                )

            state.phase = "review"
            state.save(state_path)

        # 3. Adversarial review <-> Fix loop
        while state.phase in ("review", "fix"):
            if state.phase == "review":
                if state.review_round >= self.options.max_review_rounds:
                    return self._fail_needs_human(
                        pr,
                        roles,
                        worktree,
                        run_dir,
                        state,
                        last_checks,
                        f"Adversarial review did not approve within "
                        f"{self.options.max_review_rounds} round(s).",
                    )
                state.review_round += 1
                state.save(state_path)
                print(
                    f"[{pr.id}] Adversarial review round {state.review_round}/"
                    f"{self.options.max_review_rounds} "
                    f"with {roles.reviewer.describe()}..."
                )
                diff_stat = self.git_ops.diff_stat(worktree, pr.base)
                commit_log = self.git_ops.commit_log(worktree, pr.base)
                prompt = render_prompt(
                    "review.md",
                    {
                        "PR_ID": pr.id,
                        "PR_TITLE": pr.title,
                        "PLAN_REF": pr.plan,
                        "BASE_BRANCH": pr.base,
                        "DIFF_STAT": diff_stat or "(no diff stat)",
                        "COMMIT_LOG": commit_log or "(no commits)",
                    },
                )
                output_file = run_dir / f"review_round_{state.review_round}_msg.json"
                res = self.runner.run(
                    roles.reviewer,
                    prompt,
                    cwd=worktree,
                    env=env,
                    readonly=True,
                    schema_path=schema_path,
                    output_file=output_file,
                )
                _write_log(
                    run_dir / f"review_round_{state.review_round}_raw.log",
                    _format_agent_log(res),
                )
                if res.returncode != 0:
                    return self._fail_needs_human(
                        pr,
                        roles,
                        worktree,
                        run_dir,
                        state,
                        last_checks,
                        f"Reviewer CLI exited with code {res.returncode}.",
                    )
                try:
                    verdict = extract_structured_output(res.stdout, ReviewVerdict)
                except StructuredOutputError as exc:
                    return self._fail_needs_human(
                        pr,
                        roles,
                        worktree,
                        run_dir,
                        state,
                        last_checks,
                        f"Failed to parse reviewer verdict: {exc}",
                    )

                _write_log(
                    run_dir / f"review_round_{state.review_round}.json",
                    verdict.model_dump_json(indent=2) + "\n",
                )
                state.last_verdict = verdict
                state.save(state_path)

                if verdict.is_approved():
                    print(f"[{pr.id}] Review APPROVED on round {state.review_round}.")
                    state.phase = "pr"
                    state.save(state_path)
                    break

                if state.review_round >= self.options.max_review_rounds:
                    blockers = len(verdict.blocking_findings())
                    return self._fail_needs_human(
                        pr,
                        roles,
                        worktree,
                        run_dir,
                        state,
                        last_checks,
                        f"Adversarial review still has {blockers} blocking finding(s) "
                        f"after round {state.review_round}.",
                    )

                state.phase = "fix"
                state.save(state_path)

            if state.phase == "fix":
                assert state.last_verdict is not None
                blocking = state.last_verdict.blocking_findings()
                findings_json = json.dumps([f.model_dump() for f in blocking], indent=2)
                print(
                    f"[{pr.id}] Fixing {len(blocking)} blocking finding(s) "
                    f"with {roles.fixer.describe()}..."
                )
                prompt = render_prompt(
                    "fix.md",
                    {
                        "PR_ID": pr.id,
                        "PR_TITLE": pr.title,
                        "PLAN_REF": pr.plan,
                        "BASE_BRANCH": pr.base,
                        "FEEDBACK_KIND": "Adversarial review findings (blocker/major)",
                        "FEEDBACK_BODY": f"```json\n{findings_json}\n```",
                    },
                )
                res = self.runner.run(
                    roles.fixer,
                    prompt,
                    cwd=worktree,
                    env=env,
                    readonly=False,
                )
                _write_log(
                    run_dir / f"fix_round_{state.review_round}.log",
                    _format_agent_log(res),
                )
                if res.returncode != 0:
                    return self._fail_needs_human(
                        pr,
                        roles,
                        worktree,
                        run_dir,
                        state,
                        last_checks,
                        f"Fixer CLI exited with code {res.returncode}.",
                    )

                passed, last_checks = self._verify_with_retries(
                    pr,
                    worktree,
                    run_dir,
                    env,
                    stage_label=f"review_{state.review_round}",
                    fixer_config=roles.fixer,
                )
                if not passed:
                    return self._fail_needs_human(
                        pr,
                        roles,
                        worktree,
                        run_dir,
                        state,
                        last_checks,
                        f"CI verification failed after review fix round "
                        f"{state.review_round}.",
                    )

                dirty = self.git_ops.working_tree_status(worktree)
                if dirty:
                    return self._fail_needs_human(
                        pr,
                        roles,
                        worktree,
                        run_dir,
                        state,
                        last_checks,
                        f"Working tree dirty after fix round "
                        f"{state.review_round}:\n{dirty}",
                    )

                state.phase = "review"
                state.save(state_path)

        # 4. Open PR (or finish locally with --no-pr)
        if state.phase == "pr":
            body_path = self._write_pr_body(
                run_dir, pr, roles, worktree, state, last_checks
            )
            if self.options.open_pr:
                print(
                    f"[{pr.id}] Pushing {pr.branch} and opening "
                    f"{'draft ' if self.options.draft_pr else ''}PR -> {pr.base}..."
                )
                state.pr_url = self.git_ops.push_and_create_pr(
                    worktree,
                    pr,
                    body_path,
                    draft=self.options.draft_pr,
                )
                print(f"[{pr.id}] PR ready: {state.pr_url}")
            else:
                print(f"[{pr.id}] --no-pr set; PR body written to {body_path}.")
            state.phase = "done"
            state.error = None
            state.save(state_path)

        return state

    def run_queue(self, prs: list[PRSpec]) -> list[RunState]:
        """Run a sequence of PRs, optionally halting on first needs_human."""
        results: list[RunState] = []
        for pr in prs:
            if not pr.enabled:
                print(f"[{pr.id}] Disabled in queue; skipping.")
                continue
            state = self.run_pr(pr)
            results.append(state)
            if state.phase != "done" and self.options.stop_on_failure:
                print(
                    f"[{pr.id}] Stopping queue because phase={state.phase!r} "
                    f"(use --continue-on-failure to proceed to independent PRs).",
                    file=sys.stderr,
                )
                break
        return results


def _find_repo_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists():
            return candidate
    raise RuntimeError(f"Could not locate git repository root from {start}")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.agent_loop",
        description="CLI-agnostic PR implementation, adversarial review, and PR loop.",
    )
    parser.add_argument(
        "--queue",
        type=Path,
        default=Path("scripts/agent_loop/queue.example.yaml"),
        help="Path to the YAML PR queue file.",
    )
    parser.add_argument(
        "--pr",
        dest="pr_id",
        default=None,
        help="Run only the single PR with this id from the queue.",
    )
    parser.add_argument(
        "--implementer",
        choices=("agy", "claude", "codex"),
        default=None,
        help="Override agent CLI backend for implementation.",
    )
    parser.add_argument(
        "--reviewer",
        choices=("agy", "claude", "codex"),
        default=None,
        help="Override agent CLI backend for read-only adversarial review.",
    )
    parser.add_argument(
        "--fixer",
        choices=("agy", "claude", "codex"),
        default=None,
        help="Override agent CLI backend for fixes (inherits implementer if unset).",
    )
    parser.add_argument("--implementer-model", default=None)
    parser.add_argument("--reviewer-model", default=None)
    parser.add_argument("--fixer-model", default=None)
    parser.add_argument(
        "--effort",
        choices=_EFFORT_CHOICES,
        default=None,
        help="Default reasoning effort for all roles unless overridden per role.",
    )
    parser.add_argument("--implementer-effort", choices=_EFFORT_CHOICES, default=None)
    parser.add_argument("--reviewer-effort", choices=_EFFORT_CHOICES, default=None)
    parser.add_argument("--fixer-effort", choices=_EFFORT_CHOICES, default=None)
    parser.add_argument(
        "--timeout",
        type=int,
        default=1800,
        help="Per-invocation agent timeout in seconds (default: 1800).",
    )
    parser.add_argument("--max-ci-retries", type=int, default=2)
    parser.add_argument("--max-review-rounds", type=int, default=2)
    parser.add_argument(
        "--sandbox",
        action="store_true",
        help="Pass --sandbox when invoking agy.",
    )
    parser.add_argument(
        "--dangerously-skip-permissions",
        action="store_true",
        help="Auto-approve tool permissions for unattended runs (agy / claude).",
    )
    parser.add_argument(
        "--no-pr",
        action="store_true",
        help="Skip git push and gh pr create; stop after local verification & review.",
    )
    parser.add_argument(
        "--ready",
        action="store_true",
        help="Open PRs as ready for review instead of --draft.",
    )
    parser.add_argument(
        "--continue-on-failure",
        action="store_true",
        help="Continue to the next PR even if one ends in needs_human.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Restart PRs from scratch even if state.json says done or needs_human.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate queue and print planned worktrees/commands without executing.",
    )
    return parser.parse_args(argv)


def _select_prs(prs: list[PRSpec], pr_id: str | None) -> list[PRSpec]:
    if pr_id is None:
        return [p for p in prs if p.enabled]
    matches = [p for p in prs if p.id == pr_id]
    if not matches:
        known = ", ".join(p.id for p in prs) or "(none)"
        raise ValueError(f"PR id {pr_id!r} not found in queue. Known ids: {known}")
    return matches


def _role_override_if_set(
    *,
    backend: str | None = None,
    model: str | None = None,
    effort: str | None = None,
) -> RoleOverride | None:
    if backend is None and model is None and effort is None:
        return None
    return RoleOverride.model_validate(
        {"backend": backend, "model": model, "effort": effort}
    )


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    repo_root = _find_repo_root(Path.cwd())
    queue_path = args.queue if args.queue.is_absolute() else (repo_root / args.queue)
    queue = load_queue(queue_path)
    selected = _select_prs(queue.prs, args.pr_id)

    defaults = RunnerConfig(
        backend="agy",
        effort=args.effort,
        timeout_seconds=args.timeout,
        sandbox=args.sandbox,
        dangerously_skip_permissions=args.dangerously_skip_permissions,
    )
    cli_roles = RolesConfig(
        implementer=_role_override_if_set(
            backend=args.implementer,
            model=args.implementer_model,
            effort=args.implementer_effort,
        ),
        reviewer=_role_override_if_set(
            backend=args.reviewer,
            model=args.reviewer_model,
            effort=args.reviewer_effort,
        ),
        fixer=_role_override_if_set(
            backend=args.fixer,
            model=args.fixer_model,
            effort=args.fixer_effort,
        ),
    )
    options = LoopOptions(
        repo_root=repo_root,
        runs_dir=repo_root / ".agent-runs",
        defaults=defaults,
        queue_roles=queue.roles,
        cli_roles=cli_roles,
        max_ci_retries=args.max_ci_retries,
        max_review_rounds=args.max_review_rounds,
        open_pr=not args.no_pr,
        draft_pr=not args.ready,
        force=args.force,
        stop_on_failure=not args.continue_on_failure,
    )

    git_ops = SubprocessGitOps()
    if args.dry_run:
        missing_plans: list[str] = []
        print(f"Queue: {queue_path} ({len(selected)} PR(s) selected)")
        print(f"Shared cache env: {shared_cache_env(repo_root)}")
        for pr in selected:
            roles = options.roles_for(pr)
            plan_file = repo_root / pr.plan_file_path()
            exists = plan_file.exists()
            if not exists:
                missing_plans.append(f"{pr.id}: {pr.plan_file_path()}")
            wt = git_ops.worktree_path(repo_root, pr)
            impl_cmd = build_command(
                roles.implementer, "<implement-prompt>", readonly=False
            )
            rev_cmd = build_command(
                roles.reviewer, "<review-prompt>", readonly=True, schema_path=None
            )
            fix_cmd = build_command(roles.fixer, "<fix-prompt>", readonly=False)
            print(
                f"\n- {pr.id}: {pr.title}\n"
                f"  branch:      {pr.branch} (base: {pr.base})\n"
                f"  worktree:    {wt}\n"
                f"  plan:        {pr.plan} ({'OK' if exists else 'MISSING'})\n"
                f"  implementer: {roles.implementer.describe()}\n"
                f"  reviewer:    {roles.reviewer.describe()}\n"
                f"  fixer:       {roles.fixer.describe()}\n"
                f"  impl cmd:    {' '.join(impl_cmd)}\n"
                f"  rev cmd:     {' '.join(rev_cmd)}\n"
                f"  fix cmd:     {' '.join(fix_cmd)}"
            )
        if missing_plans:
            print(
                "\nERROR: Missing plan files:\n  " + "\n  ".join(missing_plans),
                file=sys.stderr,
            )
            return 1
        return 0

    orchestrator = Orchestrator(options, git_ops=git_ops)
    states = orchestrator.run_queue(selected)
    return 0 if all(s.phase == "done" for s in states) else 1

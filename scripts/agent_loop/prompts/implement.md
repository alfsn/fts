You are implementing PR **{{PR_ID}}: {{PR_TITLE}}** in this repository worktree.

## Inputs to read first
1. Read `AGENTS.md` (workspace constitution, invariants, boundaries, docs, and test rules).
2. Read `docs/BACKLOG.md` for the entry **{{PR_ID}}** and check:
   - Is this (loosely) implemented in `fts` already? If so, extract and generalize for both apps.
   - Is this something that also applies in `fts`?
3. Read the design plan at `{{PLAN_REF}}` in full for this PR, including every decision and its "Guards per PR" section.

Additional operator notes:
{{NOTES}}

## Requirements
- Implement the full PR cleanly on the current branch (branched from `{{BASE_BRANCH}}`).
- Follow every rule in `AGENTS.md`:
  - All KPI/analytics maths live in `quant_core.analytics` / `quant_core.metrics`; `quant_ui` never calculates.
  - Fractions, not percents (`0.05`, not `5.0`); undefined is `NaN`, never `0.0`; sample stats use `ddof=1`; no default `periods_per_year`.
  - Use `model_config = ConfigDict(extra="forbid")` on domain models whose field names matter.
  - Add any import-linter contracts or text tests listed in the plan's guards; never weaken an existing contract.
  - Update docs (`README.md`, `HOW_TO_USE.md`, `AGENTS.md`, `docs/BACKLOG.md` as appropriate) in the same PR, and verify any changed documented command runs.
- Write thorough, behaviour-focused unit/integration tests that would catch regressions without mocking away the core invariant.
- Make small, logical, clean git commits (e.g. `feat({{PR_ID}}): ...`, `docs({{PR_ID}}): ...`).
- Before finishing, run all verification suites and ensure `git status` is completely clean (all intended changes committed, no stray untracked files):
  - `uv run lint-imports`
  - `uv run pytest packages/`
  - `uv run pytest apps/portfolio_analyser/tests/`
  - `cd apps/fts && uv run pytest tests/`
  - `uv run pytest apps/workbench/tests/`
- Do NOT push to origin and do NOT open a PR (the orchestrator handles that after adversarial review).

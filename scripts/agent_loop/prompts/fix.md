You are fixing issues found on PR **{{PR_ID}}: {{PR_TITLE}}** (base: `{{BASE_BRANCH}}`, plan: `{{PLAN_REF}}`).

## {{FEEDBACK_KIND}}
{{FEEDBACK_BODY}}

## Instructions
1. Read `AGENTS.md` and the affected files before editing.
2. Fix the **root cause** of every item above—never silence a test, weaken an import-linter contract, or hide an error with a fallback `0.0`.
3. Add or strengthen tests so every fixed bug is covered by a regression test.
4. Re-run the relevant verification commands (`uv run lint-imports` and the affected `pytest` suite(s)) to confirm green.
5. Commit your fixes cleanly on the current branch (e.g. `fix({{PR_ID}}): ...`) and ensure `git status` is clean.
6. Do NOT push to origin or open a PR.

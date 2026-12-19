# Agent PR Loop (`scripts/agent_loop`)

CLI-agnostic local orchestrator that processes a queue of PRs from `docs/BACKLOG.md` / `docs/plans/`:

1. Creates (or resumes) an isolated git worktree under `worktrees/<pr-id>` with `uv sync` and shared `MARKET_CACHE_URL`.
2. Runs an **implementer** agent (`agy`, `claude`, or `codex`) to implement the PR in logical commits.
3. Runs the **deterministic CI gate** locally (`lint-imports` + all 4 `pytest` suites from `.github/workflows/ci.yml`), retrying failed checks automatically.
4. Runs a **fresh, read-only adversarial reviewer** (optionally a *different* CLI/model) enforcing a strict JSON `ReviewVerdict` schema.
5. Loops **fixer → CI gate → adversarial reviewer** up to `--max-review-rounds`, gating only on `blocker` and `major` findings.
6. Pushes the branch and opens a **Draft PR** via `gh pr create` (or stops locally with `--no-pr`).
7. Moves to the next PR in the queue.

All runtime state and logs live in `.agent-runs/<pr-id>/` (git-ignored), so the orchestrator never dirties your working tree and resumes cleanly after interruptions.

## Quick Start

1. Copy the example queue and pick the PRs you want to run (only enable PRs with a finalized plan in `docs/plans/`):

```bash
cp scripts/agent_loop/queue.example.yaml scripts/agent_loop/queue.yaml
```

2. Validate your queue and preview the exact worktrees and CLI commands without invoking any agent:

```bash
uv run python -m scripts.agent_loop --queue scripts/agent_loop/queue.example.yaml --dry-run
```

3. Run a single PR locally first (no push / no PR) to verify your CLI permissions and environment:

```bash
uv run python -m scripts.agent_loop \
  --queue scripts/agent_loop/queue.yaml \
  --pr P1 \
  --implementer agy \
  --reviewer agy \
  --no-pr
```

4. Run the full queue with cross-CLI adversarial review (requires `gh auth login` to open Draft PRs):

```bash
uv run python -m scripts.agent_loop \
  --queue scripts/agent_loop/queue.yaml \
  --implementer agy \
  --reviewer claude \
  --max-review-rounds 2 \
  --dangerously-skip-permissions
```

## Useful Flags

| Flag | Default | Purpose |
| --- | --- | --- |
| `--queue <path>` | `scripts/agent_loop/queue.example.yaml` | Declarative PR list (never mutated by the runner). |
| `--pr <id>` | all enabled | Run only one PR from the queue. |
| `--implementer` / `--reviewer` / `--fixer` | `agy` | Backend CLI per role (`agy`, `claude`, `codex`). |
| `--implementer-model` / `--reviewer-model` | CLI default | Pin models per role. |
| `--effort` | CLI default | Reasoning effort (`agy` only). |
| `--max-ci-retries` | `2` | Fix attempts when local CI fails. |
| `--max-review-rounds` | `2` | Total adversarial review passes before stopping as `needs_human`. |
| `--no-pr` | off | Skip `git push` and `gh pr create`; write `.agent-runs/<id>/pr_body.md` locally. |
| `--ready` | off (draft) | Open PRs as ready for review instead of `--draft`. |
| `--continue-on-failure` | off | Keep running later PRs if one stops with `needs_human` (only safe for independent PRs). |
| `--force` | off | Ignore saved `.agent-runs/<id>/state.json` and restart from scratch. |
| `--dry-run` | off | Validate queue + plan paths and print resolved commands without executing. |

## Stacking Dependent PRs

- **Independent PRs:** leave `base: main` in `queue.yaml`.
- **Dependent PRs:** set `base: <previous-pr-branch>` so each worktree branches from the prior PR and `gh pr create --base ...` stacks the PR cleanly. Keep the default stop-on-failure behaviour so a stalled prerequisite halts downstream PRs.

## Tests

```bash
uv run pytest scripts/agent_loop/tests/
```

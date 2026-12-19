# Agent PR Loop (`scripts/agent_loop`)

CLI-agnostic local orchestrator that processes a queue of PRs from `docs/BACKLOG.md` / `docs/plans/`:

1. Creates (or resumes) an isolated git worktree under `worktrees/<pr-id>` with `uv sync` and shared `MARKET_CACHE_URL`.
2. Runs an **implementer** agent (`agy`, `claude`, or `codex`) to implement the PR in logical commits.
3. Runs the **deterministic CI gate** locally (`lint-imports` + all 4 `pytest` suites from `.github/workflows/ci.yml`), retrying failed checks automatically.
4. Runs a **fresh, read-only adversarial reviewer** (optionally a *different* CLI, model, and reasoning effort) enforcing a strict JSON `ReviewVerdict` schema.
5. Loops **fixer → CI gate → adversarial reviewer** up to `--max-review-rounds`, gating only on `blocker` and `major` findings.
6. Pushes the branch and opens a **Draft PR** via `gh pr create` (or stops locally with `--no-pr`).
7. Moves to the next PR in the queue.

All runtime state and logs live in `.agent-runs/<pr-id>/` (git-ignored), so the orchestrator never dirties your working tree and resumes cleanly after interruptions.

## Choosing Models & Reasoning Effort

Configure `backend`, `model`, and `effort` (`none | low | medium | high | xhigh | max`) independently for **implementer**, **reviewer**, and **fixer** in two places:

1. **In `queue.yaml` (recommended)** — set defaults under top-level `roles:` and override any single PR under `prs[].roles:`:

```yaml
roles:
  implementer:
    backend: agy
    model: <model-name>      # run `agy models` to see exact names
    effort: high
  reviewer:
    backend: claude          # or agy with a different model / higher effort
    model: opus
    effort: max
  fixer:
    backend: agy
    model: <faster-model>
    effort: medium
```

2. **Via CLI flags** — override on the fly without editing `queue.yaml`:
   - `--implementer`, `--implementer-model`, `--implementer-effort`
   - `--reviewer`, `--reviewer-model`, `--reviewer-effort`
   - `--fixer`, `--fixer-model`, `--fixer-effort`

**Precedence:** built-in defaults (`agy`) → `queue.yaml` top-level `roles:` → per-PR `roles:` → CLI flags. If `fixer` is omitted, it inherits the resolved `implementer` config.

## Quick Start

1. Copy the example queue and configure your models + PRs (only enable PRs with a finalized plan in `docs/plans/`):

```bash
cp scripts/agent_loop/queue.example.yaml scripts/agent_loop/queue.yaml
```

2. Preview the exact worktrees, resolved model/effort per role, and CLI commands without invoking any agent:

```bash
uv run python -m scripts.agent_loop --queue scripts/agent_loop/queue.example.yaml --dry-run
```

3. Run a single PR locally first (no push / no PR) to verify your CLI permissions and environment:

```bash
uv run python -m scripts.agent_loop \
  --queue scripts/agent_loop/queue.yaml \
  --pr P1 \
  --no-pr
```

4. Override models/effort on the command line (requires `gh auth login` to open Draft PRs):

```bash
uv run python -m scripts.agent_loop \
  --queue scripts/agent_loop/queue.yaml \
  --implementer agy --implementer-effort high \
  --reviewer claude --reviewer-model opus --reviewer-effort max \
  --fixer-effort medium \
  --max-review-rounds 2 \
  --dangerously-skip-permissions
```

## Useful Flags

| Flag | Default | Purpose |
| --- | --- | --- |
| `--queue <path>` | `scripts/agent_loop/queue.example.yaml` | Declarative PR list & `roles:` config (never mutated by the runner). |
| `--pr <id>` | all enabled | Run only one PR from the queue. |
| `--implementer` / `--reviewer` / `--fixer` | from `queue.yaml` (`agy`) | Override backend CLI per role (`agy`, `claude`, `codex`). |
| `--implementer-model` / `--reviewer-model` / `--fixer-model` | from `queue.yaml` | Override model name per role (run `agy models` to list `agy` names). |
| `--implementer-effort` / `--reviewer-effort` / `--fixer-effort` | from `queue.yaml` | Override reasoning effort per role (`none\|low\|medium\|high\|xhigh\|max`). |
| `--effort` | unset | Fallback reasoning effort applied to all roles unless overridden. |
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

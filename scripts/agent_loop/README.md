# Agent PR Loop (`scripts/agent_loop`)

CLI-agnostic local orchestrator that runs a DAG of PRs from `docs/BACKLOG.md` / `docs/plans/`:

1. Creates (or resumes) an isolated git worktree under `worktrees/<pr-id>` with `uv sync` and shared `MARKET_CACHE_URL`.
2. Runs an **implementer** agent (`agy`, `claude`, or `codex`) to implement the PR in logical commits.
3. Runs the **deterministic CI gate** locally (`lint-imports` + all 4 `pytest` suites from `.github/workflows/ci.yml`), retrying failed checks automatically.
4. Runs a **fresh, read-only adversarial reviewer** (optionally a *different* CLI, model, and reasoning effort) enforcing a strict JSON `ReviewVerdict` schema.
5. Loops **fixer → CI gate → adversarial reviewer** up to `--max-review-rounds`, gating only on `blocker` and `major` findings.
6. Pushes the branch and opens a **Draft PR** via `gh pr create` (or stops locally with `--no-pr`).
7. Unlocks any dependent PRs in the DAG and continues until the queue finishes.

All runtime state and logs live in `.agent-runs/<pr-id>/` (git-ignored), so the orchestrator never dirties your working tree and resumes cleanly after interruptions.

## Parallel vs. Dependent PRs

Express both parallel tracks and stacked dependencies directly in [`queue.yaml`](queue.yaml):

- **Parallel (independent) PRs:** omit `depends_on` (defaults to `base: main`). All ready PRs run concurrently in separate worktrees up to `max_parallel` (or `--parallel N`).
- **Dependent (stacked) PRs:** set `depends_on: [P1]`. The PR waits until `P1` reaches `done`, automatically sets its `base` to `P1`'s branch (`feat/p1-position-policy`), and opens a stacked PR (`gh pr create --base feat/p1-position-policy`).
- **Failure isolation:** if an upstream PR stops with `needs_human`, its downstream dependents are automatically marked `blocked` (never run), while unrelated parallel tracks keep going unless you pass `--fail-fast`.
- **DAG safety:** `QueueConfig` validates unique IDs/branches, missing dependencies, multi-parent base ambiguity, and cycles before anything runs.

Current roadmap tracks in [`queue.yaml`](queue.yaml):
- **Track A (Strategy & Research):** `P1` (enabled) → `R2` → `R3`
- **Track B (Live Execution):** `M5b` → `M6` → `M7` → `M9`
- **Track C (Market Sessions):** `S1` (enabled) → `S2`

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

1. Preview the execution waves (parallel vs. dependent), resolved model/effort per role, and CLI commands without invoking any agent:

```bash
uv run python -m scripts.agent_loop --dry-run
```

2. Run a single PR locally first (no push / no PR) to verify your CLI permissions and environment:

```bash
uv run python -m scripts.agent_loop --pr S1 --no-pr
```

3. Run all enabled parallel/dependent waves with cross-CLI adversarial review (requires `gh auth login` to open Draft PRs):

```bash
uv run python -m scripts.agent_loop \
  --parallel 2 \
  --implementer agy --implementer-effort high \
  --reviewer claude --reviewer-model opus --reviewer-effort max \
  --fixer-effort medium \
  --max-review-rounds 2 \
  --dangerously-skip-permissions
```

## Useful Flags

| Flag | Default | Purpose |
| --- | --- | --- |
| `--queue <path>` | `scripts/agent_loop/queue.yaml` | Declarative PR DAG & `roles:` config (never mutated by the runner). |
| `--pr <id>` | all enabled | Run only one PR from the queue. |
| `--parallel <N>` | `queue.yaml` `max_parallel` | Max independent PRs to run concurrently in separate worktrees. |
| `--implementer` / `--reviewer` / `--fixer` | from `queue.yaml` (`agy`) | Override backend CLI per role (`agy`, `claude`, `codex`). |
| `--implementer-model` / `--reviewer-model` / `--fixer-model` | from `queue.yaml` | Override model name per role (run `agy models` to list `agy` names). |
| `--implementer-effort` / `--reviewer-effort` / `--fixer-effort` | from `queue.yaml` | Override reasoning effort per role (`none\|low\|medium\|high\|xhigh\|max`). |
| `--effort` | unset | Fallback reasoning effort applied to all roles unless overridden. |
| `--max-ci-retries` | `2` | Fix attempts when local CI fails. |
| `--max-review-rounds` | `2` | Total adversarial review passes before stopping as `needs_human`. |
| `--no-pr` | off | Skip `git push` and `gh pr create`; write `.agent-runs/<id>/pr_body.md` locally. |
| `--ready` | off (draft) | Open PRs as ready for review instead of `--draft`. |
| `--fail-fast` | off | Stop scheduling unrelated parallel tracks if any PR ends in `needs_human`. |
| `--force` | off | Ignore saved `.agent-runs/<id>/state.json` and restart from scratch. |
| `--dry-run` | off | Validate queue/DAG + plan paths and print execution waves without executing. |

## Tests

```bash
uv run pytest scripts/agent_loop/tests/
```

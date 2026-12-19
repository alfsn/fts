"""CLI entry point: `uv run python -m scripts.agent_loop`."""

from __future__ import annotations

import sys

from scripts.agent_loop.orchestrator import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

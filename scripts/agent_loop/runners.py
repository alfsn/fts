"""CLI-agnostic agent runners (agy, claude, codex) and structured output parsing."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from scripts.agent_loop.models import AgentInvocationResult, RunnerConfig

T = TypeVar("T", bound=BaseModel)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)\n```", re.DOTALL)
_ENVELOPE_KEYS = ("structured_output", "result", "response", "output", "text")


class StructuredOutputError(RuntimeError):
    """Raised when an agent CLI output cannot be parsed into the expected schema."""


class AgentRunner(Protocol):
    """Protocol implemented by subprocess and fake test runners."""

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
    ) -> AgentInvocationResult: ...


def build_command(
    config: RunnerConfig,
    prompt: str,
    *,
    readonly: bool,
    schema_path: Path | None = None,
    output_file: Path | None = None,
) -> list[str]:
    """Build the headless CLI command for the configured agent backend."""
    if config.backend == "agy":
        cmd = [
            "agy",
            "-p",
            prompt,
            "--output-format",
            "json",
            "--mode",
            "plan" if readonly else "auto",
            "--print-timeout",
            f"{config.timeout_seconds}s",
        ]
        if schema_path is not None:
            cmd.extend(["--json-schema", str(schema_path)])
        if config.model:
            cmd.extend(["--model", config.model])
        if config.effort:
            cmd.extend(["--effort", config.effort])
        if config.sandbox:
            cmd.append("--sandbox")
        if config.dangerously_skip_permissions:
            cmd.append("--dangerously-skip-permissions")
        return cmd

    if config.backend == "claude":
        cmd = [
            "claude",
            "-p",
            prompt,
            "--output-format",
            "json",
            "--permission-mode",
            "plan" if readonly else "acceptEdits",
        ]
        if schema_path is not None:
            schema_text = schema_path.read_text(encoding="utf-8")
            cmd.extend(["--json-schema", schema_text])
        if config.model:
            cmd.extend(["--model", config.model])
        if config.effort:
            cmd.extend(["--effort", config.effort])
        if config.dangerously_skip_permissions:
            cmd.append("--dangerously-skip-permissions")
        return cmd

    if config.backend == "codex":
        cmd = [
            "codex",
            "exec",
            prompt,
            "--sandbox",
            "read-only" if readonly else "workspace-write",
        ]
        if schema_path is not None:
            cmd.extend(["--output-schema", str(schema_path)])
        if output_file is not None:
            cmd.extend(["--output-last-message", str(output_file)])
        if config.model:
            cmd.extend(["--model", config.model])
        if config.effort:
            cmd.extend(["-c", f"model_reasoning_effort={config.effort}"])
        return cmd

    raise ValueError(f"Unsupported backend: {config.backend!r}")


def _try_validate(candidate: Any, model_cls: type[T]) -> T | None:
    if isinstance(candidate, dict):
        try:
            return model_cls.model_validate(candidate)
        except ValidationError:
            return None
    if isinstance(candidate, str):
        text = candidate.strip()
        if not text:
            return None
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            match = _CODE_FENCE_RE.search(text)
            if not match:
                return None
            try:
                parsed = json.loads(match.group(1))
            except json.JSONDecodeError:
                return None
        return _try_validate(parsed, model_cls)
    return None


def _unwrap_candidate(obj: Any, model_cls: type[T]) -> T | None:
    direct = _try_validate(obj, model_cls)
    if direct is not None:
        return direct
    if isinstance(obj, dict):
        for key in _ENVELOPE_KEYS:
            if key in obj and obj[key] is not None:
                found = _unwrap_candidate(obj[key], model_cls)
                if found is not None:
                    return found
    return None


def extract_structured_output(raw_text: str, model_cls: type[T]) -> T:
    """Extract and validate structured JSON output from agy/claude/codex stdout."""
    stripped = raw_text.strip()
    if not stripped:
        raise StructuredOutputError("Agent produced empty output.")

    # 1. Try whole output as JSON (direct payload or CLI JSON envelope).
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        parsed = None

    if parsed is not None:
        found = _unwrap_candidate(parsed, model_cls)
        if found is not None:
            return found

    # 2. Try fenced JSON blocks (e.g. prose + ```json ... ```).
    for match in reversed(_CODE_FENCE_RE.findall(stripped)):
        found = _try_validate(match, model_cls)
        if found is not None:
            return found

    # 3. Try NDJSON / line-delimited JSON from bottom up.
    for line in reversed(stripped.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            parsed_line = json.loads(line)
        except json.JSONDecodeError:
            continue
        found = _unwrap_candidate(parsed_line, model_cls)
        if found is not None:
            return found

    snippet = stripped[:400].replace("\n", "\\n")
    raise StructuredOutputError(
        f"Could not extract valid {model_cls.__name__} from agent output: {snippet!r}"
    )


class SubprocessAgentRunner:
    """Executes an external agent CLI via subprocess."""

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
        cmd = build_command(
            config,
            prompt,
            readonly=readonly,
            schema_path=schema_path,
            output_file=output_file,
        )
        binary = cmd[0]
        if shutil.which(binary) is None:
            raise FileNotFoundError(
                f"Agent CLI {binary!r} not found on PATH. "
                f"Install it or choose another backend (--implementer / --reviewer)."
            )

        merged_env = {**os.environ, **env}
        started = time.monotonic()
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=merged_env,
            capture_output=True,
            text=True,
            timeout=config.timeout_seconds + 30,
        )
        elapsed = time.monotonic() - started

        stdout = proc.stdout
        if (
            config.backend == "codex"
            and output_file is not None
            and output_file.exists()
        ):
            file_text = output_file.read_text(encoding="utf-8").strip()
            if file_text:
                stdout = file_text

        return AgentInvocationResult(
            backend=config.backend,
            command=cmd,
            returncode=proc.returncode,
            stdout=stdout,
            stderr=proc.stderr,
            duration_seconds=round(elapsed, 2),
        )

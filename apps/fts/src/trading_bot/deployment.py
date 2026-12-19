# src/trading_bot/deployment.py
"""
What a strategy version is (M3). The only module that computes the IDs
(text test in ``tests/unit/test_deployment_rules.py``).

- ``strategy_line_id`` = hash of the settings that decide the trades
  (strategies without their model files, sizing, instruments, and the
  task's ``interval`` when no model sets the bar size).
- ``deployment_id`` = hash of the line, the model files' bytes and the code
  (git commit, plus the uncommitted edits when the tree is dirty; the task
  YAML itself is not an edit).

A retrained model is a new deployment on the same line. Run plumbing (task
name, loop driver, data provider, venue) is in neither: a
backtest and a live run of one version share its ID.
"""

import hashlib
import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Any, List, Optional, Protocol, Sequence, Tuple

from pydantic import BaseModel, ConfigDict
from quant_core.intervals import interval_to_timedelta

from .config import TaskConfig
from .core.loader import PluginLoader
from .utils.model_id import generate_model_id

logger = logging.getLogger(__name__)

# Bump to change the recipe on purpose: every ID changes with it.
_RECIPE_VERSION = 1
_ID_LENGTH = 16

# The TaskConfig fields that decide the trades. Everything else is run plumbing.
_LINE_FIELDS = ("strategies", "sizing_strategy", "market_ids")


class DeploymentError(RuntimeError):
    """The deployment ID can't be computed (no git, missing model file)."""


class CodeVersion(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    commit: str
    dirty: bool
    edits_sha: Optional[str] = None  # None when the tree is clean


class DeploymentIds(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    deployment_id: str
    strategy_line_id: str
    model_ids: Tuple[str, ...]
    code: CodeVersion

    @property
    def model_id(self) -> Optional[str]:
        """The model of a single-model deployment; None otherwise."""
        return self.model_ids[0] if len(self.model_ids) == 1 else None


class CodeVersionSource(Protocol):
    def current(self) -> CodeVersion: ...


def _git(repo_dir: Path, *args: str) -> bytes:
    try:
        return subprocess.run(
            ["git", *args], cwd=repo_dir, capture_output=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        raise DeploymentError(
            f"Can't read the code version with git in {repo_dir}: {e}"
        ) from e


class GitCodeVersion:
    """The code version of the git checkout that holds ``repo_dir``.

    ``exclude`` lists files left out of the edits (the task YAML: the part of
    it that decides the trades is already in the strategy line, the rest is
    run plumbing)."""

    def __init__(
        self, repo_dir: Optional[Path] = None, exclude: Sequence[Path] = ()
    ) -> None:
        self.repo_dir = repo_dir or Path(__file__).resolve().parent
        self.exclude = tuple(Path(p).resolve() for p in exclude)

    def current(self) -> CodeVersion:
        root = Path(
            _git(self.repo_dir, "rev-parse", "--show-toplevel").decode().strip()
        )
        commit = _git(root, "rev-parse", "HEAD").decode().strip()
        excluded = [
            p.relative_to(root.resolve()).as_posix()
            for p in self.exclude
            if p.is_relative_to(root.resolve())
        ]
        edits = hashlib.sha256()
        # Flags that keep the patch independent of the user's git config.
        diff = _git(
            root,
            "diff",
            "HEAD",
            "--binary",
            "--no-ext-diff",
            "--no-textconv",
            "--no-color",
            "--no-renames",
            "--",
            ".",
            *(f":(exclude){p}" for p in excluded),
        )
        edits.update(diff)
        skip = {os.fsencode(p) for p in excluded}
        untracked = [
            p
            for p in _git(
                root, "ls-files", "--others", "--exclude-standard", "-z"
            ).split(b"\0")
            if p and p not in skip
        ]
        for name in sorted(untracked):
            edits.update(b"\0" + name + b"\0")
            path = root / os.fsdecode(name)
            try:
                if path.is_file():
                    edits.update(path.read_bytes())
            except OSError as e:
                raise DeploymentError(f"Can't read untracked file {path}: {e}") from e
        dirty = bool(diff) or bool(untracked)
        return CodeVersion(
            commit=commit, dirty=dirty, edits_sha=edits.hexdigest() if dirty else None
        )


def _split_models(node: Any, model_paths: List[str]) -> Any:
    """``node`` without the model-file params its components declare
    (``model_file_params``); their paths are appended to ``model_paths``."""
    if isinstance(node, list):
        return [_split_models(v, model_paths) for v in node]
    if not isinstance(node, dict):
        return node
    declared: Tuple[str, ...] = ()
    if "class_path" in node:
        try:
            klass = PluginLoader.load_class(node["class_path"])
        except (ImportError, AttributeError, ValueError) as e:
            raise DeploymentError(
                f"Can't load component {node['class_path']!r}: {e}"
            ) from e
        declared = tuple(getattr(klass, "model_file_params", ()))
    out = {}
    for key, value in node.items():
        if key == "params" and declared and isinstance(value, dict):
            kept = {}
            for name, param in value.items():
                if name in declared:
                    model_paths.append(str(param))
                else:
                    kept[name] = _split_models(param, model_paths)
            out[key] = kept
        else:
            out[key] = _split_models(value, model_paths)
    return out


def _model_id(path: str) -> str:
    try:
        return generate_model_id(Path(path).read_bytes())
    except OSError as e:
        raise DeploymentError(f"Can't read model file {path}: {e}") from e


def _digest(payload: dict) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:_ID_LENGTH]


def deployment_ids(task: TaskConfig, code: CodeVersionSource) -> DeploymentIds:
    """The strategy line and deployment of ``task`` at the current code."""
    raw = task.model_dump(mode="json")
    model_paths: List[str] = []
    line_cfg = {f: _split_models(raw[f], model_paths) for f in _LINE_FIELDS}
    line_cfg["market_ids"] = sorted(line_cfg["market_ids"])
    model_ids = tuple(sorted({_model_id(p) for p in model_paths}))
    if not model_paths and task.interval is not None:
        # A run without a model trades the task's bar size; a model's bar size
        # is in its file's bytes. As a duration, so '1d' and '1D' are one line.
        line_cfg["interval"] = interval_to_timedelta(task.interval).total_seconds()
    if len(model_ids) > 1:
        # Known limit: the IDs keep the set of models, not which strategy
        # loaded which, so swapping two model files keeps the same deployment.
        logger.warning(
            "This task loads %d model files. The deployment ID records the set of "
            "models but not which strategy uses each one.",
            len(model_ids),
        )
    version = code.current()

    line_id = _digest({"v": _RECIPE_VERSION, "kind": "line", "config": line_cfg})
    deployment_id = _digest(
        {
            "v": _RECIPE_VERSION,
            "kind": "deployment",
            "line": line_id,
            "commit": version.commit,
            "edits": version.edits_sha,
            "models": list(model_ids),
        }
    )
    return DeploymentIds(
        deployment_id=deployment_id,
        strategy_line_id=line_id,
        model_ids=model_ids,
        code=version,
    )

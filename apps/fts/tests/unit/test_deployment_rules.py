# tests/unit/test_deployment_rules.py
"""M3 guard: only trading_bot.deployment computes what a strategy version is."""

import ast
import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"
DEPLOYMENT = Path("trading_bot/deployment.py")

# Other hashes with their own job, never a strategy version.
HASHLIB_ALLOWED = {
    DEPLOYMENT,
    Path("trading_bot/utils/model_id.py"),  # model file bytes → model_id
    Path("trading_bot/utils/run_id.py"),  # backtest params → run_id
    Path("trading_bot/core/dataset.py"),  # dataset content → dataset sha
}


def _sources():
    for root in ("trading_bot", "plugins"):
        for path in sorted((SRC / root).rglob("*.py")):
            yield path.relative_to(SRC), path.read_text()


def _imports_hashlib(text: str) -> bool:
    """Every import form: ``import os, hashlib``, ``import hashlib as h``,
    ``from hashlib import sha256`` and ``import_module("hashlib")``."""
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            if any(a.name.split(".")[0] == "hashlib" for a in node.names):
                return True
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] == "hashlib":
                return True
        elif isinstance(node, ast.Constant) and node.value == "hashlib":
            return True
    return False


def test_hashlib_only_in_the_allowed_modules():
    offenders = [
        str(rel)
        for rel, text in _sources()
        if _imports_hashlib(text) and rel not in HASHLIB_ALLOWED
    ]
    assert not offenders, f"hashlib outside its allowed homes: {offenders}"


def test_only_the_deployment_module_reads_the_code_version():
    offenders = [
        str(rel)
        for rel, text in _sources()
        if rel != DEPLOYMENT
        and (re.search(r"[\"']rev-parse[\"']", text) or "DeploymentIds(" in text)
    ]
    assert (
        not offenders
    ), f"version computed outside trading_bot.deployment: {offenders}"

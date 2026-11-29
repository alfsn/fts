"""Components named in YAML (``class_path``, ``model_type``) are invisible to
import-linter, so a moved class or an unregistered model family would only
fail at run time. This walks every spec and the task YAML (M8)."""

from pathlib import Path

import pytest
import yaml
from trading_bot.core.loader import PluginLoader
from trading_bot.modeling import get_trainer_and_config

FTS_ROOT = Path(__file__).resolve().parents[2]
YAML_FILES = sorted((FTS_ROOT / "specs").rglob("*.yaml")) + [
    FTS_ROOT / "nets_task.yaml"
]


def _values(node, key):
    if isinstance(node, dict):
        for k, v in node.items():
            if k == key and isinstance(v, str):
                yield v
            else:
                yield from _values(v, key)
    elif isinstance(node, list):
        for v in node:
            yield from _values(v, key)


def _load(path):
    return yaml.safe_load(path.read_text())


def test_the_spec_files_are_found():
    assert len(YAML_FILES) > 20


@pytest.mark.parametrize("path", YAML_FILES, ids=lambda p: str(p.relative_to(FTS_ROOT)))
def test_every_yaml_component_resolves(path):
    data = _load(path)
    for class_path in _values(data, "class_path"):
        PluginLoader.load_class(class_path)
    for model_type in _values(data, "model_type"):
        get_trainer_and_config(model_type)

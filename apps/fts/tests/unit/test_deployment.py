# tests/unit/test_deployment.py
"""M3: a strategy version is stable across restarts and changes only when
the code, the model file or the strategy settings change."""

import os
import subprocess

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from trading_bot.config import TaskConfig
from trading_bot.core.database import ResearchBase
from trading_bot.deployment import (
    CodeVersion,
    DeploymentError,
    GitCodeVersion,
    deployment_ids,
)
from trading_bot.runs import RunHeader, RunStore, Segment, SqlRunRecorder


class FakePredictor:
    model_file_params = ("model_path",)


class FakeStrategy:
    pass


class FixedCode:
    def __init__(self, commit="abc123", edits_sha=None):
        self.version = CodeVersion(
            commit=commit, dirty=edits_sha is not None, edits_sha=edits_sha
        )

    def current(self) -> CodeVersion:
        return self.version


def _task(model_path, threshold=0.001, **overrides) -> TaskConfig:
    raw = {
        "name": "demo",
        "market_ids": ["BTC/USDT"],
        "strategies": [
            {
                "class_path": "tests.unit.test_deployment.FakeStrategy",
                "params": {
                    "threshold": threshold,
                    "predictor": {
                        "class_path": "tests.unit.test_deployment.FakePredictor",
                        "params": {"model_path": str(model_path)},
                    },
                },
            }
        ],
        "sizing_strategy": {"class_path": "tests.unit.test_deployment.FakeStrategy"},
        "loop_driver": {"class_path": "x.Loop", "params": {"start": "2024-01-01"}},
        "venue": {"kind": "plugin", "class_path": "x.Venue", "params": {"fee": 0.0}},
    }
    raw.update(overrides)
    return TaskConfig(**raw)


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "model.onnx"
    path.write_bytes(b"weights-v1")
    return path


def test_same_inputs_give_the_same_ids_after_a_restart(model):
    a = deployment_ids(_task(model), FixedCode())
    b = deployment_ids(_task(model), FixedCode())
    assert a == b
    assert len(a.deployment_id) == 16 and len(a.strategy_line_id) == 16


def test_a_retrained_model_is_a_new_deployment_on_the_same_line(model):
    before = deployment_ids(_task(model), FixedCode())
    model.write_bytes(b"weights-v2")
    after = deployment_ids(_task(model), FixedCode())
    assert after.deployment_id != before.deployment_id
    assert after.strategy_line_id == before.strategy_line_id
    assert after.model_ids != before.model_ids


def test_a_strategy_setting_changes_both_ids(model):
    a = deployment_ids(_task(model, threshold=0.001), FixedCode())
    b = deployment_ids(_task(model, threshold=0.002), FixedCode())
    assert a.deployment_id != b.deployment_id
    assert a.strategy_line_id != b.strategy_line_id


@pytest.mark.parametrize(
    "code", [FixedCode(commit="def456"), FixedCode(edits_sha="e" * 64)]
)
def test_other_code_is_a_new_deployment_on_the_same_line(model, code):
    base = deployment_ids(_task(model), FixedCode())
    other = deployment_ids(_task(model), code)
    assert other.deployment_id != base.deployment_id
    assert other.strategy_line_id == base.strategy_line_id


def test_run_plumbing_and_cosmetics_are_not_the_version(model, tmp_path):
    base = deployment_ids(_task(model), FixedCode())
    moved = tmp_path / "elsewhere.onnx"
    moved.write_bytes(model.read_bytes())
    for task in (
        _task(model, name="renamed"),
        _task(model, loop_driver={"class_path": "x.Live"}),
        _task(model, venue={"kind": "plugin", "class_path": "x.Broker"}),
        _task(moved),
    ):
        assert deployment_ids(task, FixedCode()) == base


def test_a_missing_model_file_raises(tmp_path):
    with pytest.raises(DeploymentError):
        deployment_ids(_task(tmp_path / "nope.onnx"), FixedCode())


def test_a_bad_class_path_raises_a_deployment_error(model):
    task = _task(model, sizing_strategy={"class_path": "tests.unit.NoSuchClass"})
    with pytest.raises(DeploymentError):
        deployment_ids(task, FixedCode())


def _git(repo, *args):
    subprocess.run(
        ["git", "-c", "commit.gpgsign=false", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        env={**os.environ, "GIT_CONFIG_GLOBAL": os.devnull},
    )


def test_git_code_version_sees_tracked_and_untracked_edits(tmp_path):
    _git(tmp_path, "init", "-q")
    (tmp_path / "a.py").write_text("x = 1\n")
    _git(tmp_path, "add", "a.py")
    _git(tmp_path, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "c")
    source = GitCodeVersion(tmp_path)

    clean = source.current()
    assert not clean.dirty and clean.edits_sha is None and len(clean.commit) == 40

    (tmp_path / "a.py").write_text("x = 2\n")
    edited = source.current()
    assert edited.dirty and edited.commit == clean.commit

    (tmp_path / "b.py").write_text("y = 1\n")
    assert source.current().edits_sha != edited.edits_sha


def test_editing_the_task_yaml_is_not_a_code_edit(tmp_path):
    _git(tmp_path, "init", "-q")
    task = tmp_path / "task.yaml"
    task.write_text("start: 2024-01-01\n")
    _git(tmp_path, "add", "task.yaml")
    _git(tmp_path, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "c")
    task.write_text("start: 2025-01-01\n")
    (tmp_path / "other.yaml").write_text("x: 1\n")

    version = GitCodeVersion(tmp_path, exclude=[task, tmp_path / "other.yaml"])
    assert not version.current().dirty


def test_strategies_sharing_one_model_file_have_one_model(model):
    task = _task(model)
    task = TaskConfig(
        **{**task.model_dump(), "strategies": task.model_dump()["strategies"] * 2}
    )
    assert deployment_ids(task, FixedCode()).model_id is not None


def test_the_ids_are_saved_and_loaded_with_the_run(model):
    engine = create_engine("sqlite+pysqlite:///:memory:")
    ResearchBase.metadata.create_all(engine)
    factory = sessionmaker(bind=engine)
    ids = deployment_ids(_task(model), FixedCode())

    with factory() as db:
        recorder = SqlRunRecorder(run_id="r1", kind="live")
        header = RunHeader(
            run_id="r1",
            kind="live",
            strategy_line_id=ids.strategy_line_id,
            commit=ids.code.commit,
            dirty=ids.code.dirty,
        )
        recorder.start(db, header)
        recorder.add_segment(
            db, Segment(model_id=ids.model_id, deployment_id=ids.deployment_id)
        )
        db.commit()

    store = RunStore(factory)
    record = store.load("r1")
    assert record.header == header
    assert record.deployment_id == ids.deployment_id
    assert record.model_id == ids.model_id
    assert [
        h.run_id for h in store.list("live", strategy_line_id=ids.strategy_line_id)
    ] == ["r1"]
    assert store.list("live", strategy_line_id="other") == []

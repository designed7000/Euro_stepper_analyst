import os
import subprocess
import sys
from datetime import datetime

import pytest
from typer.testing import CliRunner

from esa.cli import app
from esa.settings import Settings
from esa.train import cli as train_cli
from esa.train.experiment import STAGES, load

from .conftest import write_shots
from .test_stages import SMALL, _shots

SET = [
    part
    for key, value in SMALL.items()
    for part in (
        "--set",
        f"{key}={','.join(map(str, value)) if isinstance(value, tuple) else value}",
    )
]


@pytest.fixture(scope="module")
def shots():
    return _shots()


@pytest.fixture
def lake(tmp_path, monkeypatch, shots):
    """A lake for the commands, the date 2025-11-15, and no change to jax devices."""
    monkeypatch.setenv("ESA_LAKE_DIR", str(tmp_path))
    monkeypatch.setenv("ESA_FIRST_SEASON", "2023")
    monkeypatch.setenv("ESA_TRAIN_WORKERS", "1")
    monkeypatch.setattr(train_cli, "utc_now", lambda: datetime(2025, 11, 15, 12))
    monkeypatch.setattr(train_cli, "set_cpu_devices", lambda n: None)
    monkeypatch.setattr(train_cli, "keep_awake", train_cli.contextlib.nullcontext)
    write_shots(tmp_path / "warehouse.duckdb", shots)
    return tmp_path


def esa(*args, code=0):
    result = CliRunner().invoke(app, list(args))
    assert result.exit_code == code, (
        f"{args}: {result.exit_code}\n{result.output}{result.exception}"
    )
    return result.output


def _state(name="first"):
    return load(Settings(), name)


def test_new_then_maps_then_approve(lake):
    out = esa("train", "new", "first", *SET)
    assert "esa train maps first" in out
    out = esa("train", "maps", "first")
    assert "Map selection" in out and "chosen k=" in out
    assert "esa train approve first maps" in out
    assert _state().stages["maps"] == "done"
    out = esa("train", "approve", "first", "maps", "--note", "good maps")
    assert "esa train season first" in out
    assert (_state().stages["maps"], _state().notes["maps"]) == ("approved", "good maps")


def test_all_four_stages_from_the_command_line(lake):
    esa("train", "new", "first", *SET)
    for stage in STAGES:
        args = ("--season", "2023-24") if stage == "season" else ()
        esa("train", stage, "first", *args)
        out = esa("train", "approve", "first", stage)
    assert "esa runs promote first" in out
    assert _state().test_season == "2023-24"
    assert _state().stages == dict.fromkeys(STAGES, "approved")


def test_stage_out_of_order_exits_1_with_message(lake):
    esa("train", "new", "first", *SET)
    out = esa("train", "season", "first", code=1)
    assert "approve maps first" in out
    assert _state().stages["season"] == "not_run"
    assert "no experiment" in esa("train", "maps", "nope", code=1)


def test_bad_set_exits_2_and_makes_no_folder(lake):
    out = esa("train", "new", "first", "--set", "ks=6,x", code=2)
    assert "ks" in out
    assert not (lake / "experiments").exists()


def test_list_show_compare_output(lake):
    esa("train", "new", "first", *SET)
    esa("train", "maps", "first")
    esa("train", "approve", "first", "maps", "--note", "good maps")
    esa("train", "new", "second", "--from", "first", "--set", "prior_mu=0.1")
    esa("train", "season", "first")
    esa("train", "season", "second")

    out = esa("runs", "list")
    assert "first" in out and "second" in out and "approved" in out and "good maps" in out

    out = esa("runs", "show", "first")
    assert "ks" in out and "2,3" in out  # differs from the default
    assert "prior_mu" not in out
    assert "shots in the snapshot: 7500" in out

    out = esa("runs", "show", "first", "season")
    assert "max_rhat" in out and "log_loss_model" in out
    assert "basis_selection" not in out  # a row of another stage

    out = esa("runs", "compare", "first", "second")
    assert "prior_mu" in out and "max_rhat" in out and "b − a" in out
    assert "ks" not in out.split("step")[0]  # the same in both


def test_stopped_stage_exits_130_and_leaves_at_once(lake, monkeypatch):
    esa("train", "new", "first", *SET)
    left = []
    monkeypatch.setattr(train_cli, "_leave", left.append)

    def stop(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr("esa.train.stages.run_stage", stop)
    out = esa("train", "maps", "first", code=130)
    assert "stopped" in out and "esa train maps first" in out
    assert left == [130]


def test_failed_stage_exits_1_and_says_why(lake, monkeypatch):
    esa("train", "new", "first", *SET)

    def fail(self, ctx):
        raise RuntimeError("boom")

    monkeypatch.setattr("esa.modules.shot_dna.module.ShotDna.prepare", fail)
    out = esa("train", "maps", "first", code=1)
    assert "boom" in out and "failed" in out


@pytest.mark.parametrize(("workers", "expected"), [("3", [4]), ("6", [6]), ("1", [])])
def test_jax_gets_a_device_for_each_chain(lake, monkeypatch, workers, expected):
    esa("train", "new", "first")  # 4 chains by default
    monkeypatch.setenv("ESA_TRAIN_WORKERS", workers)
    seen = []
    monkeypatch.setattr(train_cli, "set_cpu_devices", seen.append)
    monkeypatch.setattr("esa.train.stages.run_stage", lambda *a, **k: "done")
    esa("train", "maps", "first")
    assert seen == expected


def test_the_mac_is_kept_awake_while_a_stage_runs(monkeypatch):
    started = []

    class Process:
        def __init__(self, command):
            started.append(command)

        def terminate(self):
            started.append("terminated")

    monkeypatch.setattr(train_cli.shutil, "which", lambda name: "/usr/bin/caffeinate")
    monkeypatch.setattr(train_cli.subprocess, "Popen", Process)
    with train_cli.keep_awake():
        assert started == [["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())]]
    assert started[-1] == "terminated"

    started.clear()
    monkeypatch.setattr(train_cli.shutil, "which", lambda name: None)  # not a Mac
    with train_cli.keep_awake():
        pass
    assert started == []


def test_the_cli_does_not_import_jax():
    # `set_cpu_devices` must run before jax is imported
    code = "import sys, esa.cli, esa.train.cli, esa.train.experiment; print('jax' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert out.stdout.strip() == "False"

import json
import os
import shutil
import subprocess
import sys
from datetime import date
from types import SimpleNamespace

import duckdb
import pytest
from typer.testing import CliRunner

from esa.cli import app, load_modules
from esa.modules.runner import run_modules
from esa.modules.shot_dna.config import ShotDnaConfig, module_version
from esa.settings import Settings
from esa.train.experiment import STAGES, ExperimentError, approve, create, load, set_stage
from esa.train.promote import promote, promoted_config
from esa.train.stages import run_stage

from .conftest import TODAY, write_shots
from .test_stages import SMALL, _shots

OUTPUTS = ("player_season", "player_dna", "player_making", "shot_cells", "similar", "basis")


def _train(settings, name, **kwargs):
    exp = create(settings, name, today=TODAY, **kwargs)
    for stage in STAGES:
        if exp.stages[stage] != "approved":  # maps can come from --from
            assert run_stage(exp, stage, workers=1, on_event=lambda e: None) == "done", exp.notes
            approve(exp, stage, None)
    return exp


@pytest.fixture(scope="module")
def approved_lake(tmp_path_factory):
    """A lake with the experiment `first`: every stage approved. Tests work on a copy."""
    settings = Settings(lake_dir=tmp_path_factory.mktemp("approved"), first_season=2023)
    write_shots(settings.duckdb_path, _shots())
    _train(settings, "first", overrides=SMALL)
    _train(settings, "prior", overrides={"prior_mu": 0.1}, from_name="first")
    return settings.lake_dir


@pytest.fixture
def lake(approved_lake, tmp_path, monkeypatch):
    shutil.copytree(approved_lake, tmp_path / "lake")
    monkeypatch.setenv("ESA_LAKE_DIR", str(tmp_path / "lake"))
    monkeypatch.setenv("ESA_FIRST_SEASON", "2023")
    return Settings()


def _query(path, sql):
    con = duckdb.connect(str(path), read_only=True)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def _counts(path):
    return {t: _query(path, f"select count(*) from shot_dna.{t}")[0][0] for t in OUTPUTS}


def _daily(settings, today=TODAY):
    con = duckdb.connect(str(settings.duckdb_path))
    try:
        modules = load_modules(settings)
        results = run_modules(con, modules, first_season=settings.first_season, today=today)
    finally:
        con.close()
    return [(r.step, r.season) for r in results]


def test_promote_refused_unless_all_approved(lake):
    exp = create(lake, "half", overrides={}, today=TODAY)
    with pytest.raises(ExperimentError, match="maps"):
        promote(lake, "half")
    set_stage(exp, "maps", "approved")
    set_stage(exp, "season", "flagged")
    with pytest.raises(ExperimentError, match="season is flagged"):
        promote(lake, "half")
    assert promoted_config(lake) is None
    assert _query(lake.duckdb_path, "select count(*) from duckdb_schemas() "
                  "where schema_name = 'shot_dna'") == [(0,)]  # fmt: skip


def test_promote_copies_tables_and_run_rows(lake):
    exp = load(lake, "first")
    promote(lake, "first")
    assert _counts(lake.duckdb_path) == _counts(exp.db_path)
    assert all(_counts(lake.duckdb_path).values())
    runs = _query(
        lake.duckdb_path,
        "select module, version, step, season, status, message from ops.module_run order by id",
    )
    version = exp.module_version
    note = "promoted from first"
    assert runs == [
        ("shot_dna", version, "prepare", None, "ok", note),
        ("shot_dna", version, "season", "2023-24", "ok", note),
        ("shot_dna", version, "season", "2024-25", "ok", note),
        ("shot_dna", version, "finalize", None, "ok", note),
    ]
    assert promoted_config(lake) == exp.config
    assert load(lake, "first").promoted_at


def test_daily_run_after_promote_runs_only_current_season(lake):
    promote(lake, "first")
    assert _daily(lake) == [("season", "2025-26"), ("finalize", None)]


def test_promote_with_custom_settings_keeps_daily_incremental(lake):
    promote(lake, "first")
    promote(lake, "prior")  # over an earlier one
    config = promoted_config(lake)
    assert config.prior_mu == 0.1 and config.ks == (2, 3)
    assert module_version(config) == load(lake, "prior").module_version
    assert _daily(lake) == [("season", "2025-26"), ("finalize", None)]


def test_a_season_that_was_current_in_the_experiment_runs_again_after_it_ends(lake):
    promote(lake, "first")  # 2025-26 was not complete in the experiment
    assert _daily(lake, date(2026, 11, 1)) == [
        ("season", "2025-26"),
        ("season", "2026-27"),
        ("finalize", None),
    ]


def test_failed_promote_keeps_old_tables(lake, monkeypatch):
    promote(lake, "first")
    before = _counts(lake.duckdb_path)
    config = (lake.lake_dir / "promoted_config.json").read_text()
    from esa.modules.runner import StepLog

    real = StepLog.end

    def fail_at_the_end(self, *args, **kwargs):
        if self.step == "finalize":  # the tables are dropped and copied by now
            raise RuntimeError("disk full")
        real(self, *args, **kwargs)

    monkeypatch.setattr(StepLog, "end", fail_at_the_end)
    with pytest.raises(RuntimeError, match="disk full"):
        promote(lake, "prior")
    assert _counts(lake.duckdb_path) == before
    assert (lake.lake_dir / "promoted_config.json").read_text() == config
    assert sorted(p.name for p in lake.lake_dir.glob("promoted*")) == ["promoted_config.json"]
    assert load(lake, "prior").promoted_at is None


_HOLD = """
import sys
import time

import duckdb

con = duckdb.connect(sys.argv[1])
print("locked", flush=True)
time.sleep(60)
"""


@pytest.mark.parametrize("busy", ["warehouse", "experiment"])
def test_busy_file_gives_clear_error(lake, busy):
    path = lake.duckdb_path if busy == "warehouse" else load(lake, "first").db_path
    command = [sys.executable, "-c", _HOLD, str(path)]
    holder = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "locked"
        with pytest.raises(ExperimentError, match=f"{busy}.*busy.*try again"):
            promote(lake, "first")
    finally:
        holder.kill()
        holder.wait()
    assert promoted_config(lake) is None


@pytest.mark.parametrize("text", ["{not json", '{"nope": 1}'])
def test_a_broken_promoted_config_stops_the_run(tmp_path, text):
    # default settings would drop the promoted tables, so this must not pass in silence
    (tmp_path / "promoted_config.json").write_text(text)
    with pytest.raises(ExperimentError, match="promoted_config.json"):
        load_modules(Settings(lake_dir=tmp_path))


def test_runs_promote_command(lake):
    result = CliRunner().invoke(app, ["runs", "promote", "first"])
    assert result.exit_code == 0, result.output
    assert "esa daily" in result.output
    assert json.loads((lake.lake_dir / "promoted_config.json").read_text())["ks"] == [2, 3]
    assert "promoted" in CliRunner().invoke(app, ["runs", "list"]).output
    refused = CliRunner().invoke(app, ["runs", "promote", "nope"])
    assert refused.exit_code == 1 and "no experiment" in refused.output
    assert ShotDnaConfig().ks != (2, 3)  # the check above reads a custom value


def _promoted_version(settings):
    rows = _query(
        settings.duckdb_path,
        "select version from ops.module_run where step = 'prepare' order by id desc limit 1",
    )
    return rows[0][0]


def test_a_config_that_cannot_be_written_keeps_the_old_tables(lake, monkeypatch):
    promote(lake, "first")
    target = lake.lake_dir / "promoted_config.json"
    config = target.read_text()
    real = os.replace

    def fail_for_the_config(source, destination):
        if destination == target:
            raise OSError("read-only")
        real(source, destination)

    monkeypatch.setattr("esa.train.promote.os.replace", fail_for_the_config)
    with pytest.raises(OSError, match="read-only"):
        promote(lake, "prior")
    assert target.read_text() == config
    assert _promoted_version(lake) == load(lake, "first").module_version


@pytest.mark.parametrize("earlier", [True, False])
def test_a_failed_commit_puts_the_old_config_back(lake, monkeypatch, earlier):
    if earlier:
        promote(lake, "first")
    target = lake.lake_dir / "promoted_config.json"
    config = target.read_text() if earlier else None

    class FailsToCommit:
        def __init__(self, path):
            self._con = duckdb.connect(path)

        def execute(self, sql, *args):
            if sql == "commit":
                raise RuntimeError("disk full")
            return self._con.execute(sql, *args)

        def __getattr__(self, name):
            return getattr(self._con, name)

    fake = SimpleNamespace(
        connect=FailsToCommit, Error=duckdb.Error, IOException=duckdb.IOException
    )
    monkeypatch.setattr("esa.train.promote.duckdb", fake)
    with pytest.raises(RuntimeError, match="disk full"):
        promote(lake, "prior")
    assert (target.read_text() if target.exists() else None) == config
    assert sorted(p.name for p in lake.lake_dir.glob("promoted*")) == (
        ["promoted_config.json"] if earlier else []
    )
    if earlier:
        assert _promoted_version(lake) == load(lake, "first").module_version

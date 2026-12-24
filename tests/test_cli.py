import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pandas as pd
import pytest
from typer.testing import CliRunner

from esa.cli import _build, _run, app, load_modules
from esa.load.nba import SchemaError
from esa.load.retry import LoadError
from esa.modules.runner import StepResult, ensure_run_table
from esa.settings import Settings
from esa.warehouse.db import connect


@pytest.fixture(autouse=True)
def lake_in_tmp(tmp_path, monkeypatch):
    """No CLI test can touch the real lake."""
    monkeypatch.setenv("ESA_LAKE_DIR", str(tmp_path))
    monkeypatch.setenv("ESA_CALL_PAUSE_S", "0")


def _raise(exc):
    def fn(*args, **kwargs):
        raise exc

    return fn


def test_version_command():
    result = CliRunner().invoke(app, ["version"])
    assert result.exit_code == 0
    assert result.output.startswith("esa ")


def test_daily_stops_before_build_when_load_fails(monkeypatch):
    built = []
    monkeypatch.setattr("esa.cli.run_daily_load", _raise(LoadError("timeout")))
    monkeypatch.setattr("esa.cli.build_warehouse", lambda s: built.append(1))
    result = CliRunner().invoke(app, ["daily"])
    assert result.exit_code == 1 and "timeout" in result.output and built == []


def test_daily_runs_load_then_build_then_run(monkeypatch):
    order = []
    monkeypatch.setattr("esa.cli.run_daily_load", lambda s, now: order.append("load"))
    monkeypatch.setattr("esa.cli.build_warehouse", lambda s: order.append("build"))
    monkeypatch.setattr("esa.cli._run", lambda s: order.append("run"))
    result = CliRunner().invoke(app, ["daily"])
    assert result.exit_code == 0 and order == ["load", "build", "run"]


def test_daily_stops_before_run_when_build_fails(monkeypatch):
    ran = []
    monkeypatch.setattr("esa.cli.run_daily_load", lambda s, now: None)
    monkeypatch.setattr("esa.cli.build_warehouse", _raise(RuntimeError("dbt broke")))
    monkeypatch.setattr("esa.cli._run", lambda s: ran.append(1))
    result = CliRunner().invoke(app, ["daily"])
    assert result.exit_code == 1 and "dbt broke" in result.output and ran == []


def test_run_records_a_run_log_row(monkeypatch):
    monkeypatch.setattr("esa.cli.load_modules", lambda settings: [])
    assert CliRunner().invoke(app, ["run"]).exit_code == 0
    con = connect(Settings())
    assert con.sql("select command, status from ops.run_log").fetchall() == [("run", "ok")]


def test_failed_run_is_recorded_and_exits_1(monkeypatch):
    monkeypatch.setattr("esa.cli.load_modules", lambda settings: [])
    monkeypatch.setattr("esa.cli.run_modules", _raise(RuntimeError("model broke")))
    result = CliRunner().invoke(app, ["run"])
    assert result.exit_code == 1 and "model broke" in result.output
    con = connect(Settings())
    assert con.sql("select status, message from ops.run_log").fetchall() == [
        ("failed", "model broke")
    ]


def test_interrupted_run_is_recorded_as_failed(monkeypatch):
    monkeypatch.setattr("esa.cli.load_modules", lambda settings: [])
    monkeypatch.setattr("esa.cli.run_modules", _raise(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        _run(Settings())
    con = connect(Settings())
    assert con.sql("select status, message from ops.run_log").fetchall() == [
        ("failed", "KeyboardInterrupt")
    ]


def test_run_prints_one_line_for_each_step(monkeypatch):
    def fake(con, modules, *, first_season, today, on_step):
        on_step(StepResult("toy", "season", "2025-26", "ok", 1.25))
        on_step(StepResult("toy", "finalize", None, "ok", 0.5))
        return []

    monkeypatch.setattr("esa.cli.load_modules", lambda settings: [])
    monkeypatch.setattr("esa.cli.run_modules", fake)
    result = CliRunner().invoke(app, ["run"])
    assert "toy season 2025-26 ok 1.2s" in result.output
    assert "toy finalize - ok 0.5s" in result.output


def _shot_dna(monkeypatch, *, promoted_version=None):
    """Run `esa run` with a stand-in for Shot DNA. Return the result and the modules that ran."""
    module = SimpleNamespace(manifest=SimpleNamespace(name="shot_dna", version="1.0.0+abc"))
    other = SimpleNamespace(manifest=SimpleNamespace(name="toy", version="1"))
    if promoted_version:
        con = connect(Settings())
        ensure_run_table(con)
        con.execute(
            "insert into ops.module_run (module, version, step, status, started_at, finished_at) "
            "values ('shot_dna', ?, 'prepare', 'ok', now(), now())",
            [promoted_version],
        )
        con.close()
    ran = []
    monkeypatch.setattr("esa.cli.load_modules", lambda settings: [module, other])
    monkeypatch.setattr(
        "esa.cli.run_modules",
        lambda con, modules, **kw: ran.extend(m.manifest.name for m in modules),
    )
    return CliRunner().invoke(app, ["run"]), ran


def test_run_skips_shot_dna_before_the_first_promote(monkeypatch):
    result, ran = _shot_dna(monkeypatch)
    assert result.exit_code == 0 and ran == ["toy"]
    assert "shot_dna skipped" in result.output and "esa runs promote" in result.output


def test_run_skips_shot_dna_if_the_model_code_is_newer_than_the_promoted_run(monkeypatch):
    result, ran = _shot_dna(monkeypatch, promoted_version="0.9.0+abc")
    assert result.exit_code == 0 and ran == ["toy"]
    assert "shot_dna skipped" in result.output and "0.9.0+abc" in result.output


def test_run_includes_shot_dna_after_a_promote(monkeypatch):
    result, ran = _shot_dna(monkeypatch, promoted_version="1.0.0+abc")
    assert result.exit_code == 0 and ran == ["shot_dna", "toy"]
    assert "skipped" not in result.output


def test_load_modules_returns_the_registry_modules():
    from esa.modules.registry import MODULES

    modules = load_modules(Settings())  # nothing is promoted: the default settings
    assert [m.manifest for m in modules] == [m.manifest for m in MODULES]


def test_daily_build_row_has_its_own_start_and_finish_time(monkeypatch):
    times = iter(datetime(2026, 11, 22, 10, minute) for minute in range(10))
    monkeypatch.setattr("esa.cli.utc_now", lambda: next(times))
    monkeypatch.setattr("esa.cli.run_daily_load", lambda s, now: None)
    monkeypatch.setattr("esa.cli.build_warehouse", lambda s: None)
    monkeypatch.setattr("esa.cli._run", lambda s: None)
    assert CliRunner().invoke(app, ["daily"]).exit_code == 0
    con = connect(Settings())
    # 10:00 is the start of the load, so the build starts at 10:01
    assert con.sql("select started_at, finished_at from ops.run_log").fetchall() == [
        (datetime(2026, 11, 22, 10, 1), datetime(2026, 11, 22, 10, 2))
    ]


def test_build_records_a_run_log_row(monkeypatch):
    monkeypatch.setattr("esa.cli.build_warehouse", lambda s: None)
    assert CliRunner().invoke(app, ["build"]).exit_code == 0
    con = connect(Settings())
    assert con.sql("select command, status from ops.run_log").fetchall() == [("build", "ok")]


def test_failed_build_is_recorded_and_exits_1(monkeypatch):
    monkeypatch.setattr("esa.cli.build_warehouse", _raise(RuntimeError("dbt broke")))
    result = CliRunner().invoke(app, ["build"])
    assert result.exit_code == 1 and "dbt broke" in result.output
    con = connect(Settings())
    assert con.sql("select status, message from ops.run_log").fetchall() == [
        ("failed", "dbt broke")
    ]


def test_interrupted_build_is_recorded(monkeypatch):
    monkeypatch.setattr("esa.cli.build_warehouse", _raise(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):
        _build(Settings())
    con = connect(Settings())
    assert con.sql("select status, message from ops.run_log").fetchall() == [
        ("failed", "KeyboardInterrupt")
    ]


def test_load_backfill_flag(monkeypatch):
    called = []
    monkeypatch.setattr("esa.cli.run_backfill", lambda s, now: called.append("backfill"))
    monkeypatch.setattr("esa.cli.run_daily_load", lambda s, now: called.append("daily"))
    CliRunner().invoke(app, ["load", "--backfill"])
    assert called == ["backfill"]


@pytest.fixture
def new_york_time(monkeypatch):
    """A local zone that is never UTC, so a test can see local time used as UTC."""
    monkeypatch.setenv("TZ", "America/New_York")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


def test_load_uses_utc_time(monkeypatch, new_york_time):
    # Local time goes back one hour in autumn, so a later load could look older.
    times = []
    monkeypatch.setattr("esa.cli.run_daily_load", lambda s, now: times.append(now))
    CliRunner().invoke(app, ["load"])
    utc = datetime.now(UTC).replace(tzinfo=None)
    assert times[0].tzinfo is None and abs(times[0] - utc) < timedelta(seconds=5)


def test_load_without_flag_is_the_daily_load(monkeypatch):
    called = []
    monkeypatch.setattr("esa.cli.run_backfill", lambda s, now: called.append("backfill"))
    monkeypatch.setattr("esa.cli.run_daily_load", lambda s, now: called.append("daily"))
    CliRunner().invoke(app, ["load"])
    assert called == ["daily"]


def test_probe_reports_each_source_and_fails_on_error(monkeypatch):
    ok = pd.DataFrame({"a": [1, 2]})
    monkeypatch.setattr("esa.cli.fetch_index", lambda s: {"shotdetail_2015": "u"})
    monkeypatch.setattr("esa.cli.fetch_shots", lambda *a: ok)
    monkeypatch.setattr("esa.cli.fetch_game_log", lambda *a: ok)
    monkeypatch.setattr("esa.cli.fetch_player_index", _raise(SchemaError("missing: HEIGHT")))
    result = CliRunner().invoke(app, ["probe"])
    assert result.exit_code == 1
    assert "nba_shots" in result.output and "missing: HEIGHT" in result.output


def test_probe_succeeds_when_all_sources_answer(monkeypatch):
    ok = pd.DataFrame({"a": [1, 2]})
    monkeypatch.setattr("esa.cli.fetch_index", lambda s: {"shotdetail_2015": "u"})
    for name in ("fetch_shots", "fetch_game_log", "fetch_player_index"):
        monkeypatch.setattr(f"esa.cli.{name}", lambda *a: ok)
    result = CliRunner().invoke(app, ["probe"])
    assert result.exit_code == 0 and result.output.count("OK") == 4


@pytest.mark.parametrize("command", ["load", "build", "daily", "probe"])
def test_bad_setting_gives_a_clear_error(monkeypatch, command):
    monkeypatch.setenv("ESA_LOOKBACK_DAYS", "abc")
    result = CliRunner().invoke(app, [command])
    assert result.exit_code == 1
    assert result.output.startswith("error: ") and "lookback_days" in result.output
    assert isinstance(result.exception, SystemExit)  # not a traceback

import json
from datetime import datetime, timedelta

import duckdb
import pytest
from typer.testing import CliRunner

from esa.backup import BackupError, back_up_raw, back_up_warehouse
from esa.cli import app
from esa.settings import Settings

NOW = datetime(2026, 12, 24, 10, 0)


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("ESA_LAKE_DIR", str(tmp_path / "lake"))
    monkeypatch.setenv("ESA_BACKUP_DIR", str(tmp_path / "backup"))
    return Settings()


def _raw(settings, name="nba_shots/2024-25/a.parquet", data=b"shots"):
    path = settings.raw_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _warehouse(settings, value=1):
    settings.lake_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(settings.duckdb_path))
    con.execute(f"create or replace table t as select {value} as x")
    con.close()


def _saved_value(folder):
    con = duckdb.connect(str(folder / "warehouse.duckdb"), read_only=True)
    try:
        return con.execute("select x from t").fetchone()[0]
    finally:
        con.close()


def test_raw_copies_only_new_files(settings):
    _raw(settings)
    assert back_up_raw(settings) == 1
    assert back_up_raw(settings) == 0
    _raw(settings, "nba_shots/2025-26/b.parquet")
    assert back_up_raw(settings) == 1


def test_raw_backup_keeps_a_file_that_was_deleted(settings):
    path = _raw(settings)
    back_up_raw(settings)
    path.unlink()
    back_up_raw(settings)
    saved = settings.backup_dir / "raw/nba_shots/2024-25/a.parquet"
    assert saved.read_bytes() == b"shots"


def test_raw_backup_does_not_replace_a_file_that_changed(settings):
    _raw(settings)
    back_up_raw(settings)
    _raw(settings, data=b"wrong")
    _raw(settings, "nba_shots/2025-26/b.parquet")
    with pytest.raises(BackupError, match=r"a\.parquet"):
        back_up_raw(settings)
    saved = settings.backup_dir / "raw/nba_shots"
    assert (saved / "2024-25/a.parquet").read_bytes() == b"shots"
    assert (saved / "2025-26/b.parquet").exists()  # the good new file is still saved


def test_warehouse_copy_opens_and_has_the_promoted_settings(settings):
    _warehouse(settings, 7)
    (settings.lake_dir / "promoted_config.json").write_text(json.dumps({"seed": 1}))
    folder = back_up_warehouse(settings, NOW)
    assert folder == settings.backup_dir / "warehouse/2026-12-24"
    assert _saved_value(folder) == 7
    assert json.loads((folder / "promoted_config.json").read_text()) == {"seed": 1}


def test_warehouse_second_copy_of_a_day_replaces_the_first(settings):
    _warehouse(settings, 1)
    back_up_warehouse(settings, NOW)
    _warehouse(settings, 2)
    folder = back_up_warehouse(settings, NOW)
    assert _saved_value(folder) == 2


def test_warehouse_keeps_the_last_seven_days_and_other_folders(settings):
    _warehouse(settings)
    other = settings.backup_dir / "warehouse/my-own-copy"
    other.mkdir(parents=True)
    for day in range(9):
        back_up_warehouse(settings, NOW + timedelta(days=day))
    names = sorted(p.name for p in other.parent.iterdir())
    assert names == [f"2026-12-{d}" for d in range(26, 32)] + ["2027-01-01", "my-own-copy"]


def test_a_failed_copy_keeps_the_last_good_one(settings, monkeypatch):
    _warehouse(settings, 1)
    folder = back_up_warehouse(settings, NOW)

    def full(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("esa.backup.shutil.copyfile", full)
    with pytest.raises(OSError, match="disk full"):
        back_up_warehouse(settings, NOW)
    assert _saved_value(folder) == 1
    assert [p.name for p in folder.parent.iterdir()] == ["2026-12-24"]


def test_no_warehouse_gives_no_copy(settings):
    assert back_up_warehouse(settings, NOW) is None
    assert not settings.duckdb_path.exists()


def test_backup_command(settings):
    _raw(settings)
    _warehouse(settings)
    result = CliRunner().invoke(app, ["backup"])
    assert result.exit_code == 0 and str(settings.backup_dir) in result.output
    assert (settings.backup_dir / "raw/nba_shots/2024-25/a.parquet").exists()


def test_backup_command_fails_with_nothing_to_save(settings):
    result = CliRunner().invoke(app, ["backup"])
    assert result.exit_code == 1 and "no raw files" in result.output


def test_load_saves_the_raw_files(settings, monkeypatch):
    monkeypatch.setattr("esa.cli.run_daily_load", lambda s, now: _raw(s))
    assert CliRunner().invoke(app, ["load"]).exit_code == 0
    assert (settings.backup_dir / "raw/nba_shots/2024-25/a.parquet").exists()


@pytest.mark.parametrize("command", ["build", "run", "daily"])
def test_commands_that_change_the_warehouse_save_it(settings, monkeypatch, command):
    monkeypatch.setattr("esa.cli.run_daily_load", lambda s, now: _raw(s))
    monkeypatch.setattr("esa.cli._build", _warehouse)
    monkeypatch.setattr("esa.cli._run", _warehouse)
    assert CliRunner().invoke(app, [command]).exit_code == 0
    assert len(list((settings.backup_dir / "warehouse").iterdir())) == 1


def test_promote_saves_the_warehouse(settings, monkeypatch):
    monkeypatch.setattr("esa.train.cli.promote", lambda s, name: _warehouse(s))
    assert CliRunner().invoke(app, ["runs", "promote", "first"]).exit_code == 0
    assert len(list((settings.backup_dir / "warehouse").iterdir())) == 1

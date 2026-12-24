import pytest

from esa.settings import Settings


def test_paths_derive_from_lake_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("ESA_LAKE_DIR", str(tmp_path))
    s = Settings()
    assert s.raw_dir == tmp_path / "raw"
    assert s.duckdb_path == tmp_path / "warehouse.duckdb"
    assert (s.first_season, s.lookback_days) == (2015, 3)


def test_train_workers_default_and_env(monkeypatch):
    assert Settings().train_workers == 4
    monkeypatch.setenv("ESA_TRAIN_WORKERS", "2")
    assert Settings().train_workers == 2
    monkeypatch.setenv("ESA_TRAIN_WORKERS", "0")
    with pytest.raises(ValueError, match="train_workers"):
        Settings()

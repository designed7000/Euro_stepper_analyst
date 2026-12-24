import pytest


@pytest.fixture(autouse=True)
def backup_in_tmp(tmp_path, monkeypatch):
    """No test can touch the real backup folder."""
    monkeypatch.setenv("ESA_BACKUP_DIR", str(tmp_path / "backup"))

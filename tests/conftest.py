import pytest


@pytest.fixture(autouse=True)
def backup_in_tmp(tmp_path, monkeypatch):
    """No test can touch the real backup folder."""
    monkeypatch.setenv("ESA_BACKUP_DIR", str(tmp_path / "backup"))


# These files fit models. `pytest -m "not slow"` leaves them out.
_SLOW_FILES = {
    "tests/modules/shot_dna/test_diet.py",
    "tests/modules/shot_dna/test_making.py",
    "tests/modules/shot_dna/test_module.py",
    "tests/train/test_cli.py",
    "tests/train/test_promote.py",
    "tests/train/test_stages.py",
}


def pytest_collection_modifyitems(config, items):
    for item in items:
        if item.path.relative_to(config.rootpath).as_posix() in _SLOW_FILES:
            item.add_marker(pytest.mark.slow)

"""Copies of the raw files and the warehouse, in a folder outside the project.

They protect from a deleted or damaged lake. They are on the same disk by default,
so they do not protect from a disk that fails.
"""

import filecmp
import os
import shutil
from datetime import date, datetime
from pathlib import Path

from esa.settings import Settings
from esa.warehouse.db import connect

KEEP_DAYS = 7
_PARTIAL = ".partial"


class BackupError(Exception):
    """A raw file is not the same as its copy."""


def back_up_raw(settings: Settings) -> int:
    """Copy each new raw file and return the number of copies.

    Raw files never change, so a copy is never replaced or deleted. Raises
    BackupError, after the new files are copied, if a file differs from its copy.
    """
    target_dir = settings.backup_dir / "raw"
    copied, changed = 0, []
    for source in sorted(settings.raw_dir.rglob("*.parquet")):
        name = source.relative_to(settings.raw_dir)
        target = target_dir / name
        if target.exists():
            if not filecmp.cmp(source, target, shallow=False):
                changed.append(str(name))
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + _PARTIAL)
        shutil.copyfile(source, partial)
        os.replace(partial, target)
        copied += 1
    if changed:
        raise BackupError(
            f"raw files differ from their copies in {target_dir}: {', '.join(changed)}. "
            "The copies were not changed."
        )
    return copied


def _dated_folders(root: Path) -> list[Path]:
    """The folders that this module made, oldest first. Other folders are not ours."""
    found = []
    for path in root.iterdir():
        try:
            is_ours = date.fromisoformat(path.name).isoformat() == path.name
        except ValueError:
            continue
        if is_ours and path.is_dir():
            found.append(path)
    return sorted(found)


def back_up_warehouse(settings: Settings, now: datetime) -> Path | None:
    """Copy the warehouse into the folder of today, and keep the last KEEP_DAYS folders.

    Returns the folder, or None if there is no warehouse. A failed copy leaves the
    earlier copies as they were.
    """
    if not settings.duckdb_path.exists():
        return None
    root = settings.backup_dir / "warehouse"
    folder = root / now.date().isoformat()
    partial = root / (folder.name + _PARTIAL)
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    try:
        con = connect(settings)  # holds the lock: no other process can write during the copy
        try:
            con.execute("checkpoint")  # moves all changes into the one file
            shutil.copyfile(settings.duckdb_path, partial / settings.duckdb_path.name)
        finally:
            con.close()
        config = settings.lake_dir / "promoted_config.json"  # `esa daily` needs it too
        if config.exists():
            shutil.copyfile(config, partial / config.name)
        if folder.exists():
            shutil.rmtree(folder)
        os.replace(partial, folder)
    finally:
        shutil.rmtree(partial, ignore_errors=True)

    for old in _dated_folders(root)[:-KEEP_DAYS]:
        shutil.rmtree(old)
    return folder

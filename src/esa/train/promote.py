"""Put an approved experiment into the warehouse, and remember its settings for `esa daily`."""

import json
import os
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import duckdb

from esa.clock import utc_now
from esa.modules.context import create_outputs, quote
from esa.modules.runner import StepLog, ensure_run_table, published_seasons
from esa.modules.shot_dna.config import ShotDnaConfig
from esa.seasons import season_label, season_start_year
from esa.settings import Settings
from esa.train.experiment import (
    STAGES,
    Experiment,
    ExperimentError,
    check_code_version,
    config_from,
    load,
    save,
)


def _config_path(settings: Settings) -> Path:
    return settings.lake_dir / "promoted_config.json"


def promoted_config(settings: Settings) -> ShotDnaConfig | None:
    """The settings of the promoted experiment. None if nothing was promoted."""
    path = _config_path(settings)
    try:
        return config_from(json.loads(path.read_text()))
    except FileNotFoundError:
        return None
    except (ValueError, TypeError, AttributeError) as exc:
        # Not the default settings: they would drop the promoted tables.
        raise ExperimentError(
            f"cannot read {path}: {exc}; run `esa runs promote <name>` again"
        ) from exc


def _busy(exc: duckdb.Error, what: str) -> Exception:
    if "lock" in str(exc).lower():
        return ExperimentError(f"the {what} is busy; try again")
    return exc


def _copy(con: duckdb.DuckDBPyConnection, exp: Experiment, now: Callable[[], datetime]) -> None:
    """Replace the module schema, and record the runs that `esa daily` must not do again."""
    from esa.modules.shot_dna.module import manifest_for  # imports jax, which is slow

    manifest = manifest_for(exp.config)
    schema = quote(manifest.name)
    con.execute(f"drop schema if exists {schema} cascade")
    create_outputs(con, manifest)
    for table in manifest.outputs:
        columns = ", ".join(quote(c) for c in table.column_names)
        con.execute(
            f"insert into {schema}.{quote(table.name)} ({columns}) "
            f"select {columns} from experiment.{schema}.{quote(table.name)}"
        )

    ensure_run_table(con)
    log = StepLog(con, manifest, now, lambda result: None)
    # No row for the season that was current in the experiment: it had only a part of its
    # games. `esa daily` runs the current season anyway, and runs this one after it ends.
    current = season_label(season_start_year(exp.as_of))
    seasons = published_seasons(exp.first_season, exp.as_of)
    steps = [("prepare", None), *(("season", s) for s in seasons if s != current)]
    for step, season in [*steps, ("finalize", None)]:
        log.begin(step, season)
        log.end("ok", f"promoted from {exp.name}")


def _put_back(target: Path, previous: bytes | None) -> None:
    """Restore the config file as it was before the promote."""
    if previous is None:
        target.unlink(missing_ok=True)
        return
    temporary = target.with_suffix(".json.tmp")
    temporary.write_bytes(previous)
    os.replace(temporary, target)


def promote(settings: Settings, name: str, *, now: Callable[[], datetime] = utc_now) -> None:
    """Copy an approved experiment into the warehouse in one transaction."""
    exp = load(settings, name)
    for stage in STAGES:
        if exp.stages[stage] != "approved":
            raise ExperimentError(f"cannot promote {name}: {stage} is {exp.stages[stage]}")
    check_code_version(exp)

    try:
        con = duckdb.connect(str(settings.duckdb_path))
    except duckdb.IOException as exc:
        raise _busy(exc, "warehouse (is esa daily running?)") from exc
    target = _config_path(settings)
    temporary = target.with_suffix(".json.tmp")
    try:
        source = str(exp.db_path).replace("'", "''")
        try:
            con.execute(f"attach '{source}' as experiment (read_only)")
        except duckdb.Error as exc:
            raise _busy(exc, "experiment") from exc
        temporary.write_text(json.dumps(asdict(exp.config), indent=2) + "\n")
        previous = target.read_bytes() if target.exists() else None
        con.execute("begin transaction")
        _copy(con, exp, now)
        # The config goes first, while the tables can still roll back. If it were written
        # after the commit and failed, `esa daily` would drop the promoted tables.
        os.replace(temporary, target)
        try:
            con.execute("commit")
        except BaseException:  # also Ctrl-C
            _put_back(target, previous)
            raise
    finally:
        con.close()  # an open transaction rolls back
        temporary.unlink(missing_ok=True)

    exp.promoted_at = now().isoformat(timespec="seconds")
    save(exp)

"""The module runner: checks the manifests and runs each module in one transaction."""

import contextlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime

import duckdb

from esa.clock import utc_now
from esa.modules.context import Context, create_outputs, quote, stored_columns
from esa.modules.contract import (
    Manifest,
    ManifestError,
    Module,
    ModuleError,
    check_manifest,
)
from esa.seasons import season_label, season_start_year
from esa.warehouse import run_log


class ModuleRunError(ModuleError):
    """A step of a module failed. The outputs of the module stay as the last good run."""


@dataclass
class StepResult:
    module: str
    step: str
    season: str | None
    status: str
    seconds: float


def order_modules(modules: Sequence[Module]) -> list[Module]:
    """Check the manifests and sort the modules so that each comes after its inputs."""
    by_name: dict[str, Module] = {}
    for module in modules:
        check_manifest(module.manifest)
        name = module.manifest.name
        if name in by_name:
            raise ManifestError(f"module {name} is registered more than one time")
        by_name[name] = module

    dependencies = {name: _dependencies(m.manifest, by_name) for name, m in by_name.items()}
    ordered: list[Module] = []
    done: set[str] = set()
    remaining = list(by_name)
    while remaining:
        # The first ready module in registry order keeps independent modules in sequence.
        ready = next((n for n in remaining if done.issuperset(dependencies[n])), None)
        if ready is None:
            raise ManifestError(f"module cycle: {_cycle(remaining, dependencies, done)}")
        remaining.remove(ready)
        done.add(ready)
        ordered.append(by_name[ready])
    return ordered


def _cycle(remaining: list[str], dependencies: dict[str, list[str]], done: set[str]) -> str:
    """Follow unmet dependencies until a module repeats, and return that path."""
    path = [remaining[0]]
    while True:
        following = next(d for d in dependencies[path[-1]] if d not in done)
        if following in path:
            return " -> ".join([*path[path.index(following) :], following])
        path.append(following)


def _dependencies(manifest: Manifest, by_name: dict[str, Module]) -> list[str]:
    dependencies = []
    for value in manifest.inputs:
        schema, table = value.split(".")
        if schema == "core":
            continue
        other = by_name.get(schema)
        if other is None or table not in {t.name for t in other.manifest.outputs}:
            raise ManifestError(f"{manifest.name}: unknown input {value}")
        dependencies.append(schema)
    return dependencies


def published_seasons(first_season: int, today: date) -> tuple[str, ...]:
    """Return each season from the first season to the season of today."""
    return tuple(season_label(year) for year in range(first_season, season_start_year(today) + 1))


def ensure_run_table(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("create schema if not exists ops")
    con.execute("create sequence if not exists ops.module_run_seq")
    con.execute(
        """
        create table if not exists ops.module_run (
            id bigint not null default nextval('ops.module_run_seq'),
            module varchar not null,
            version varchar not null,
            step varchar not null,
            season varchar,
            status varchar not null,
            started_at timestamp not null,
            finished_at timestamp not null,
            message varchar
        )
        """
    )


def prepared_version(con: duckdb.DuckDBPyConnection, module: str) -> str | None:
    """The version of the stored results of a module. None if it never ran."""
    # fetchall: a fetchone leaves the result open, and con.register then fails.
    rows = con.execute(
        """
        select version from ops.module_run
        where module = ? and step = 'prepare' and status = 'ok'
        order by id desc
        limit 1
        """,
        [module],
    ).fetchall()
    return rows[0][0] if rows else None


def done_seasons(con: duckdb.DuckDBPyConnection, module: str, version: str) -> set[str]:
    """Seasons with an ok row since the latest prepare. Older rows describe dropped tables."""
    rows = con.execute(
        """
        select distinct season from ops.module_run
        where module = ? and version = ? and step = 'season' and status = 'ok'
          and id > (
              select max(id) from ops.module_run
              where module = ? and step = 'prepare' and status = 'ok'
          )
        """,
        [module, version, module],
    ).fetchall()
    return {row[0] for row in rows}


def _has_season_rows(con: duckdb.DuckDBPyConnection, manifest: Manifest, season: str) -> bool:
    """False if each by-season output is empty for the season, for example before a backfill."""
    tables = [t for t in manifest.outputs if t.by_season]
    if not tables:
        return True
    return any(
        con.execute(
            f"select 1 from {quote(manifest.name)}.{quote(t.name)} where season = ? limit 1",
            [season],
        ).fetchall()
        for t in tables
    )


def _check_tables_exist(con: duckdb.DuckDBPyConnection, manifest: Manifest) -> None:
    """A table that is new with no new version would have no rows for past seasons."""
    for table in manifest.outputs:
        if stored_columns(con, manifest.name, table.name) is None:
            raise ManifestError(
                f"{manifest.name}.{table.name}: new table; change the module version"
            )


class StepLog:
    """Writes one ops.module_run row for each step and reports the step."""

    def __init__(
        self,
        con: duckdb.DuckDBPyConnection,
        manifest: Manifest,
        now: Callable[[], datetime],
        report: Callable[[StepResult], None],
    ) -> None:
        self._con = con
        self._manifest = manifest
        self._now = now
        self._report = report
        self.step = "setup"
        self.season: str | None = None
        self._started = now()

    def begin(self, step: str, season: str | None = None) -> None:
        self.step, self.season, self._started = step, season, self._now()

    def end(self, status: str = "ok", message: str | None = None) -> None:
        finished = self._now()
        self._con.execute(
            """
            insert into ops.module_run
                (module, version, step, season, status, started_at, finished_at, message)
            values (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                self._manifest.name,
                self._manifest.version,
                self.step,
                self.season,
                status,
                self._started,
                finished,
                message,
            ],
        )
        seconds = (finished - self._started).total_seconds()
        self._report(StepResult(self._manifest.name, self.step, self.season, status, seconds))


def _core_fingerprint(con: duckdb.DuckDBPyConnection) -> dict[str, tuple]:
    """Columns, row count and hash of each table in core. The order of the rows has no effect."""
    names = con.execute(
        "select table_name from information_schema.tables where table_schema = 'core'"
    ).fetchall()
    return {
        name: (
            stored_columns(con, "core", name),
            con.execute(f"select count(*), sum(hash(t)) from core.{quote(name)} t").fetchall(),
        )
        for (name,) in names
    }


def _changed(before: dict[str, tuple], after: dict[str, tuple]) -> str:
    """The names of the core tables that differ, as text. Empty if there are none."""
    names = sorted(before.keys() | after.keys())
    return ", ".join(name for name in names if before.get(name) != after.get(name))


def _run_module(
    con: duckdb.DuckDBPyConnection,
    module: Module,
    seasons: tuple[str, ...],
    current: str,
    now: Callable[[], datetime],
    report: Callable[[StepResult], None],
) -> None:
    manifest = module.manifest
    ctx = Context(con, manifest, published_seasons=seasons, current_season=current)
    log = StepLog(con, manifest, now, report)
    core = _core_fingerprint(con)

    con.execute("begin transaction")
    try:
        is_new = prepared_version(con, manifest.name) != manifest.version
        if is_new:
            con.execute(f"drop schema if exists {quote(manifest.name)} cascade")
        else:
            _check_tables_exist(con, manifest)
        create_outputs(con, manifest)
        if is_new:
            log.begin("prepare")
            module.prepare(ctx)
            log.end()

        # After a new version, old 'ok' rows of the same version describe dropped tables.
        done = set() if is_new else done_seasons(con, manifest.name, manifest.version)
        for season in seasons:
            if (
                season == current
                or season not in done
                or not _has_season_rows(con, manifest, season)
            ):
                log.begin("season", season)
                module.run_season(ctx, season)
                log.end()

        log.begin("finalize")
        module.finalize(ctx)
        log.end()
        # The Context does not permit this, but Python cannot stop code that goes around it.
        if changed := _changed(core, _core_fingerprint(con)):
            raise ModuleError(f"the module changed core ({changed})")
        con.execute("commit")
    except BaseException as exc:
        # A failed commit has already ended the transaction.
        with contextlib.suppress(duckdb.TransactionException):
            con.execute("rollback")
        message = run_log.error_message(exc)
        # The rollback cannot undo a change that the module committed itself.
        with contextlib.suppress(duckdb.Error):
            if changed := _changed(core, _core_fingerprint(con)):
                message += (
                    f". core is still changed ({changed}): "
                    "run `esa build`, or restore the warehouse from the backup"
                )
        # A dead connection must not hide the cause of the failure.
        with contextlib.suppress(duckdb.Error):
            log.end("failed", message)
        if isinstance(exc, ManifestError) or not isinstance(exc, Exception):
            raise
        where = " ".join(part for part in (manifest.name, log.step, log.season) if part)
        raise ModuleRunError(f"{where}: {message}") from exc


def run_modules(
    con: duckdb.DuckDBPyConnection,
    modules: Sequence[Module],
    *,
    first_season: int,
    today: date,
    now: Callable[[], datetime] = utc_now,
    on_step: Callable[[StepResult], None] | None = None,
) -> list[StepResult]:
    """Run each module in dependency order. The first failure stops the run."""
    ordered = order_modules(modules)
    seasons = published_seasons(first_season, today)
    current = season_label(season_start_year(today))
    ensure_run_table(con)

    results: list[StepResult] = []

    def report(result: StepResult) -> None:
        results.append(result)
        if on_step is not None:
            # A failed print (a closed pipe) must not roll back the run or hide its cause.
            with contextlib.suppress(Exception):
                on_step(result)

    for module in ordered:
        _run_module(con, module, seasons, current, now, report)
    return results

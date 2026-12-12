"""The module runner: checks the manifests and runs each module in one transaction."""

import contextlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime

import duckdb

from esa.clock import utc_now
from esa.modules.context import Context, create_outputs, quote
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

    ordered: list[Module] = []
    done: set[str] = set()
    path: list[str] = []

    def visit(name: str) -> None:
        if name in done:
            return
        if name in path:
            cycle = [*path[path.index(name) :], name]
            raise ManifestError(f"module cycle: {' -> '.join(cycle)}")
        path.append(name)
        for dependency in _dependencies(by_name[name].manifest, by_name):
            visit(dependency)
        path.pop()
        done.add(name)
        ordered.append(by_name[name])

    for name in by_name:
        visit(name)
    return ordered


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
    return tuple(
        season_label(year) for year in range(first_season, season_start_year(today) + 1)
    )


def _ensure_table(con: duckdb.DuckDBPyConnection) -> None:
    con.execute("create schema if not exists ops")
    con.execute(
        """
        create table if not exists ops.module_run (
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


def _prepared_version(con: duckdb.DuckDBPyConnection, module: str) -> str | None:
    row = con.execute(
        """
        select version from ops.module_run
        where module = ? and step = 'prepare' and status = 'ok'
        order by finished_at desc, rowid desc
        limit 1
        """,
        [module],
    ).fetchone()
    return row[0] if row else None


def _done_seasons(con: duckdb.DuckDBPyConnection, module: str, version: str) -> set[str]:
    rows = con.execute(
        """
        select distinct season from ops.module_run
        where module = ? and version = ? and step = 'season' and status = 'ok'
        """,
        [module, version],
    ).fetchall()
    return {row[0] for row in rows}


class _StepLog:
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
            "insert into ops.module_run values (?, ?, ?, ?, ?, ?, ?, ?)",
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
    log = _StepLog(con, manifest, now, report)

    con.execute("begin transaction")
    try:
        is_new = _prepared_version(con, manifest.name) != manifest.version
        if is_new:
            con.execute(f"drop schema if exists {quote(manifest.name)} cascade")
        create_outputs(con, manifest)
        if is_new:
            log.begin("prepare")
            module.prepare(ctx)
            log.end()

        # After a new version, old 'ok' rows of the same version describe dropped tables.
        done = set() if is_new else _done_seasons(con, manifest.name, manifest.version)
        for season in seasons:
            if season == current or season not in done:
                log.begin("season", season)
                module.run_season(ctx, season)
                log.end()

        log.begin("finalize")
        module.finalize(ctx)
        log.end()
        con.execute("commit")
    except BaseException as exc:
        # A failed commit has already ended the transaction.
        with contextlib.suppress(duckdb.TransactionException):
            con.execute("rollback")
        message = run_log.error_message(exc)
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
    _ensure_table(con)

    results: list[StepResult] = []

    def report(result: StepResult) -> None:
        results.append(result)
        if on_step is not None:
            on_step(result)

    for module in ordered:
        _run_module(con, module, seasons, current, now, report)
    return results

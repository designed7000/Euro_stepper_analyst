"""Command line entry point for the esa platform."""

from collections.abc import Callable
from datetime import datetime, timedelta
from importlib.metadata import version as package_version

import duckdb
import typer

from esa.backup import back_up_raw, back_up_warehouse
from esa.clock import utc_now
from esa.load.archive import fetch_index
from esa.load.nba import fetch_game_log, fetch_player_index, fetch_shots
from esa.load.raw_store import GAME_LOG, PLAYER_INDEX, SHOTS
from esa.load.run import run_backfill, run_daily_load
from esa.modules.contract import Module
from esa.modules.runner import StepResult, ensure_run_table, prepared_version, run_modules
from esa.seasons import season_label, season_start_year
from esa.settings import Settings
from esa.train.cli import runs_app, train_app
from esa.train.promote import promoted_config
from esa.warehouse import run_log
from esa.warehouse.build import build_warehouse
from esa.warehouse.db import connect

# The owner trains these in stages and approves each one, so a run must not train them.
_TRAINED_MODULES = {"shot_dna"}

app = typer.Typer(no_args_is_help=True, add_completion=False)
app.add_typer(train_app, name="train")
app.add_typer(runs_app, name="runs")


@app.callback()
def main() -> None:
    """Euro Stepper Analyst data platform."""


def _fail(exc: Exception) -> typer.Exit:
    typer.echo(f"error: {exc}", err=True)
    return typer.Exit(code=1)


def _load(settings: Settings, now: datetime, backfill: bool) -> None:
    if backfill:
        run_backfill(settings, now)
    else:
        run_daily_load(settings, now)


def _build(settings: Settings) -> None:
    """Build the warehouse and record the run, with its own start and finish time.

    The run log connection is closed during the build: dbt runs in its own
    process, and DuckDB permits only one process to write to a file.
    """
    con = connect(settings)
    try:
        run_log.ensure(con)
        run_id = run_log.start(con, "build", None, utc_now())
    finally:
        con.close()

    error: BaseException | None = None
    try:
        build_warehouse(settings)
    except BaseException as exc:  # noqa: BLE001 - also Ctrl-C: recorded, then raised again
        error = exc

    con = connect(settings)
    try:
        run_log.finish(
            con,
            run_id,
            status="failed" if error else "ok",
            last_game_date=None,
            message=run_log.error_message(error) if error else None,
            now=utc_now(),
        )
    finally:
        con.close()
    if error:
        raise error


def load_modules(settings: Settings) -> list[Module]:
    """Return the registered modules, with the promoted settings if there are any.

    The import is here because JAX is slow to import.
    """
    from esa.modules.registry import build_modules

    return build_modules(promoted_config(settings))


def _print_step(result: StepResult) -> None:
    season = result.season or "-"
    typer.echo(f"{result.module} {result.step} {season} {result.status} {result.seconds:.1f}s")


def _without_untrained(con: duckdb.DuckDBPyConnection, modules: list[Module]) -> list[Module]:
    """Leave out each trained module that has no promoted results of this version.

    To run it would train all seasons, with no approval.
    """
    ensure_run_table(con)
    ready = []
    for module in modules:
        name, version = module.manifest.name, module.manifest.version
        stored = prepared_version(con, name)
        if name in _TRAINED_MODULES and stored != version:
            reason = f"the results are from version {stored}" if stored else "no promoted run yet"
            typer.echo(
                f"{name} skipped: {reason}, the code is {version}. "
                "Train it with `esa train`, then `esa runs promote <name>`."
            )
        else:
            ready.append(module)
    return ready


def _run(settings: Settings) -> None:
    """Run the analysis modules and record the run, with its own start and finish time."""
    con = connect(settings)
    try:
        run_log.ensure(con)
        run_id = run_log.start(con, "run", None, utc_now())
        try:
            run_modules(
                con,
                _without_untrained(con, load_modules(settings)),
                first_season=settings.first_season,
                today=utc_now().date(),
                on_step=_print_step,
            )
        except BaseException as exc:  # also Ctrl-C: recorded, then raised again
            run_log.finish(
                con,
                run_id,
                status="failed",
                last_game_date=None,
                message=run_log.error_message(exc),
                now=utc_now(),
            )
            raise
        run_log.finish(con, run_id, status="ok", last_game_date=None, message=None, now=utc_now())
    finally:
        con.close()


@app.command()
def version() -> None:
    """Print the package version."""
    typer.echo(f"esa {package_version('esa')}")


@app.command()
def load(
    backfill: bool = typer.Option(False, "--backfill", help="Load the full history."),
) -> None:
    """Get new data from the NBA and write raw files."""
    try:
        settings = Settings()
        _load(settings, utc_now(), backfill)
        back_up_raw(settings)
    except Exception as exc:
        raise _fail(exc) from exc


@app.command()
def build() -> None:
    """Build the warehouse tables from the raw files and run the data tests."""
    try:
        settings = Settings()
        _build(settings)
        back_up_warehouse(settings, utc_now())
    except Exception as exc:
        raise _fail(exc) from exc


@app.command()
def run() -> None:
    """Run the analysis modules in dependency order."""
    try:
        settings = Settings()
        _run(settings)
        back_up_warehouse(settings, utc_now())
    except Exception as exc:
        raise _fail(exc) from exc


@app.command()
def daily() -> None:
    """Do the daily run: load, build, then run. A failed step stops the run."""
    try:
        settings = Settings()
        _load(settings, utc_now(), backfill=False)
        back_up_raw(settings)
        _build(settings)
        _run(settings)
        back_up_warehouse(settings, utc_now())
    except Exception as exc:
        raise _fail(exc) from exc


@app.command()
def backup() -> None:
    """Copy the raw files and the warehouse to the backup folder."""
    try:
        settings = Settings()
        if not any(settings.raw_dir.rglob("*.parquet")):
            raise FileNotFoundError(f"no raw files in {settings.raw_dir}")
        copied = back_up_raw(settings)
        folder = back_up_warehouse(settings, utc_now())
    except Exception as exc:
        raise _fail(exc) from exc
    typer.echo(f"{copied} new raw files in {settings.backup_dir / 'raw'}")
    typer.echo(f"warehouse: {folder or 'none yet, run `esa build`'}")


@app.command()
def probe() -> None:
    """Check that the archive index and the three NBA endpoints answer correctly."""
    try:
        settings = Settings()
    except Exception as exc:
        raise _fail(exc) from exc
    today = utc_now().date()
    season = season_label(season_start_year(today))
    window_start = today - timedelta(days=settings.lookback_days)
    checks: list[tuple[str, Callable[[], int]]] = [
        ("archive_index", lambda: len(fetch_index(settings))),
        (SHOTS, lambda: len(fetch_shots(season, window_start, today, settings))),
        (GAME_LOG, lambda: len(fetch_game_log(season, settings))),
        (PLAYER_INDEX, lambda: len(fetch_player_index(season, settings))),
    ]
    failed = False
    for name, check in checks:
        try:
            typer.echo(f"{name}: {check()} rows OK")
        except Exception as exc:  # noqa: BLE001 - report each source, then exit 1
            failed = True
            typer.echo(f"{name}: FAILED {exc}")
    if failed:
        raise typer.Exit(code=1)

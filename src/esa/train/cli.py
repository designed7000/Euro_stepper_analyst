"""The `esa train` and `esa runs` commands.

This module must not import jax: `set_cpu_devices` runs before the first import.
"""

import contextlib
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from esa.backup import back_up_warehouse
from esa.clock import utc_now
from esa.devices import set_cpu_devices
from esa.modules.runner import published_seasons
from esa.modules.shot_dna.config import ShotDnaConfig
from esa.seasons import season_label, season_start_year
from esa.settings import Settings
from esa.train.experiment import (
    STAGES,
    Experiment,
    ExperimentError,
    approve,
    can_start,
    connect,
    create,
    list_all,
    load,
    parse_overrides,
    reject,
    set_test_season,
)
from esa.train.promote import promote
from esa.train.screen import live_screen

train_app = typer.Typer(no_args_is_help=True, help="Train one stage at a time.")
runs_app = typer.Typer(no_args_is_help=True, help="Look at the saved experiments.")

_EXIT_CODES = {"done": 0, "flagged": 0, "failed": 1, "stopped": 130}
_MODEL_STEPS = ["league", "player_model", "coverage", "split_half"]


@contextlib.contextmanager
def _errors() -> Iterator[None]:
    """Show an error as one line and exit 1."""
    try:
        yield
    except (typer.Exit, KeyboardInterrupt):
        raise
    except Exception as exc:  # show the message, not a trace
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@contextlib.contextmanager
def keep_awake() -> Iterator[None]:
    """Keep the Mac awake while the block runs. No effect without `caffeinate`."""
    command = shutil.which("caffeinate")
    if command is None:
        yield
        return
    # -w: caffeinate also ends if this process is killed.
    process = subprocess.Popen([command, "-i", "-w", str(os.getpid())])
    try:
        yield
    finally:
        process.terminate()


def _leave(code: int) -> None:
    """Exit now. After Ctrl-C jax still computes, and a normal exit waits for it."""
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def _steps(exp: Experiment, stage: str) -> list[str]:
    """The lines of the screen of a stage."""
    current = season_label(season_start_year(exp.as_of))
    if stage == "maps":
        return ["maps.select", "maps.fit"]
    if stage == "season":
        return _MODEL_STEPS
    if stage == "daily-test":
        return [current, "finalize"]
    seasons = published_seasons(exp.first_season, exp.as_of)
    return [*(s for s in seasons if s != exp.test_season), "finalize"]


def _title(exp: Experiment, stage: str) -> str:
    title = f"esa train {stage} {exp.name} · stage {STAGES.index(stage) + 1} of {len(STAGES)}"
    return f"{title} · {exp.test_season}" if stage == "season" else title


def _next_commands(exp: Experiment, stage: str, state: str) -> list[str]:
    name = exp.name
    if state == "done":
        return [f"esa runs show {name} {stage}", f"esa train approve {name} {stage}"]
    if state == "flagged":
        return [
            f"esa runs show {name} {stage}",
            f"esa train reject {name} {stage}",
            f"esa train new <other name> --from {name} --set key=value",
        ]
    return [f"esa train {stage} {name}"]


def _set_devices(settings: Settings, config: ShotDnaConfig) -> None:
    """One jax device for each chain. The chains share one process and its memory."""
    if settings.train_workers > 1:
        # jax is loaded already only in tests: then the chains run one after another.
        with contextlib.suppress(RuntimeError):
            set_cpu_devices(max(settings.train_workers, config.mcmc_chains))


def _run(name: str, stage: str, season: str | None = None) -> None:
    with _errors():
        settings = Settings()
        exp = load(settings, name)
        if season is not None:
            set_test_season(exp, season)
        if exp.stages[stage] != "running":  # run_stage knows if that run was killed
            can_start(exp, stage)
        _set_devices(settings, exp.config)
        from esa.train import stages  # imports jax

        exp = load(settings, name)  # again: the import is slow, another window may have saved
        state = "failed"
        with keep_awake(), live_screen(_title(exp, stage), _steps(exp, stage)) as screen:
            try:
                state = stages.run_stage(
                    exp, stage, workers=settings.train_workers, on_event=screen.handle
                )
            except KeyboardInterrupt:
                state = "stopped"
            finally:
                screen.finish(state)

        typer.echo("\n" + screen.summary())
        if state == "failed":
            typer.echo(f"error: {exp.notes.get(stage, 'unknown')}")
        if state == "stopped":
            typer.echo("The saved steps stay. Run the stage again to go on.")
        typer.echo("\nNext:")
        for command in _next_commands(exp, stage, state):
            typer.echo(f"  {command}")
    if state == "stopped":
        _leave(_EXIT_CODES[state])
    if _EXIT_CODES[state]:
        raise typer.Exit(code=_EXIT_CODES[state])


@train_app.command()
def new(
    name: str,
    from_name: str | None = typer.Option(None, "--from", help="Copy data, settings, maps."),
    pairs: Annotated[
        list[str] | None, typer.Option("--set", help="One setting, as key=value.")
    ] = None,
    season: str | None = typer.Option(None, "--season", help="Season of stage `season`."),
) -> None:
    """Make a new experiment with its own copy of the shots."""
    try:
        overrides = parse_overrides(pairs or [])
    except ExperimentError as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=2) from exc
    with _errors():
        settings = Settings()
        if season is None:
            season = load(settings, from_name).test_season if from_name else "2024-25"
        exp = create(
            settings,
            name,
            overrides=overrides,
            from_name=from_name,
            test_season=season,
            today=utc_now().date(),
        )
        shots = sum(rows for rows, _ in exp.fingerprint.values())
        typer.echo(f"experiment {exp.name}: {shots} shots, {len(exp.fingerprint)} seasons")
        next_stage = "season" if exp.stages["maps"] == "approved" else "maps"
        typer.echo(f"\nNext:\n  esa train {next_stage} {exp.name}")


@train_app.command()
def maps(name: str) -> None:
    """Stage 1: choose the number of maps and fit them."""
    _run(name, "maps")


@train_app.command()
def season(
    name: str,
    label: str | None = typer.Option(None, "--season", help="For example 2024-25."),
) -> None:
    """Stage 2: all models on one season."""
    _run(name, "season", label)


@train_app.command("all")
def all_seasons(name: str) -> None:
    """Stage 3: each other season, then the similar players."""
    _run(name, "all")


@train_app.command("daily-test")
def daily_test(name: str) -> None:
    """Stage 4: the run that `esa daily` will do."""
    _run(name, "daily-test")


@train_app.command("approve")
def approve_stage(name: str, stage: str, note: str | None = typer.Option(None, "--note")) -> None:
    """Accept the results of a stage, so that the next stage can start."""
    with _errors():
        exp = load(Settings(), name)
        approve(exp, stage, note)
        typer.echo(f"{name}: {stage} approved")
        position = STAGES.index(stage) + 1
        following = (
            f"esa train {STAGES[position]} {name}"
            if position < len(STAGES)
            else f"esa runs promote {name}"
        )
        typer.echo(f"\nNext:\n  {following}")


@train_app.command("reject")
def reject_stage(name: str, stage: str, note: str | None = typer.Option(None, "--note")) -> None:
    """Refuse the results of a stage. This experiment then stops here."""
    with _errors():
        exp = load(Settings(), name)
        reject(exp, stage, note)
        typer.echo(f"{name}: {stage} rejected")
        typer.echo(f"\nNext:\n  esa train new <other name> --from {name} --set key=value")


def _print(table: Table) -> None:
    console = Console()
    if not console.is_terminal:  # a pipe or a test: do not cut the columns
        console = Console(width=160)
    console.print(table)


def _table(*columns: str) -> Table:
    table = Table(box=None, pad_edge=False)
    for column in columns:
        table.add_column(column, overflow="fold")
    return table


def _text(value: object) -> str:
    if isinstance(value, tuple):
        return ",".join(str(v) for v in value)
    return str(value)


def _settings_table(columns: list[str], configs: list[ShotDnaConfig]) -> Table | None:
    """The settings that differ between the configs. None if they are all equal."""
    table = _table("setting", *columns)
    for name in ShotDnaConfig.__dataclass_fields__:
        values = [getattr(config, name) for config in configs]
        if any(v != values[0] for v in values):
            table.add_row(name, *(_text(v) for v in values))
    return table if table.row_count else None


_KEY = ("step", "season", "check_name", "metric", "subgroup")


def _stage_filter(exp: Experiment, stage: str) -> tuple[str, list[str]]:
    """The validation rows that the stage wrote."""
    filters = {
        "maps": ("step = 'prepare'", []),
        "season": ("step = 'season' and season = ?", [exp.test_season]),
        "all": ("(step = 'season' and season <> ?) or step = 'finalize'", [exp.test_season]),
        "daily-test": ("step = 'daily_test'", []),
    }
    if stage not in filters:
        raise ExperimentError(f"unknown stage {stage!r}; stages: {', '.join(STAGES)}")
    return filters[stage]


def _validation(exp: Experiment, where: str = "true", params: list[str] | None = None) -> dict:
    """(step, season, check, metric, subgroup) → value."""
    con = connect(exp, read_only=True)
    try:
        rows = con.execute(
            f"select {', '.join(_KEY)}, value from shot_dna.validation where {where} "
            f"order by {', '.join(_KEY)}",
            params or [],
        ).fetchall()
    finally:
        con.close()
    return {row[:-1]: row[-1] for row in rows}


def _value(value: float | None) -> str:
    return "" if value is None else f"{value:.6g}"


@runs_app.command("list")
def list_runs() -> None:
    """List the experiments and the state of each stage."""
    with _errors():
        table = _table("name", "created", *STAGES, "note")
        for exp in list_all(Settings()):
            notes = "; ".join(f"{stage}: {note}" for stage, note in exp.notes.items())
            if exp.promoted_at:
                notes = f"promoted {exp.promoted_at}; {notes}"
            table.add_row(exp.name, exp.created_at[:16], *(exp.stages[s] for s in STAGES), notes)
        _print(table)


@runs_app.command()
def show(name: str, stage: str | None = typer.Argument(None)) -> None:
    """Show an experiment, and with a stage the numbers that the stage saved."""
    with _errors():
        exp = load(Settings(), name)
        typer.echo(f"{exp.name}  (created {exp.created_at}, data as of {exp.as_of})")
        typer.echo(f"code {exp.git_commit}, model version {exp.module_version}")
        if exp.from_experiment:
            typer.echo(f"from {exp.from_experiment}")
        shots = sum(rows for rows, _ in exp.fingerprint.values())
        typer.echo(f"shots in the snapshot: {shots}")
        typer.echo(f"test season: {exp.test_season}")
        for each in STAGES:
            note = f"  ({exp.notes[each]})" if each in exp.notes else ""
            typer.echo(f"  {each}: {exp.stages[each]}{note}")
        table = _settings_table(["value", "default"], [exp.config, ShotDnaConfig()])
        if table is None:
            typer.echo("settings: all default")
        else:
            _print(table)
        if stage is None:
            return
        rows = _validation(exp, *_stage_filter(exp, stage))
        if not rows:
            typer.echo(f"no saved numbers for stage {stage}")
            return
        table = _table("step", "season", "check", "metric", "subgroup", "value")
        for key, value in rows.items():
            table.add_row(*key, _value(value))
        _print(table)


@runs_app.command()
def compare(a: str, b: str) -> None:
    """Compare the settings and the saved numbers of two experiments."""
    with _errors():
        settings = Settings()
        first, second = load(settings, a), load(settings, b)
        if first.fingerprint != second.fingerprint:
            typer.echo("note: the two experiments have different data")
        table = _settings_table([a, b], [first.config, second.config])
        if table is None:
            typer.echo("settings: the same")
        else:
            _print(table)
        left, right = _validation(first), _validation(second)
        table = _table("step", "season", "check", "metric", "subgroup", a, b, "b − a")
        for key in [k for k in left if k in right]:
            x, y = left[key], right[key]
            difference = None if x is None or y is None else y - x
            table.add_row(*key, _value(x), _value(y), _value(difference))
        _print(table)


@runs_app.command("promote")
def promote_run(name: str) -> None:
    """Put an approved experiment into the warehouse. `esa daily` then uses its settings."""
    with _errors():
        settings = Settings()
        promote(settings, name)
        back_up_warehouse(settings, utc_now())
        typer.echo(f"{name} is in the warehouse; esa daily now uses its settings")

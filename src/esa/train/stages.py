"""Run one stage of an experiment, with a transaction for each step and an event log."""

import contextlib
import json
import math
from collections.abc import Callable, Iterator
from dataclasses import asdict
from datetime import datetime
from typing import IO

import duckdb
import jax
import pandas as pd

from esa.clock import utc_now
from esa.modules.context import Context, create_outputs
from esa.modules.runner import StepLog, done_seasons, ensure_run_table, published_seasons
from esa.modules.shot_dna.module import ShotDna
from esa.progress import Event, emit, listening
from esa.seasons import season_label, season_start_year
from esa.train.experiment import (
    Experiment,
    can_start,
    check_code_version,
    connect,
    git_commit,
    interrupted,
    save_code_changes,
    set_stage,
)
from esa.warehouse import run_log


class StageError(Exception):
    """A stage did a thing that it must not do."""


def _write_line(log: IO[str], record: dict, now: datetime) -> None:
    record = {
        key: None if isinstance(value, float) and not math.isfinite(value) else value
        for key, value in record.items()
    }
    record["time"] = now.isoformat(timespec="milliseconds")
    log.write(json.dumps(record, allow_nan=False) + "\n")
    log.flush()


class _Stage:
    """The open experiment file and module of one stage run."""

    def __init__(
        self,
        exp: Experiment,
        con: duckdb.DuckDBPyConnection,
        module: ShotDna,
        now: Callable[[], datetime],
    ) -> None:
        self.exp = exp
        self.con = con
        self.module = module
        self.now = now
        self.seasons = published_seasons(exp.first_season, exp.as_of)
        self.current = season_label(season_start_year(exp.as_of))
        self.ctx = Context(
            con, module.manifest, published_seasons=self.seasons, current_season=self.current
        )
        self.log = StepLog(con, module.manifest, now, lambda result: None)

    @contextlib.contextmanager
    def transaction(self) -> Iterator[None]:
        """Save all of the block or none of it, and record the step that failed."""
        self.con.execute("begin transaction")
        try:
            yield
            self.con.execute("commit")
        except BaseException as exc:
            # A failed commit has already ended the transaction.
            with contextlib.suppress(duckdb.TransactionException):
                self.con.execute("rollback")
            with contextlib.suppress(duckdb.Error):
                self.log.end("failed", run_log.error_message(exc))
            raise

    def step(
        self, step: str, season: str | None, action: Callable[[], None], *, save: bool = True
    ) -> None:
        """One step with its ops.module_run row. `end` is sent after the results are saved.

        With `save` False the caller holds the transaction.
        """
        self.log.begin(step, season)
        started = self.now()
        emit(Event("start", step, season=season))
        with self.transaction() if save else contextlib.nullcontext():
            action()
            self.log.end()
        seconds = (self.now() - started).total_seconds()
        emit(Event("end", step, season=season, value=seconds))

    def season(self, season: str) -> None:
        self.module.run_season(self.ctx, season)

    def maps(self) -> None:
        self.step("prepare", None, lambda: self.module.prepare(self.ctx))

    def test_season(self) -> None:
        season = self.exp.test_season
        self.step("season", season, lambda: self.season(season))

    def all(self) -> None:
        manifest = self.module.manifest
        done = done_seasons(self.con, manifest.name, manifest.version)
        for season in self.seasons:
            if season == self.exp.test_season:
                continue
            if season in done:
                emit(Event("end", "season", season=season, text="saved earlier"))
            else:
                self.step("season", season, lambda s=season: self.season(s))
        self.step("finalize", None, lambda: self.module.finalize(self.ctx))

    def daily_test(self) -> None:
        """The current season and finalize, as `esa daily` does. Past seasons must not change."""
        with self.transaction():
            before = self.past_hashes()
            started = self.now()
            self.step("season", self.current, lambda: self.season(self.current), save=False)
            self.step("finalize", None, lambda: self.module.finalize(self.ctx), save=False)
            seconds = (self.now() - started).total_seconds()
            after = self.past_hashes()
            changed = sorted(
                k for k in before.keys() | after.keys() if before.get(k) != after.get(k)
            )
            if changed:
                names = ", ".join(f"{table} {season}" for table, season in changed)
                raise StageError(f"the daily run changed past seasons: {names}")
            row = {
                "step": "daily_test",
                "season": self.current,
                "check_name": "daily_test",
                "metric": "seconds",
                "subgroup": "all",
                "value": seconds,
            }
            self.ctx.write("validation", pd.DataFrame([row]), scope={"step": "daily_test"})

    def past_hashes(self) -> dict[tuple[str, str], tuple[int, int]]:
        """(table, season) → row count and hash, for each season except the current one."""
        hashes = {}
        manifest = self.module.manifest
        for table in manifest.outputs:
            if not table.by_season:
                continue
            rows = self.con.execute(
                f"select season, count(*), sum(hash(t)) from {manifest.name}.{table.name} t "
                "where season <> ? group by season",
                [self.current],
            ).fetchall()
            hashes.update({(table.name, season): (n, int(h)) for season, n, h in rows})
        return hashes

    def flagged(self, stage: str) -> bool:
        """True if a saved season of the stage has a broken limit, also from an earlier run."""
        seasons = {
            "maps": (),
            "season": (self.exp.test_season,),
            "all": tuple(s for s in self.seasons if s != self.exp.test_season),
            "daily-test": (self.current,),
        }[stage]
        rows = self.con.execute(
            "select season from shot_dna.validation where check_name = 'flag'"
        ).fetchall()
        return any(season in seasons for (season,) in rows)


_ACTIONS = {
    "maps": _Stage.maps,
    "season": _Stage.test_season,
    "all": _Stage.all,
    "daily-test": _Stage.daily_test,
}


def run_stage(
    exp: Experiment,
    stage: str,
    *,
    workers: int,
    on_event: Callable[[Event], None],
    now: Callable[[], datetime] = utc_now,
) -> str:
    """Run the stage and return its state: done, flagged or failed.

    Ctrl-C saves the state `stopped` and is raised again. The saved steps stay.
    """
    con = connect(exp)  # also the lock: one stage at a time
    try:
        # We hold the lock, so no process runs this stage: it was killed.
        if exp.stages.get(stage) == "running":
            set_stage(exp, stage, "stopped")
        can_start(exp, stage)
        check_code_version(exp)

        if stage == "daily-test":
            workers = 1  # as `esa daily`, for a true run time
        module = ShotDna(exp.config, workers=workers, strict=False)
        create_outputs(con, module.manifest)
        ensure_run_table(con)
        parallel = workers > 1 and jax.local_device_count() >= exp.config.mcmc_chains

        set_stage(exp, stage, "running")
        with (exp.path / "events.jsonl").open("a") as log:
            header = {
                "kind": "stage",
                "stage": stage,
                "git_commit": git_commit(),
                "code_changes": save_code_changes(exp.path),
                "module_version": exp.module_version,
                "workers": workers,
                "chains": "parallel" if parallel else "sequential",
            }
            _write_line(log, header, now())
            warned = False

            def handle(event: Event) -> None:
                nonlocal warned
                warned = warned or event.kind == "warning"
                _write_line(log, asdict(event), now())
                on_event(event)

            run = _Stage(exp, con, module, now)
            try:
                with listening(handle):
                    _ACTIONS[stage](run)
                state = "flagged" if warned or run.flagged(stage) else "done"
            except Exception as exc:
                if interrupted(exc):
                    set_stage(exp, stage, "stopped")
                    raise KeyboardInterrupt from exc
                where = " ".join(p for p in (run.log.step, run.log.season) if p)
                set_stage(exp, stage, "failed", f"{where}: {run_log.error_message(exc)}")
                return "failed"
            except BaseException:
                set_stage(exp, stage, "stopped")
                raise
        set_stage(exp, stage, state)
        return state
    finally:
        con.close()

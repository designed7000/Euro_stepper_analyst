from datetime import date, datetime

import pandas as pd
import pytest

from esa.modules.context import stored_columns
from esa.modules.contract import (
    VALIDATION_TABLE,
    Column,
    Manifest,
    ManifestError,
    OutputTable,
)
from esa.modules.runner import (
    ModuleRunError,
    StepResult,
    order_modules,
    published_seasons,
    run_modules,
)

TODAY = date(2025, 11, 15)
SEASONS = ["2023-24", "2024-25", "2025-26"]
SCORE = OutputTable(
    "score",
    (Column("season", "VARCHAR"), Column("value", "DOUBLE")),
    key=("season",),
    by_season=True,
)
OLD_OUT = OutputTable("old_out", (Column("x", "INTEGER"),), key=("x",), by_season=False)


class Toy:
    """A module that records its calls and writes one row for each season."""

    def __init__(
        self,
        name="toy",
        version="1",
        inputs=("core.fct_shot",),
        outputs=(SCORE, VALIDATION_TABLE),
        value=1.0,
        fail_in=None,
        error=None,
    ):
        self.manifest = Manifest(name, version, tuple(inputs), tuple(outputs))
        self.value = value
        self.fail_in = fail_in
        self.error = error or RuntimeError("boom")
        self.calls = []

    def _step(self, label):
        self.calls.append(label)
        if self.fail_in == label:
            raise self.error

    def prepare(self, ctx):
        self._step("prepare")

    def run_season(self, ctx, season):
        frame = pd.DataFrame({"season": [season], "value": [self.value]})
        ctx.write("score", frame, scope={"season": season})
        self._step(f"season {season}")

    def finalize(self, ctx):
        self._step("finalize")


def _run(con, *modules, today=TODAY, **kwargs):
    return run_modules(con, list(modules), first_season=2023, today=today, **kwargs)


def _scores(con, schema="toy"):
    return dict(con.execute(f"select season, value from {schema}.score").fetchall())


def _names(modules):
    return [m.manifest.name for m in modules]


def test_orders_modules_by_their_inputs():
    a = Toy("a")
    b = Toy("b", inputs=("a.score",))
    assert _names(order_modules([b, a])) == ["a", "b"]


def test_independent_modules_keep_the_registry_order():
    assert _names(order_modules([Toy("c"), Toy("a"), Toy("b")])) == ["c", "a", "b"]


def test_cycle_is_rejected():
    a = Toy("a", inputs=("b.score",))
    b = Toy("b", inputs=("a.score",))
    with pytest.raises(ManifestError, match="a -> b -> a"):
        order_modules([a, b])


def test_unknown_input_is_rejected():
    with pytest.raises(ManifestError, match="nope.table"):
        order_modules([Toy("a", inputs=("nope.table",))])


def test_input_of_an_undeclared_output_is_rejected():
    with pytest.raises(ManifestError, match="a.absent"):
        order_modules([Toy("a"), Toy("b", inputs=("a.absent",))])


def test_duplicate_module_names_are_rejected():
    with pytest.raises(ManifestError, match="toy"):
        order_modules([Toy(), Toy()])


def test_order_checks_each_manifest():
    with pytest.raises(ManifestError, match="validation"):
        order_modules([Toy(outputs=(SCORE,))])


def test_published_seasons():
    assert published_seasons(2023, date(2025, 11, 1)) == ("2023-24", "2024-25", "2025-26")
    assert published_seasons(2023, date(2025, 9, 30)) == ("2023-24", "2024-25")


def test_first_run_does_prepare_all_seasons_and_finalize(con):
    toy = Toy()
    _run(con, toy)
    assert toy.calls == ["prepare", *[f"season {s}" for s in SEASONS], "finalize"]
    assert set(_scores(con)) == set(SEASONS)


def test_second_run_does_only_the_current_season(con):
    _run(con, Toy())
    toy = Toy()
    _run(con, toy)
    assert toy.calls == ["season 2025-26", "finalize"]


def test_new_season_runs_with_no_prepare(con):
    _run(con, Toy())
    toy = Toy()
    _run(con, toy, today=date(2026, 10, 2))
    assert toy.calls == ["season 2026-27", "finalize"]


def test_new_version_runs_all_again_and_drops_old_tables(con):
    _run(con, Toy(outputs=(SCORE, OLD_OUT, VALIDATION_TABLE)))
    toy = Toy(version="2")
    _run(con, toy)
    assert toy.calls == ["prepare", *[f"season {s}" for s in SEASONS], "finalize"]
    assert stored_columns(con, "toy", "old_out") is None


def test_return_to_an_old_version_runs_all_seasons_again(con):
    _run(con, Toy(version="1", value=1.0))
    _run(con, Toy(version="2", value=2.0))
    toy = Toy(version="1", value=3.0)
    _run(con, toy)
    assert toy.calls == ["prepare", *[f"season {s}" for s in SEASONS], "finalize"]
    assert _scores(con) == {s: 3.0 for s in SEASONS}


def test_failure_keeps_the_last_good_outputs(con):
    _run(con, Toy(value=1.0))
    later = Toy("later")
    with pytest.raises(ModuleRunError, match="toy finalize.*boom"):
        _run(con, Toy(value=2.0, fail_in="finalize"), later)
    assert _scores(con) == {s: 1.0 for s in SEASONS}
    assert later.calls == []
    assert con.execute(
        "select module, step, season, message from ops.module_run where status = 'failed'"
    ).fetchall() == [("toy", "finalize", None, "boom")]


def test_failure_in_a_season_names_the_season(con):
    with pytest.raises(ModuleRunError, match="toy season 2024-25: boom"):
        _run(con, Toy(fail_in="season 2024-25"))
    assert con.execute(
        "select step, season from ops.module_run where status = 'failed'"
    ).fetchall() == [("season", "2024-25")]


def test_failed_first_run_leaves_no_ok_rows_and_runs_all_again(con):
    with pytest.raises(ModuleRunError):
        _run(con, Toy(fail_in="finalize"))
    assert con.execute("select count(*) from ops.module_run where status = 'ok'").fetchone() == (0,)
    toy = Toy()
    _run(con, toy)
    assert toy.calls == ["prepare", *[f"season {s}" for s in SEASONS], "finalize"]


def test_failed_new_version_keeps_the_old_tables(con):
    _run(con, Toy(value=1.0, outputs=(SCORE, OLD_OUT, VALIDATION_TABLE)))
    with pytest.raises(ModuleRunError):
        _run(con, Toy(version="2", value=2.0, fail_in="finalize"))
    assert _scores(con) == {s: 1.0 for s in SEASONS}
    assert stored_columns(con, "toy", "old_out") is not None


def test_changed_columns_need_a_new_version(con):
    _run(con, Toy())
    changed = OutputTable(
        "score",
        (Column("season", "VARCHAR"), Column("value", "BIGINT")),
        key=("season",),
        by_season=True,
    )
    with pytest.raises(ManifestError, match="change the module version"):
        _run(con, Toy(outputs=(changed, VALIDATION_TABLE)))
    assert _scores(con) == {s: 1.0 for s in SEASONS}


def test_interrupt_rolls_back_and_records_a_failed_row(con):
    _run(con, Toy(value=1.0))
    with pytest.raises(KeyboardInterrupt):
        _run(con, Toy(value=2.0, fail_in="finalize", error=KeyboardInterrupt()))
    assert _scores(con) == {s: 1.0 for s in SEASONS}
    assert con.execute(
        "select step, message from ops.module_run where status = 'failed'"
    ).fetchall() == [("finalize", "KeyboardInterrupt")]


def test_each_step_is_reported_when_it_ends(con):
    seen = []
    results = _run(con, Toy(), on_step=seen.append)
    assert seen == results
    assert [(r.step, r.season, r.status) for r in results] == [
        ("prepare", None, "ok"),
        *[("season", s, "ok") for s in SEASONS],
        ("finalize", None, "ok"),
    ]
    assert all(isinstance(r, StepResult) and r.seconds >= 0 for r in results)


def test_failed_step_is_reported(con):
    seen = []
    with pytest.raises(ModuleRunError):
        _run(con, Toy(fail_in="finalize"), on_step=seen.append)
    assert (seen[-1].step, seen[-1].status) == ("finalize", "failed")


class BadWrite(Toy):
    """Fails with a real DuckDB error inside the transaction of the runner."""

    def run_season(self, ctx, season):
        frame = pd.DataFrame({"season": [season], "value": ["not a number"]})
        ctx.write("score", frame, scope={"season": season})


class SkipSeasons(Toy):
    """Writes no rows for some seasons, as before a backfill."""

    def __init__(self, skip, **kwargs):
        super().__init__(**kwargs)
        self.skip = skip

    def run_season(self, ctx, season):
        if season in self.skip:
            self._step(f"season {season}")
        else:
            super().run_season(ctx, season)


def _broken_print(_result):
    raise BrokenPipeError


def test_database_error_in_a_step_keeps_its_real_message(con):
    with pytest.raises(ModuleRunError, match="wrong type"):
        _run(con, BadWrite())
    message = con.execute("select message from ops.module_run where status = 'failed'").fetchone()
    assert "wrong type" in message[0] and "aborted" not in message[0]


def test_past_season_with_no_rows_runs_again(con):
    _run(con, SkipSeasons({"2023-24"}))
    toy = Toy()
    _run(con, toy)
    assert toy.calls == ["season 2023-24", "season 2025-26", "finalize"]
    assert set(_scores(con)) == set(SEASONS)


def test_ok_rows_before_the_latest_prepare_do_not_count(con):
    run_modules(con, [Toy(version="1")], first_season=2023, today=TODAY)
    run_modules(con, [Toy(version="2")], first_season=2023, today=TODAY)
    run_modules(con, [Toy(version="1")], first_season=2024, today=TODAY)
    toy = Toy(version="1")
    run_modules(con, [toy], first_season=2023, today=TODAY)
    assert "season 2023-24" in toy.calls and "season 2024-25" not in toy.calls


def test_latest_prepare_does_not_depend_on_the_clock(con):
    def at(hour):
        return lambda: datetime(2025, 11, 15, hour)

    _run(con, Toy(version="1", value=1.0), now=at(12))
    _run(con, Toy(version="2", value=2.0), now=at(10))
    toy = Toy(version="1", value=3.0)
    _run(con, toy, now=at(11))
    assert toy.calls[0] == "prepare"
    assert _scores(con) == {s: 3.0 for s in SEASONS}


def test_new_output_table_needs_a_new_version(con):
    _run(con, Toy())
    with pytest.raises(ManifestError, match="change the module version"):
        _run(con, Toy(outputs=(SCORE, OLD_OUT, VALIDATION_TABLE)))
    assert stored_columns(con, "toy", "old_out") is None


def test_print_failure_does_not_destroy_the_run(con):
    _run(con, Toy(value=1.0), on_step=_broken_print)
    assert _scores(con) == {s: 1.0 for s in SEASONS}


def test_print_failure_keeps_the_real_cause(con):
    with pytest.raises(ModuleRunError, match="boom"):
        _run(con, Toy(fail_in="finalize"), on_step=_broken_print)
    assert con.execute("select message from ops.module_run where status = 'failed'").fetchall() == [
        ("boom",)
    ]


def test_order_keeps_the_registry_order_of_independent_inputs():
    p = Toy("p", inputs=("r.score", "q.score"))
    assert _names(order_modules([p, Toy("q"), Toy("r")])) == ["q", "r", "p"]


class Vandal(Toy):
    """Goes around the Context and runs SQL on the connection."""

    def __init__(self, *statements, **kwargs):
        super().__init__(**kwargs)
        self.statements = statements

    def finalize(self, ctx):
        for sql in self.statements:
            ctx._con.execute(sql)


def _shots(con):
    return con.execute("select * from core.fct_shot order by all").fetchall()


@pytest.mark.parametrize(
    "sql",
    [
        "delete from core.fct_shot where player_id = 2",
        "update core.fct_shot set player_id = 9 where player_id = 2",
        "insert into core.fct_shot values ('2025-26', 3)",
        "drop table core.fct_shot",
        "alter table core.fct_shot rename column player_id to player",
        "create table core.extra (x integer)",
    ],
)
def test_a_module_that_changes_core_fails_and_is_undone(con, sql):
    before = _shots(con)
    with pytest.raises(ModuleRunError, match="changed core"):
        _run(con, Vandal(sql))
    assert _shots(con) == before
    assert stored_columns(con, "core", "extra") is None
    assert stored_columns(con, "toy", "score") is None  # its results are undone too
    assert con.execute("select status from ops.module_run").fetchall() == [("failed",)]


def test_a_change_of_core_that_the_module_saved_itself_points_to_the_backup(con):
    module = Vandal("delete from core.fct_shot where player_id = 2", "commit")
    with pytest.raises(ModuleRunError, match="backup"):
        _run(con, module)


def test_a_change_of_core_saved_in_a_new_transaction_is_found(con):
    module = Vandal("delete from core.fct_shot where player_id = 2", "commit", "begin transaction")
    with pytest.raises(ModuleRunError, match="backup"):
        _run(con, module)

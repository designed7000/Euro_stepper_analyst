import pandas as pd
import pytest

from esa.modules.context import Context, create_outputs, stored_columns
from esa.modules.contract import (
    VALIDATION_TABLE,
    Column,
    Manifest,
    ModuleAccessError,
    ModuleOutputError,
    OutputTable,
)

OUT = OutputTable(
    "score",
    (Column("season", "VARCHAR"), Column("player_id", "BIGINT"), Column("value", "DOUBLE", True)),
    key=("season", "player_id"),
    by_season=True,
)
TOY = Manifest("toy", "1", inputs=("core.fct_shot",), outputs=(OUT, VALIDATION_TABLE))


@pytest.fixture
def ctx(con):
    create_outputs(con, TOY)
    return Context(
        con, TOY, published_seasons=("2024-25", "2025-26"), current_season="2025-26"
    )


def _score(season, value, player_id=1):
    return pd.DataFrame({"season": [season], "player_id": [player_id], "value": [value]})


def _values(con):
    rows = con.execute("select season, value from toy.score order by season").fetchall()
    return dict(rows)


def test_read_of_undeclared_table_fails(ctx):
    with pytest.raises(ModuleAccessError, match="core.dim_team"):
        ctx.read("core.dim_team")


def test_read_filters_seasons_and_columns(ctx):
    frame = ctx.read("core.fct_shot", seasons=["2024-25"], columns=["player_id"])
    assert list(frame.columns) == ["player_id"] and len(frame) == 2


def test_read_of_own_output_is_allowed(ctx):
    ctx.write("score", _score("2024-25", 1.0), scope={"season": "2024-25"})
    assert ctx.read("toy.score")["value"].tolist() == [1.0]


def test_write_with_wrong_columns_names_them(ctx):
    frame = _score("2024-25", 1.0).rename(columns={"value": "bad"})
    with pytest.raises(ModuleOutputError, match="missing: value.*extra: bad"):
        ctx.write("score", frame, scope={"season": "2024-25"})


def test_write_rows_out_of_scope_fails(ctx):
    with pytest.raises(ModuleOutputError, match="scope"):
        ctx.write("score", _score("2025-26", 1.0), scope={"season": "2024-25"})


def test_write_with_duplicate_key_changes_nothing(ctx, con):
    ctx.write("score", _score("2024-25", 1.0), scope={"season": "2024-25"})
    frame = pd.concat([_score("2024-25", 2.0), _score("2024-25", 3.0)])
    with pytest.raises(ModuleOutputError, match="key"):
        ctx.write("score", frame, scope={"season": "2024-25"})
    assert _values(con) == {"2024-25": 1.0}


def test_write_null_in_not_null_column_fails(ctx):
    frame = pd.DataFrame({"season": ["2024-25"], "player_id": [None], "value": [1.0]})
    with pytest.raises(ModuleOutputError, match="player_id"):
        ctx.write("score", frame, scope={"season": "2024-25"})


def test_write_accepts_null_in_nullable_column(ctx, con):
    ctx.write("score", _score("2024-25", None), scope={"season": "2024-25"})
    assert _values(con) == {"2024-25": None}


def test_write_with_a_value_of_the_wrong_type_changes_nothing(ctx, con):
    ctx.write("score", _score("2024-25", 1.0), scope={"season": "2024-25"})
    with pytest.raises(ModuleOutputError, match="score"):
        ctx.write("score", _score("2024-25", "not a number"), scope={"season": "2024-25"})
    assert _values(con) == {"2024-25": 1.0}


def test_write_replaces_only_the_scope(ctx, con):
    ctx.write("score", _score("2024-25", 1.0), scope={"season": "2024-25"})
    ctx.write("score", _score("2025-26", 2.0), scope={"season": "2025-26"})
    ctx.write("score", _score("2024-25", 3.0), scope={"season": "2024-25"})
    assert _values(con) == {"2024-25": 3.0, "2025-26": 2.0}


def test_by_season_write_needs_season_in_scope(ctx):
    with pytest.raises(ModuleOutputError, match="season"):
        ctx.write("score", _score("2024-25", 1.0), scope={})


def test_scope_column_must_be_a_key_column(ctx):
    with pytest.raises(ModuleOutputError, match="value"):
        ctx.write("score", _score("2024-25", 1.0), scope={"season": "2024-25", "value": 1.0})


def test_write_to_undeclared_table_fails(ctx):
    with pytest.raises(ModuleAccessError, match="other"):
        ctx.write("other", _score("2024-25", 1.0), scope={"season": "2024-25"})


def test_write_of_an_empty_frame_clears_the_scope(ctx, con):
    ctx.write("score", _score("2024-25", 1.0), scope={"season": "2024-25"})
    ctx.write("score", ctx.empty("score"), scope={"season": "2024-25"})
    assert _values(con) == {}


def test_empty_has_the_declared_columns(ctx):
    frame = ctx.empty("score")
    assert list(frame.columns) == ["season", "player_id", "value"] and frame.empty


def test_complete_seasons_drop_the_current_season(ctx):
    assert ctx.complete_seasons == ("2024-25",)
    assert ctx.current_season == "2025-26"
    assert ctx.published_seasons == ("2024-25", "2025-26")


def test_stored_columns(ctx, con):
    assert stored_columns(con, "toy", "score") == [
        ("season", "VARCHAR"),
        ("player_id", "BIGINT"),
        ("value", "DOUBLE"),
    ]
    assert stored_columns(con, "toy", "absent") is None


def test_key_that_is_duplicate_after_the_cast_changes_nothing(con):
    table = OutputTable(
        "ranked",
        (Column("rank", "INTEGER"), Column("value", "DOUBLE")),
        key=("rank",),
        by_season=False,
    )
    manifest = Manifest("toy", "1", (), (table, VALIDATION_TABLE))
    create_outputs(con, manifest)
    ctx = Context(con, manifest, published_seasons=("2025-26",), current_season="2025-26")
    ctx.write("ranked", pd.DataFrame({"rank": [5], "value": [1.0]}), scope={})
    with pytest.raises(ModuleOutputError, match="key"):
        ctx.write("ranked", pd.DataFrame({"rank": [1.2, 1.4], "value": [2.0, 3.0]}), scope={})
    assert con.execute("select rank, value from toy.ranked").fetchall() == [(5, 1.0)]

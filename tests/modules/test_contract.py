from dataclasses import replace

import pytest

from esa.modules.contract import (
    VALIDATION_TABLE,
    Column,
    Manifest,
    ManifestError,
    OutputTable,
    check_manifest,
)

OUT = OutputTable(
    "score",
    (Column("season", "VARCHAR"), Column("player_id", "BIGINT"), Column("value", "DOUBLE", True)),
    key=("season", "player_id"),
    by_season=True,
)


def test_valid_manifest_is_accepted():
    check_manifest(Manifest("toy", "1", ("core.fct_shot",), (OUT, VALIDATION_TABLE)))


def test_manifest_output_finds_a_table_by_name():
    manifest = Manifest("toy", "1", (), (OUT, VALIDATION_TABLE))
    assert manifest.output("score") is OUT


def test_manifest_without_validation_table_is_rejected():
    with pytest.raises(ManifestError, match="validation"):
        check_manifest(Manifest("toy", "1", (), (OUT,)))


def test_changed_validation_table_is_rejected():
    changed = replace(VALIDATION_TABLE, by_season=True)
    with pytest.raises(ManifestError, match="validation"):
        check_manifest(Manifest("toy", "1", (), (OUT, changed)))


def test_by_season_table_needs_season_in_key():
    table = replace(OUT, key=("player_id",))
    with pytest.raises(ManifestError, match="season"):
        check_manifest(Manifest("toy", "1", (), (table, VALIDATION_TABLE)))


@pytest.mark.parametrize("name", ["Toy", "1toy", "to-y", "to y", ""])
def test_module_name_must_be_a_lowercase_identifier(name):
    with pytest.raises(ManifestError, match="name"):
        check_manifest(Manifest(name, "1", (), (OUT, VALIDATION_TABLE)))


def test_output_names_must_be_unique():
    with pytest.raises(ManifestError, match="score"):
        check_manifest(Manifest("toy", "1", (), (OUT, OUT, VALIDATION_TABLE)))


def test_key_column_must_be_declared():
    table = replace(OUT, key=("season", "nope"))
    with pytest.raises(ManifestError, match="nope"):
        check_manifest(Manifest("toy", "1", (), (table, VALIDATION_TABLE)))


@pytest.mark.parametrize("value", ["fct_shot", "a.b.c", "core.", ".fct_shot"])
def test_input_must_have_schema_and_table(value):
    with pytest.raises(ManifestError, match="input"):
        check_manifest(Manifest("toy", "1", (value,), (OUT, VALIDATION_TABLE)))


def test_unknown_column_type_is_rejected():
    table = replace(OUT, columns=(*OUT.columns[:2], Column("value", "FLOAT", True)))
    with pytest.raises(ManifestError, match="FLOAT"):
        check_manifest(Manifest("toy", "1", (), (table, VALIDATION_TABLE)))


@pytest.mark.parametrize(
    "name", ["core", "staging", "ops", "main", "information_schema", "pg_catalog", "temp", "system"]
)
def test_reserved_schema_name_is_rejected(name):
    with pytest.raises(ManifestError, match="reserved"):
        check_manifest(Manifest(name, "1", (), (OUT, VALIDATION_TABLE)))

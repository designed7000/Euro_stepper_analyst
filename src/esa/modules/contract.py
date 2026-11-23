"""The contract of an analysis module: its manifest, its steps, and its errors."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from esa.modules.context import Context

COLUMN_TYPES = frozenset({"VARCHAR", "BIGINT", "INTEGER", "DOUBLE", "BOOLEAN", "DATE"})

# The runner drops the schema of a module on a new version, so a module may not own these.
RESERVED_SCHEMAS = frozenset(
    {"core", "staging", "ops", "main", "information_schema", "pg_catalog", "temp", "system"}
)

_IDENTIFIER = re.compile(r"[a-z_][a-z0-9_]*")
_INPUT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*")


class ModuleError(Exception):
    """A module broke the contract or failed."""


class ManifestError(ModuleError):
    """A manifest is not valid."""


class ModuleAccessError(ModuleError):
    """A module read or wrote a table that its manifest does not permit."""


class ModuleOutputError(ModuleError):
    """A module tried to write rows that do not agree with its manifest."""


@dataclass(frozen=True)
class Column:
    name: str
    dtype: str
    nullable: bool = False


@dataclass(frozen=True)
class OutputTable:
    name: str
    columns: tuple[Column, ...]
    key: tuple[str, ...]
    by_season: bool

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns)


@dataclass(frozen=True)
class Manifest:
    name: str
    version: str
    inputs: tuple[str, ...]
    outputs: tuple[OutputTable, ...]

    def output(self, name: str) -> OutputTable:
        for table in self.outputs:
            if table.name == name:
                return table
        raise ModuleAccessError(f"{self.name}: no output table {name}")


VALIDATION_TABLE = OutputTable(
    "validation",
    (
        Column("step", "VARCHAR"),
        Column("season", "VARCHAR"),
        Column("check_name", "VARCHAR"),
        Column("metric", "VARCHAR"),
        Column("subgroup", "VARCHAR"),
        Column("value", "DOUBLE", True),
    ),
    key=("step", "season", "check_name", "metric", "subgroup"),
    by_season=False,
)


class Module(Protocol):
    manifest: Manifest

    def prepare(self, ctx: Context) -> None: ...

    def run_season(self, ctx: Context, season: str) -> None: ...

    def finalize(self, ctx: Context) -> None: ...


def check_manifest(m: Manifest) -> None:
    """Raise ManifestError if the manifest breaks a rule of the contract."""
    if not _IDENTIFIER.fullmatch(m.name):
        raise ManifestError(f"module name {m.name!r} is not a lowercase identifier")
    if m.name in RESERVED_SCHEMAS:
        raise ManifestError(f"module name {m.name!r} is a reserved schema")

    names = [table.name for table in m.outputs]
    for name in names:
        if names.count(name) > 1:
            raise ManifestError(f"{m.name}: output {name} is declared more than one time")
    if VALIDATION_TABLE not in m.outputs:
        raise ManifestError(f"{m.name}: outputs must include the standard validation table")

    for table in m.outputs:
        _check_table(m.name, table)
    for value in m.inputs:
        if not _INPUT.fullmatch(value):
            raise ManifestError(f"{m.name}: input {value!r} is not <schema>.<table>")


def _check_table(module: str, table: OutputTable) -> None:
    if not _IDENTIFIER.fullmatch(table.name):
        raise ManifestError(f"{module}: output name {table.name!r} is not a lowercase identifier")
    for column in table.columns:
        if not _IDENTIFIER.fullmatch(column.name):
            raise ManifestError(f"{module}.{table.name}: bad column name {column.name!r}")
        if column.dtype not in COLUMN_TYPES:
            raise ManifestError(f"{module}.{table.name}: unknown type {column.dtype}")
    for name in table.key:
        if name not in table.column_names:
            raise ManifestError(f"{module}.{table.name}: key column {name} is not declared")
    if table.by_season and "season" not in table.key:
        raise ManifestError(f"{module}.{table.name}: a by-season table needs season in its key")

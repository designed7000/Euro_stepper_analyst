"""The context of a module: the only way a module reads and writes the warehouse."""

import contextlib
from collections.abc import Mapping, Sequence

import duckdb
import pandas as pd

from esa.modules.contract import (
    Manifest,
    ManifestError,
    ModuleAccessError,
    ModuleOutputError,
    OutputTable,
)

_EMPTY_DTYPES = {
    "VARCHAR": "object",
    "BIGINT": "int64",
    "INTEGER": "int32",
    "DOUBLE": "float64",
    "BOOLEAN": "bool",
    "DATE": "datetime64[s]",
}


def quote(identifier: str) -> str:
    """Quote a SQL identifier."""
    return '"' + identifier.replace('"', '""') + '"'


def _qualified(table: str) -> str:
    return ".".join(quote(part) for part in table.split("."))


def create_outputs(con: duckdb.DuckDBPyConnection, manifest: Manifest) -> None:
    """Make the schema of the module and each of its output tables if absent.

    A stored table with different columns needs a new module version: the runner
    then drops the old tables and runs all seasons again.
    """
    con.execute(f"create schema if not exists {quote(manifest.name)}")
    for table in manifest.outputs:
        stored = stored_columns(con, manifest.name, table.name)
        if stored is not None and stored != [(c.name, c.dtype) for c in table.columns]:
            raise ManifestError(
                f"{manifest.name}.{table.name}: columns changed; change the module version"
            )
        columns = ", ".join(
            f"{quote(c.name)} {c.dtype}{'' if c.nullable else ' not null'}" for c in table.columns
        )
        con.execute(
            f"create table if not exists {quote(manifest.name)}.{quote(table.name)} ({columns})"
        )


def stored_columns(
    con: duckdb.DuckDBPyConnection, schema: str, table: str
) -> list[tuple[str, str]] | None:
    """Return (name, type) of each column of the stored table, or None if it is absent."""
    rows = con.execute(
        """
        select column_name, data_type from information_schema.columns
        where table_schema = ? and table_name = ?
        order by ordinal_position
        """,
        [schema, table],
    ).fetchall()
    return [(name, dtype) for name, dtype in rows] or None


class Context:
    """Enforces the read and write rules of one module."""

    def __init__(
        self,
        con: duckdb.DuckDBPyConnection,
        manifest: Manifest,
        *,
        published_seasons: tuple[str, ...],
        current_season: str,
    ) -> None:
        self._con = con
        self._manifest = manifest
        self._published_seasons = published_seasons
        self._current_season = current_season

    @property
    def published_seasons(self) -> tuple[str, ...]:
        return self._published_seasons

    @property
    def current_season(self) -> str:
        return self._current_season

    @property
    def complete_seasons(self) -> tuple[str, ...]:
        return tuple(s for s in self._published_seasons if s != self._current_season)

    def read(
        self,
        table: str,
        *,
        seasons: Sequence[str] | None = None,
        columns: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Read an input or an own output, with optional season and column filters."""
        own = {f"{self._manifest.name}.{t.name}" for t in self._manifest.outputs}
        if table not in own and table not in self._manifest.inputs:
            raise ModuleAccessError(f"{self._manifest.name}: may not read {table}")

        selected = ", ".join(quote(c) for c in columns) if columns else "*"
        sql = f"select {selected} from {_qualified(table)}"
        params: list[str] = []
        if seasons is not None:
            if seasons:
                sql += f" where season in ({', '.join('?' for _ in seasons)})"
                params = list(seasons)
            else:
                sql += " where false"
        return self._con.execute(sql, params).df()

    def empty(self, table: str) -> pd.DataFrame:
        """Return a frame with the declared columns of an output table and no rows."""
        output = self._output(table)
        return pd.DataFrame(
            {c.name: pd.Series(dtype=_EMPTY_DTYPES[c.dtype]) for c in output.columns}
        )

    def write(self, table: str, frame: pd.DataFrame, *, scope: Mapping[str, object]) -> None:
        """Replace the rows of the scope. All checks happen before a change to the table."""
        output = self._output(table)
        label = f"{self._manifest.name}.{table}"
        _check_frame(label, output, frame, scope)

        target = f"{quote(self._manifest.name)}.{quote(table)}"
        names = ", ".join(quote(c.name) for c in output.columns)
        casts = ", ".join(
            f"cast({quote(c.name)} as {c.dtype}) as {quote(c.name)}" for c in output.columns
        )
        con = self._con
        con.register("_esa_frame", frame[list(output.column_names)])
        try:
            try:
                con.execute(
                    f"create or replace temp table _esa_cast as select {casts} from _esa_frame"
                )
            except duckdb.Error as exc:
                raise ModuleOutputError(f"{label}: a value has the wrong type: {exc}") from exc
            keys = ", ".join(quote(k) for k in output.key)
            repeated = con.execute(
                f"select 1 from _esa_cast group by {keys} having count(*) > 1 limit 1"
            ).fetchall()
            if repeated:
                raise ModuleOutputError(f"{label}: the key is not unique after the cast")
            if scope:
                where = " and ".join(f"{quote(c)} = ?" for c in scope)
                con.execute(f"delete from {target} where {where}", list(scope.values()))
            else:
                con.execute(f"delete from {target}")
            con.execute(f"insert into {target} ({names}) select {names} from _esa_cast")
            con.execute("drop table _esa_cast")
        finally:
            # After a DuckDB error the transaction is aborted, so this call fails too.
            # It must not replace the real error.
            with contextlib.suppress(duckdb.Error):
                con.unregister("_esa_frame")

    def _output(self, table: str) -> OutputTable:
        for output in self._manifest.outputs:
            if output.name == table:
                return output
        raise ModuleAccessError(f"{self._manifest.name}: may not write {table}")


def _check_frame(
    label: str, output: OutputTable, frame: pd.DataFrame, scope: Mapping[str, object]
) -> None:
    declared, actual = set(output.column_names), set(frame.columns)
    if declared != actual:
        missing = ", ".join(sorted(declared - actual)) or "none"
        extra = ", ".join(sorted(actual - declared)) or "none"
        raise ModuleOutputError(f"{label}: wrong columns. missing: {missing}; extra: {extra}")

    for column in scope:
        if column not in output.key:
            raise ModuleOutputError(f"{label}: scope column {column} is not a key column")
    if output.by_season and "season" not in scope:
        raise ModuleOutputError(f"{label}: a by-season table needs season in the scope")
    for column, value in scope.items():
        if not (frame[column] == value).all():
            raise ModuleOutputError(f"{label}: a row is out of the scope {column}={value!r}")

    for declared_column in output.columns:
        name = declared_column.name
        if not declared_column.nullable and frame[name].isna().any():
            raise ModuleOutputError(f"{label}: null in column {name}")
    if frame.duplicated(list(output.key)).any():
        raise ModuleOutputError(f"{label}: the key is not unique")

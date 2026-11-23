import duckdb
import pytest


@pytest.fixture
def con(tmp_path):
    """A warehouse file with a small core.fct_shot: two rows in 2024-25, one in 2025-26."""
    connection = duckdb.connect(str(tmp_path / "warehouse.duckdb"))
    connection.execute("create schema core")
    connection.execute(
        """
        create table core.fct_shot as
        select * from (values ('2024-25', 1::bigint), ('2024-25', 2::bigint),
                              ('2025-26', 1::bigint)) as t(season, player_id)
        """
    )
    yield connection
    connection.close()

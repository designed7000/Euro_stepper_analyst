import sys
from datetime import date
from pathlib import Path

import duckdb
import pytest

from esa.settings import Settings

sys.path.insert(0, str(Path(__file__).parents[1] / "modules" / "shot_dna"))  # for synth

TODAY = date(2025, 11, 15)


def write_shots(path, shots):
    """Make a warehouse file whose core.fct_shot holds the shots."""
    con = duckdb.connect(str(path))
    con.execute("create schema if not exists core")
    con.register("_shots", shots)
    con.execute(
        "create or replace table core.fct_shot as "
        "select * replace (cast(game_date as date) as game_date) from _shots"
    )
    con.close()


@pytest.fixture
def settings(tmp_path):
    """A lake with a small warehouse: a few shots in each of three seasons."""
    import pandas as pd
    from synth import SynthPlayer, make_shots

    shots = pd.concat(
        [
            make_shots([SynthPlayer(1, 20, {"rim": 1.0})], season=season, games=4)
            for season in ("2023-24", "2024-25", "2025-26")
        ],
        ignore_index=True,
    )
    settings = Settings(lake_dir=tmp_path, first_season=2023)
    write_shots(settings.duckdb_path, shots)
    return settings

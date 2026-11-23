import numpy as np
import pandas as pd
import pytest
from synth import REGIONS, SynthPlayer, make_shots

from esa.modules.shot_dna.filters import shot_cells

COLUMNS = [
    "season",
    "player_id",
    "game_id",
    "game_date",
    "hex_q",
    "hex_r",
    "family",
    "period",
    "attempts",
    "makes",
    "expected_makes",
]


def _shots(p=0.4):
    players = [SynthPlayer(1, 200, {name: 1.0 for name in REGIONS}), SynthPlayer(2, 50, {"rim": 1})]
    return make_shots(players, games=5).assign(p=p)


def test_shot_cells_sums_agree_with_the_shots():
    shots = _shots()
    cells = shot_cells(shots, hex_radius_ft=1.5)
    assert list(cells.columns) == COLUMNS
    assert cells["attempts"].sum() == len(shots)
    assert cells["makes"].sum() == shots["made"].sum()
    assert cells["expected_makes"].sum() == pytest.approx(0.4 * len(shots))


def test_shot_cells_key_is_unique():
    cells = shot_cells(_shots(), hex_radius_ft=1.5)
    key = ["season", "player_id", "game_id", "hex_q", "hex_r", "family", "period"]
    assert not cells.duplicated(key).any()


def test_shot_cells_has_no_coordinates():
    cells = shot_cells(_shots(), hex_radius_ft=1.5)
    assert "loc_x_ft" not in cells.columns and "loc_y_ft" not in cells.columns


def test_overtime_periods_are_period_five():
    shots = _shots()
    period = shots["period"].to_numpy(copy=True)
    period[:3] = [5, 6, 8]
    shots = shots.assign(period=period)
    cells = shot_cells(shots, hex_radius_ft=1.5)
    assert cells["period"].max() == 5
    assert cells.loc[cells["period"] == 5, "attempts"].sum() == 3


def test_shot_beyond_half_court_is_in_shot_cells():
    shots = _shots()
    shots.loc[shots.index[0], ["loc_x_ft", "loc_y_ft"]] = [25.0, 87.8]
    cells = shot_cells(shots, hex_radius_ft=1.5)
    assert cells["attempts"].sum() == len(shots)
    assert cells["hex_r"].max() > 30


def test_expected_makes_are_null_when_the_league_model_was_skipped():
    cells = shot_cells(_shots(p=np.nan), hex_radius_ft=1.5)
    assert cells["expected_makes"].isna().all()


def test_shot_cells_of_no_shots_has_the_columns():
    cells = shot_cells(_shots().head(0), hex_radius_ft=1.5)
    assert cells.empty and list(cells.columns) == COLUMNS
    assert isinstance(cells, pd.DataFrame)

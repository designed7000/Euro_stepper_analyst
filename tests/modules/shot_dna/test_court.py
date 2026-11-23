import numpy as np
import pandas as pd
from synth import REGIONS, SynthPlayer

from esa.modules.shot_dna.config import ShotDnaConfig, module_version, required_shots
from esa.modules.shot_dna.court import (
    cell_centers,
    cell_index,
    grid_shape,
    hex_index,
    in_half_court,
    shot_family,
    zone_group,
)

FCT_SHOT_COLUMNS = [
    "shot_id",
    "game_id",
    "game_event_id",
    "player_id",
    "team_id",
    "season",
    "game_date",
    "period",
    "seconds_remaining",
    "action_type",
    "shot_value",
    "zone_basic",
    "zone_area",
    "zone_range",
    "shot_distance_ft",
    "loc_x_ft",
    "loc_y_ft",
    "made",
]


def test_grid_shape_for_one_foot_cells():
    assert grid_shape(1.0) == (47, 50)


def test_cell_index_of_the_hoop():
    assert cell_index(np.array([0.0]), np.array([0.0]), 1.0)[0] == 5 * 50 + 25


def test_cell_index_clips_edge_shots():
    idx = cell_index(np.array([25.0, -25.0]), np.array([87.8, -5.25]), 1.0)
    assert idx.tolist() == [46 * 50 + 49, 0]


def test_cell_centers_agree_with_cell_index():
    centers = cell_centers(1.0)
    assert centers.shape == (2350, 2)
    assert cell_index(centers[:, 0], centers[:, 1], 1.0).tolist() == list(range(2350))


def test_in_half_court():
    assert in_half_court(np.array([41.7, 41.75])).tolist() == [True, False]


def test_hex_index_of_hex_centers():
    r = 1.5
    q, s = hex_index(np.array([0.0, r * 3**0.5, r * 3**0.5 / 2]), np.array([0.0, 0.0, 1.5 * r]), r)
    assert list(zip(q.tolist(), s.tolist(), strict=True)) == [(0, 0), (1, 0), (0, 1)]


def test_hex_index_near_a_center_rounds_to_it():
    r = 1.5
    q, s = hex_index(np.array([r * 3**0.5 + 0.3]), np.array([-0.3]), r)
    assert (q[0], s[0]) == (1, 0)


def test_shot_family_rules():
    labels = {
        "Jump Shot": "jump_shot",
        "Step Back Jump shot": "jump_shot",
        "Driving Floating Bank Jump Shot": "floater",
        "Turnaround Hook Shot": "hook",
        "Tip Layup Shot": "putback",
        "Putback Dunk Shot": "dunk",
        "Alley Oop Layup shot": "layup",
        "Driving Finger Roll Layup Shot": "layup",
        "Turnaround Bank shot": "jump_shot",
        "No Shot": "other",
        "Spinning Jump Shot": "jump_shot",
        "Wild Heave": "other",
    }
    assert shot_family(pd.Series(list(labels))).tolist() == list(labels.values())


def test_zone_group_is_the_legacy_mapping():
    zones = pd.Series(["Restricted Area", "Left Corner 3", "Backcourt", "New Zone"])
    assert zone_group(zones).tolist() == ["Rim", "3-Point", "Other", "Other"]


def test_module_version_changes_with_config():
    assert module_version(ShotDnaConfig()) != module_version(ShotDnaConfig(min_shots=100))


def test_module_version_is_stable():
    assert module_version(ShotDnaConfig()) == module_version(ShotDnaConfig())


def test_required_shots_grows_with_the_current_season():
    c = ShotDnaConfig()
    assert required_shots(190, floor=50, is_current=True, config=c) == 50
    assert required_shots(190, floor=100, is_current=True, config=c) == 100
    assert required_shots(615, floor=50, is_current=True, config=c) == 100
    assert required_shots(1230, floor=50, is_current=True, config=c) == 200
    assert required_shots(1300, floor=50, is_current=True, config=c) == 200


def test_required_shots_is_never_above_the_full_minimum():
    config = ShotDnaConfig(min_shots=80)
    assert required_shots(10, floor=100, is_current=True, config=config) == 80


def test_required_shots_of_a_complete_season_is_fixed():
    assert required_shots(1059, floor=50, is_current=False, config=ShotDnaConfig()) == 200


def test_synthetic_shots_have_the_columns_of_fct_shot(make_shots):
    players = [SynthPlayer(1, 50, {name: 1.0 for name in REGIONS}, teams=(100, 200))]
    shots = make_shots(players, games=5)
    assert list(shots.columns) == FCT_SHOT_COLUMNS and len(shots) == 50
    assert shots["shot_id"].is_unique
    assert set(shots["team_id"]) == {100, 200}
    assert shots["period"].between(1, 4).all()

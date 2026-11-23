import numpy as np
import pandas as pd
import pytest

from esa.modules.shot_dna.court import cell_centers, cell_index
from esa.modules.shot_dna.similarity import (
    diet_distance,
    ground_cost,
    making_distance,
    nearest,
)

CORNER, WING, RIM = (-22.0, 0.0), (-17.0, 16.0), (0.0, 0.0)
COLUMNS = [
    "season",
    "player_id",
    "rank",
    "other_season",
    "other_player_id",
    "diet_distance",
    "making_distance",
]


def _one_cell_bases():
    centers = cell_centers(1.0)
    H = np.zeros((3, len(centers)))
    for row, (x, y) in enumerate((CORNER, WING, RIM)):
        H[row, cell_index(np.array([x]), np.array([y]), 1.0)[0]] = 1.0
    return H, centers


def _line_cost(k):
    positions = np.arange(k, dtype=float)
    return np.abs(positions[:, None] - positions[None, :])


def _dna(rows, k):
    frame = pd.DataFrame(rows, columns=["season", "player_id", *[f"w_{i + 1}" for i in range(k)]])
    return frame.astype({"player_id": "int64"})


def _effects(dna, k, value=0.0, sd=1.0):
    rows = [
        (season, player_id, basis, value, sd)
        for season, player_id in zip(dna["season"], dna["player_id"], strict=True)
        for basis in range(k + 1)
    ]
    return pd.DataFrame(
        rows, columns=["season", "player_id", "basis_k", "effect_mean", "effect_sd"]
    )


def _random_dna(n=40, k=4, seed=0):
    rng = np.random.default_rng(seed)
    weights = rng.dirichlet(np.ones(k), size=n)
    rows = [("2023-24" if i % 2 else "2024-25", i // 2 + 1, *weights[i].tolist()) for i in range(n)]
    return _dna(rows, k)


def test_ground_cost_of_one_cell_bases_is_the_court_distance():
    H, centers = _one_cell_bases()
    cost = ground_cost(H, centers)
    assert cost[0, 1] == pytest.approx(16.8, abs=1.0)
    assert cost[0, 2] == pytest.approx(22.0, abs=1.0)
    assert cost[1, 2] == pytest.approx(23.3, abs=1.0)
    assert np.array_equal(cost, cost.T)
    assert (np.diag(cost) == 0).all()


def test_ground_cost_of_spread_bases_moves_the_mass():
    centers = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
    H = np.array([[0.5, 0.5, 0.0], [0.0, 0.5, 0.5]])
    assert ground_cost(H, centers)[0, 1] == pytest.approx(10.0)


def test_diet_distance_knows_near_court_areas():
    H, centers = _one_cell_bases()
    cost = ground_cost(H, centers)
    corner, wing, rim = np.eye(3)
    assert np.abs(corner - wing).sum() == np.abs(corner - rim).sum()
    assert diet_distance(corner, wing, cost) < diet_distance(corner, rim, cost)


def test_diet_distance_of_the_same_diet_is_zero():
    w = np.array([0.2, 0.3, 0.5])
    assert diet_distance(w, w, _line_cost(3)) == pytest.approx(0.0)


def test_diet_distance_normalizes_the_weights():
    cost = _line_cost(2)
    assert diet_distance(np.array([2.0, 0.0]), np.array([0.0, 4.0]), cost) == pytest.approx(1.0)


def test_making_distance_formula():
    d = making_distance(
        np.array([1.0, 0.0]),
        np.ones(2),
        np.zeros(2),
        np.ones(2),
        np.array([1.0, 0.0]),
        np.array([1.0, 0.0]),
    )
    assert d == pytest.approx(0.5**0.5)


def test_making_distance_uses_the_mean_diet():
    d = making_distance(
        np.array([2.0, 0.0]),
        np.ones(2),
        np.zeros(2),
        np.ones(2),
        np.array([1.0, 0.0]),
        np.array([0.0, 1.0]),
    )
    # ω = (0.5, 0.5), so 0.5 × 4 / 2 = 1
    assert d == pytest.approx(1.0)


def test_nearest_does_not_list_the_same_player():
    dna = _random_dna()
    result = nearest(dna, _effects(dna, 4), _line_cost(4), n=5, candidates=10)
    assert list(result.columns) == COLUMNS
    assert (result["player_id"] != result["other_player_id"]).all()


def test_nearest_ranks_start_at_one():
    dna = _random_dna()
    result = nearest(dna, _effects(dna, 4), _line_cost(4), n=5, candidates=10)
    ranks = result.groupby(["season", "player_id"])["rank"].apply(list)
    assert all(value == [1, 2, 3, 4, 5] for value in ranks)
    assert len(ranks) == len(dna)


def test_nearest_with_all_candidates_agrees_with_brute_force():
    dna = _random_dna()
    cost = _line_cost(4)
    result = nearest(dna, _effects(dna, 4), cost, n=3, candidates=len(dna))
    W = dna[["w_1", "w_2", "w_3", "w_4"]].to_numpy()
    for i, row in dna.iterrows():
        others = [
            (diet_distance(W[i], W[j], cost), dna.at[j, "season"], int(dna.at[j, "player_id"]))
            for j in range(len(dna))
            if dna.at[j, "player_id"] != row["player_id"]
        ]
        expected = [(s, p) for _, s, p in sorted(others)[:3]]
        got = result[
            (result["season"] == row["season"]) & (result["player_id"] == row["player_id"])
        ]
        assert list(zip(got["other_season"], got["other_player_id"], strict=True)) == expected


def test_nearest_lists_other_seasons():
    rows = [
        ("2023-24", 1, 1.0, 0.0),
        ("2024-25", 2, 1.0, 0.0),
        ("2024-25", 3, 0.0, 1.0),
    ]
    dna = _dna(rows, 2)
    result = nearest(dna, _effects(dna, 2), _line_cost(2), n=1, candidates=2)
    first = result[result["player_id"] == 1].iloc[0]
    assert (first["other_season"], first["other_player_id"]) == ("2024-25", 2)


def test_nearest_making_distance_is_null_if_effects_are_absent():
    rows = [("2024-25", 1, 1.0, 0.0), ("2024-25", 2, 0.9, 0.1), ("2024-25", 3, 0.8, 0.2)]
    dna = _dna(rows, 2)
    effects = _effects(dna[dna["player_id"] != 3], 2)
    result = nearest(dna, effects, _line_cost(2), n=2, candidates=2)
    with_three = result[(result["player_id"] == 3) | (result["other_player_id"] == 3)]
    without = result[(result["player_id"] != 3) & (result["other_player_id"] != 3)]
    assert with_three["making_distance"].isna().all()
    assert without["making_distance"].notna().all()


def test_nearest_ignores_the_all_bases_effect():
    rows = [("2024-25", 1, 1.0, 0.0), ("2024-25", 2, 1.0, 0.0)]
    dna = _dna(rows, 2)
    effects = _effects(dna, 2)
    effects.loc[(effects["player_id"] == 1) & (effects["basis_k"] == 0), "effect_mean"] = 9.0
    result = nearest(dna, effects, _line_cost(2), n=1, candidates=1)
    assert result["making_distance"].tolist() == pytest.approx([0.0, 0.0])


def test_nearest_with_too_few_players_has_no_error():
    dna = _dna([("2024-25", 1, 1.0, 0.0)], 2)
    result = nearest(dna, _effects(dna, 2), _line_cost(2), n=3, candidates=5)
    assert result.empty and list(result.columns) == COLUMNS


def test_nearest_with_no_players_has_no_error():
    dna = _dna([], 2)
    result = nearest(dna, _effects(dna, 2), _line_cost(2), n=3, candidates=5)
    assert result.empty and list(result.columns) == COLUMNS

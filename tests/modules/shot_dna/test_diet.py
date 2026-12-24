import multiprocessing

import numpy as np
import pandas as pd
import pytest
from synth import REGIONS, SynthPlayer, make_shots

from esa.modules.shot_dna.config import ShotDnaConfig, ShotDnaError
from esa.modules.shot_dna.court import cell_centers, cell_index
from esa.modules.shot_dna.diet import (
    align_bases,
    basis_labels,
    cell_owner,
    densities,
    fit_bases,
    heldout_loglik,
    select_config,
    split_by_game,
    split_half_reliability,
    stability,
    weights,
)
from esa.progress import listening

NAMES = list(REGIONS)


def _players(n=30, shots=400, seed=1):
    rng = np.random.default_rng(seed)
    return [
        SynthPlayer(i + 1, shots, dict(zip(NAMES, rng.dirichlet(np.ones(3)), strict=True)))
        for i in range(n)
    ]


@pytest.fixture(scope="module")
def fitted():
    players = _players()
    shots = make_shots(players)
    index, X = densities(shots, cell_ft=1.0, sigma_ft=1.5)
    H, Hs = fit_bases(X, 3, seeds=3, max_iter=500, base_seed=0)
    return players, shots, index, X, H, Hs


def _basis_of(H, region):
    x, y = REGIONS[region].center
    cell = cell_index(np.array([x]), np.array([y]), 1.0)[0]
    return int(np.argmax(H[:, cell]))


def test_densities_rows_sum_to_one_and_skip_beyond_half_court():
    shots = make_shots([SynthPlayer(1, 100, {"rim": 1.0}), SynthPlayer(2, 5, {"rim": 1.0})])
    first = shots.index[shots["player_id"] == 1][0]
    shots.loc[first, "loc_y_ft"] = 60.0
    shots.loc[shots["player_id"] == 2, "loc_y_ft"] = 60.0
    index, X = densities(shots, cell_ft=1.0, sigma_ft=1.5)
    assert index["player_id"].tolist() == [1]
    assert index["shots"].tolist() == [99]
    assert X.shape == (1, 2350)
    assert X.sum(axis=1) == pytest.approx([1.0])
    assert (X >= 0).all()


def test_densities_smooth_a_single_shot():
    shots = make_shots([SynthPlayer(1, 1, {"top3": 1.0})])
    _, X = densities(shots, cell_ft=1.0, sigma_ft=1.5)
    assert (X[0] > 0).sum() > 9


def test_fit_bases_finds_the_planted_regions(fitted):
    *_, H, _ = fitted
    centers = cell_centers(1.0)
    peaks = centers[np.argmax(H, axis=1)]
    for region in REGIONS.values():
        assert np.hypot(*(peaks - np.array(region.center)).T).min() <= 2.0


def test_fit_bases_rows_sum_to_one_and_each_seed_is_returned(fitted):
    *_, H, Hs = fitted
    assert H.sum(axis=1) == pytest.approx(np.ones(3))
    assert len(Hs) == 3


def test_bases_are_in_sequence_of_decreasing_mean_weight(fitted):
    _, _, _, X, H, _ = fitted
    mean_weight = weights(X, H, max_iter=500).mean(axis=0)
    assert (np.diff(mean_weight) <= 1e-3).all()


def test_weights_recover_the_planted_diets(fitted):
    players, _, index, X, H, _ = fitted
    W = weights(X, H, max_iter=500)
    by_id = {p.player_id: p for p in players}
    for name in NAMES:
        truth = [by_id[i].diet[name] for i in index["player_id"]]
        assert np.corrcoef(truth, W[:, _basis_of(H, name)])[0, 1] > 0.9


def test_weights_of_a_rim_only_player(fitted):
    *_, H, _ = fitted
    shots = make_shots([SynthPlayer(99, 300, {"rim": 1.0})], seed=5)
    _, X = densities(shots, cell_ft=1.0, sigma_ft=1.5)
    W = weights(X, H, max_iter=500)
    assert W[0, _basis_of(H, "rim")] > 0.8
    assert W.sum() == pytest.approx(1.0)
    assert (W >= 0).all()


def test_weights_have_settled_at_max_iter(fitted):
    _, _, _, X, H, _ = fitted
    W = weights(X, H, max_iter=ShotDnaConfig().nmf_max_iter)

    # The exact optimum of the KL loss, from many EM steps with no stop rule.
    exact = np.full_like(W, 1 / len(H))
    for _ in range(5000):
        ratio = X / np.maximum(exact @ H, 1e-12)
        exact = exact * (ratio @ H.T) / H.sum(axis=1)
    exact = exact / exact.sum(axis=1, keepdims=True)
    assert np.abs(W - exact).max() < 1e-3


def test_stability_of_identical_fits_is_one():
    H = np.random.default_rng(0).random((3, 20))
    assert stability([H, H[[2, 0, 1]], H]) == pytest.approx(1.0)


def test_stability_of_different_fits_is_below_one():
    rng = np.random.default_rng(0)
    assert stability([rng.random((3, 20)), rng.random((3, 20))]) < 0.95


def test_align_bases_restores_the_reference_sequence():
    H = np.random.default_rng(0).random((4, 30))
    assert align_bases(H, H[[2, 0, 3, 1]]) == pytest.approx(H)


def test_heldout_loglik_is_better_for_the_true_bases(fitted):
    _, shots, _, X, H, _ = fitted
    wrong = np.random.default_rng(0).random(H.shape)
    wrong = wrong / wrong.sum(axis=1, keepdims=True)
    counts = np.zeros_like(X)
    cells = cell_index(shots["loc_x_ft"].to_numpy(), shots["loc_y_ft"].to_numpy(), 1.0)
    np.add.at(counts, (shots["player_id"].to_numpy() - 1, cells), 1)
    assert heldout_loglik(H, X, counts, max_iter=200) > heldout_loglik(
        wrong, X, counts, max_iter=200
    )


def test_select_config_picks_three_bases_for_three_regions():
    shots = make_shots(_players())
    cfg = ShotDnaConfig(ks=(2, 3, 5), sigmas_ft=(1.5,), nmf_seeds=3, min_shots=100)
    sel = select_config(shots, cfg)
    assert sel.k == 3 and len(sel.grid) == 3 and sel.grid["selected"].sum() == 1
    assert sel.sigma_ft == 1.5
    assert list(sel.grid.columns) == ["k", "sigma_ft", "heldout_ll", "stability", "selected"]


def test_select_config_with_no_stable_set_fails():
    shots = make_shots(_players(n=10))
    cfg = ShotDnaConfig(
        ks=(2,), sigmas_ft=(1.5,), nmf_seeds=2, nmf_max_iter=50, min_shots=100, stability_min=1.01
    )
    with pytest.raises(ShotDnaError, match="no stable basis set"):
        select_config(shots, cfg)


def test_select_config_with_no_qualified_player_fails():
    shots = make_shots(_players(n=2, shots=20))
    with pytest.raises(ShotDnaError, match="qualified"):
        select_config(shots, ShotDnaConfig(ks=(2,), sigmas_ft=(1.5,)))


def test_cell_owner_numbers_start_at_one():
    H = np.array([[0.9, 0.1, 0.0], [0.1, 0.9, 1.0]])
    assert cell_owner(H, np.array([0.5, 0.5])).tolist() == [1, 2, 2]


def test_cell_owner_uses_the_league_share():
    H = np.array([[0.6, 0.4], [0.4, 0.6]])
    assert cell_owner(H, np.array([0.9, 0.1])).tolist() == [1, 1]


def test_basis_labels_are_unique():
    frame = pd.DataFrame(
        {
            "basis_k": [1, 1, 2, 3],
            "zone_basic": ["Restricted Area", "Restricted Area", "Restricted Area", "Mid-Range"],
            "zone_area": ["Center(C)", "Center(C)", "Center(C)", "Left Side(L)"],
        }
    )
    labels = basis_labels(frame)
    assert labels["basis_k"].tolist() == [1, 2, 3]
    assert labels["label"].tolist() == [
        "Restricted Area · Center(C)",
        "Restricted Area · Center(C) (2)",
        "Mid-Range · Left Side(L)",
    ]
    assert labels["league_share"].tolist() == pytest.approx([0.5, 0.25, 0.25])


def test_split_by_game_puts_each_game_in_one_half():
    shots = make_shots(_players(n=3, shots=100), games=10)
    a, b = split_by_game(shots)
    assert len(a) + len(b) == len(shots)
    assert list(a.columns) == list(shots.columns)
    for player_id in shots["player_id"].unique():
        games_a = set(a.loc[a["player_id"] == player_id, "game_id"])
        games_b = set(b.loc[b["player_id"] == player_id, "game_id"])
        assert games_a and games_b and not games_a & games_b


def test_split_half_reliability_is_high_for_stable_diets(fitted):
    _, shots, _, _, H, _ = fitted
    result = split_half_reliability(shots, H, sigma_ft=1.5, config=ShotDnaConfig())
    assert list(result.columns) == ["metric", "subgroup", "value"]
    rows = result.set_index(["metric", "subgroup"])["value"]
    assert rows["r_spearman_brown", "mean"] > 0.8
    assert rows["n_players", "all"] == 30
    assert ("r_spearman_brown", "basis 3") in rows.index


def test_split_half_with_no_qualified_player_has_no_error(fitted):
    *_, H, _ = fitted
    shots = make_shots(_players(n=2, shots=20))
    result = split_half_reliability(shots, H, sigma_ft=1.5, config=ShotDnaConfig())
    rows = result.set_index(["metric", "subgroup"])["value"]
    assert rows["n_players", "all"] == 0
    assert np.isnan(rows["r_spearman_brown", "mean"])


GRID = ShotDnaConfig(sigmas_ft=(1.5, 3.0), ks=(2, 3), nmf_seeds=2, min_shots=100)


@pytest.fixture(scope="module")
def grid_shots():
    return make_shots(_players(n=12, shots=300))


def test_select_config_parallel_equals_serial(grid_shots):
    serial = select_config(grid_shots, GRID, workers=1)
    parallel = select_config(grid_shots, GRID, workers=3)
    assert (parallel.k, parallel.sigma_ft) == (serial.k, serial.sigma_ft)
    pd.testing.assert_frame_equal(parallel.grid, serial.grid, check_exact=True)


def test_fit_bases_parallel_equals_serial(fitted):
    *_, X, _, _ = fitted
    H, Hs = fit_bases(X, 3, seeds=3, max_iter=100, base_seed=0, workers=1)
    H_parallel, Hs_parallel = fit_bases(X, 3, seeds=3, max_iter=100, base_seed=0, workers=3)
    assert np.array_equal(H_parallel, H)
    assert len(Hs_parallel) == len(Hs)
    assert all(np.array_equal(a, b) for a, b in zip(Hs_parallel, Hs, strict=True))


def test_more_workers_than_fits_is_fine_in_parallel(fitted):
    *_, X, _, _ = fitted
    H, _ = fit_bases(X, 2, seeds=2, max_iter=50, base_seed=0)
    H_parallel, _ = fit_bases(X, 2, seeds=2, max_iter=50, base_seed=0, workers=16)
    assert np.array_equal(H_parallel, H)


def test_ctrl_c_in_a_parallel_select_stops_the_workers(grid_shots):
    def stop(event):
        if event.kind == "progress":
            raise KeyboardInterrupt

    with listening(stop), pytest.raises(KeyboardInterrupt):
        select_config(grid_shots, GRID, workers=2)
    assert multiprocessing.active_children() == []


@pytest.mark.parametrize("workers", [1, 3])
def test_select_config_reports_each_fit_and_each_point(grid_shots, workers):
    events = []
    with listening(events.append):
        select_config(grid_shots, GRID, workers=workers)
    fits = [(e.done, e.total) for e in events if e.kind == "progress"]
    assert fits == [(done, 8) for done in range(1, 9)]  # 2 smoothing x 2 k x 2 seeds
    scored = [e.text for e in events if e.kind == "metric" and e.name == "heldout_ll"]
    assert sorted(scored) == ["k=2 sigma=1.5", "k=2 sigma=3.0", "k=3 sigma=1.5", "k=3 sigma=3.0"]

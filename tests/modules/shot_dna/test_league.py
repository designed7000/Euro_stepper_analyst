import numpy as np
import pandas as pd
import pytest
from synth import REGIONS, SynthPlayer, make_shots

from esa.modules.shot_dna.config import ShotDnaError
from esa.modules.shot_dna.league import (
    calibration,
    features,
    fit_boosting,
    fit_zone_baseline,
    league_metrics,
    oof_predict,
)

NAMES = list(REGIONS)


def _players(n, shots=400, seed=1):
    rng = np.random.default_rng(seed)
    return [
        SynthPlayer(i + 1, shots, dict(zip(NAMES, rng.dirichlet(np.ones(3)), strict=True)))
        for i in range(n)
    ]


def _boosting(train):
    return fit_boosting(train, rare_min=5, seed=0)


def test_features_have_the_geometry():
    shots = pd.DataFrame(
        {"loc_x_ft": [3.0], "loc_y_ft": [4.0], "shot_value": [2], "action_type": ["Jump Shot"]}
    )
    frame = features(shots, {"Jump Shot": 0})
    assert list(frame.columns) == [
        "loc_x_ft",
        "loc_y_ft",
        "distance_ft",
        "angle",
        "shot_value",
        "action",
    ]
    assert frame["distance_ft"].iloc[0] == pytest.approx(5.0)
    assert frame["angle"].iloc[0] == pytest.approx(np.arctan2(3.0, 4.0))
    assert frame["action"].iloc[0] == 0


def test_features_give_nan_for_an_unknown_action():
    shots = pd.DataFrame(
        {"loc_x_ft": [0.0], "loc_y_ft": [1.0], "shot_value": [2], "action_type": ["New Shot"]}
    )
    assert np.isnan(features(shots, {"Jump Shot": 0})["action"].iloc[0])


def test_oof_never_trains_on_the_predicted_game():
    shots = make_shots(_players(5, shots=100), games=12)
    trained, predicted = [], []

    def spy_fit(train):
        games = set(train["game_id"])
        trained.append(games)

        def predict(rows):
            predicted.append(rows["shot_id"].tolist())
            assert not games & set(rows["game_id"])
            return np.full(len(rows), 0.5)

        return predict

    result = oof_predict(shots, folds=5, fit=spy_fit)
    assert len(trained) == 5
    assert sorted(s for rows in predicted for s in rows) == sorted(shots["shot_id"])
    assert (result == 0.5).all()


def test_oof_puts_each_prediction_on_its_own_row():
    shots = make_shots(_players(3, shots=60), games=6).sample(frac=1.0, random_state=0)

    def fit(_train):
        return lambda rows: rows["game_event_id"].to_numpy(dtype=float)

    assert oof_predict(shots, folds=3, fit=fit).tolist() == shots["game_event_id"].tolist()


def test_oof_with_one_game_fails():
    shots = make_shots(_players(2, shots=20), games=1)
    with pytest.raises(ShotDnaError, match="2 games"):
        oof_predict(shots, folds=5, fit=_boosting)


def test_oof_with_three_games_uses_three_folds():
    shots = make_shots(_players(3, shots=60), games=3)
    fits = []

    def fit(train):
        fits.append(1)
        return lambda rows: np.full(len(rows), 0.5)

    oof_predict(shots, folds=5, fit=fit)
    assert len(fits) == 3


def test_boosting_is_calibrated_on_synthetic_shots():
    shots = make_shots(_players(50))
    p = oof_predict(shots, folds=5, fit=_boosting)
    assert abs(p.mean() - shots["made"].mean()) < 0.02


def test_unseen_action_type_gets_a_probability():
    shots = make_shots(_players(5, shots=200))
    predict = _boosting(shots)
    row = shots.head(1).assign(action_type="Alley Oop Dunk Shot")
    p = predict(row)
    assert 0 < p[0] < 1


def test_boosting_with_one_class_gives_a_probability():
    shots = make_shots(_players(2, shots=30)).assign(made=True)
    p = _boosting(shots)(shots.head(3))
    assert ((p > 0) & (p < 1)).all()


def test_boosting_with_a_very_small_train_set():
    shots = make_shots(_players(1, shots=12), seed=3)
    assert shots["made"].nunique() == 2
    p = _boosting(shots)(shots)
    assert ((p > 0) & (p < 1)).all()


def _zones(basic, made):
    return pd.DataFrame(
        {"zone_basic": basic, "zone_area": "Center(C)", "zone_range": "8-16 ft.", "made": made}
    )


def test_zone_baseline_uses_the_zone_rate_and_falls_back():
    train = _zones(["A", "A", "A", "A", "B", "B"], [True, True, True, False, False, True])
    predict = fit_zone_baseline(train)
    p = predict(_zones(["A", "B", "New"], [True, True, True]))
    assert p.tolist() == pytest.approx([0.75, 0.5, 4 / 6])


def test_zone_baseline_never_gives_zero_or_one():
    train = _zones(["A", "A", "B", "B"], [True, True, False, False])
    p = fit_zone_baseline(train)(_zones(["A", "B"], [True, True]))
    assert ((p > 0) & (p < 1)).all()


def test_league_metrics_has_each_metric_and_group():
    made = np.array([1, 0, 1, 0])
    result = league_metrics(
        made,
        np.array([0.9, 0.1, 0.8, 0.2]),
        np.full(4, 0.5),
        pd.Series(["Rim", "Rim", "3-Point", "3-Point"]),
    )
    assert list(result.columns) == ["metric", "subgroup", "value"]
    metrics = {"log_loss_model", "log_loss_baseline", "brier_model", "brier_baseline"}
    assert set(result["metric"]) == metrics
    assert set(result["subgroup"]) == {"all", "Rim", "3-Point"}
    assert len(result) == 12
    rows = result.set_index(["metric", "subgroup"])["value"]
    assert rows["log_loss_model", "all"] < rows["log_loss_baseline", "all"]
    assert rows["brier_baseline", "all"] == pytest.approx(0.25)


def test_league_metrics_with_a_group_of_one_class():
    result = league_metrics(
        np.array([1, 1, 0, 1]),
        np.full(4, 0.6),
        np.full(4, 0.5),
        pd.Series(["Rim", "Rim", "3-Point", "3-Point"]),
    )
    assert result["value"].notna().all()


def test_calibration_bins():
    made = np.array([0, 1, 1, 1])
    p = np.array([0.05, 0.15, 0.95, 1.0])
    result = calibration(made, p)
    rows = result.set_index(["metric", "subgroup"])["value"]
    assert set(result["subgroup"]) == {"0.0-0.1", "0.1-0.2", "0.9-1.0"}
    assert rows["shots", "0.9-1.0"] == 2
    assert rows["predicted", "0.9-1.0"] == pytest.approx(0.975)
    assert rows["observed", "0.0-0.1"] == 0

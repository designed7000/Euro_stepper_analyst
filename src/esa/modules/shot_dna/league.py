"""League make model: the chance of a make from location and action type, out of fold."""

from collections.abc import Callable, Mapping

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import GroupKFold

from esa import progress
from esa.modules.shot_dna.config import ShotDnaError

Predictor = Callable[[pd.DataFrame], np.ndarray]

_FEATURES = ("loc_x_ft", "loc_y_ft", "distance_ft", "angle", "shot_value", "action")
_ZONE_COLUMNS = ["zone_basic", "zone_area", "zone_range"]
_MIN_RATE = 1e-3  # a zone with all makes or all misses must not give an infinite log loss
_EARLY_STOP_MIN_ROWS = 200  # the validation split needs enough rows of each class
_EARLY_STOP_MIN_CLASS = 20


def features(shots: pd.DataFrame, codes: Mapping[str, int]) -> pd.DataFrame:
    """Return the model features. A rare or unknown action type is NaN (missing)."""
    x = shots["loc_x_ft"].to_numpy(dtype=float)
    y = shots["loc_y_ft"].to_numpy(dtype=float)
    frame = pd.DataFrame(
        {
            "loc_x_ft": x,
            "loc_y_ft": y,
            "distance_ft": np.hypot(x, y),
            "angle": np.arctan2(x, y),
            "shot_value": shots["shot_value"].to_numpy(dtype=float),
            "action": shots["action_type"].map(dict(codes)).to_numpy(dtype=float),
        }
    )
    return frame[list(_FEATURES)]


def fit_boosting(train: pd.DataFrame, *, rare_min: int, seed: int) -> Predictor:
    """Fit gradient boosting. The predictor applies the action codes of the train set."""
    made = train["made"].to_numpy(dtype=int)
    makes = int(made.sum())
    smaller_class = min(makes, len(made) - makes)
    if smaller_class == 0:
        rate = (makes + 1) / (len(made) + 2)
        return lambda rows: np.full(len(rows), rate)

    attempts = train["action_type"].value_counts()
    kept = sorted(attempts[attempts >= rare_min].index)
    codes = {label: code for code, label in enumerate(kept)}
    model = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.1,
        max_leaf_nodes=31,
        categorical_features=[_FEATURES.index("action")],
        early_stopping=(
            len(made) >= _EARLY_STOP_MIN_ROWS and smaller_class >= _EARLY_STOP_MIN_CLASS
        ),
        random_state=seed,
    )
    model.fit(features(train, codes).to_numpy(), made)

    def predict(rows: pd.DataFrame) -> np.ndarray:
        return model.predict_proba(features(rows, codes).to_numpy())[:, 1]

    return predict


def _zone_key(shots: pd.DataFrame) -> pd.Series:
    return (
        shots["zone_basic"].astype(str)
        + "|"
        + shots["zone_area"].astype(str)
        + "|"
        + shots["zone_range"].astype(str)
    )


def fit_zone_baseline(train: pd.DataFrame) -> Predictor:
    """The old method: the make rate of the zone. An unknown zone gets the overall rate."""
    made = train["made"].astype(float)
    rates = made.groupby(_zone_key(train)).mean().to_dict()
    overall = float(made.mean())

    def predict(rows: pd.DataFrame) -> np.ndarray:
        p = _zone_key(rows).map(rates).fillna(overall).to_numpy(dtype=float)
        return np.clip(p, _MIN_RATE, 1 - _MIN_RATE)

    return predict


def oof_predict(
    shots: pd.DataFrame,
    *,
    folds: int,
    fit: Callable[[pd.DataFrame], Predictor],
    step: str | None = "league",
) -> np.ndarray:
    """Give each shot a probability from a fit that saw no shot of its game.

    Each fold sends one progress event for `step`. None sends nothing.
    """
    groups = shots["game_id"].to_numpy()
    games = len(np.unique(groups))
    if games < 2:
        raise ShotDnaError("the league model needs at least 2 games")

    p = np.empty(len(shots))
    splits = min(folds, games)
    for done, (train, test) in enumerate(
        GroupKFold(n_splits=splits).split(shots, groups=groups), start=1
    ):
        p[test] = fit(shots.iloc[train])(shots.iloc[test])
        if step is not None:
            progress.emit(progress.Event("progress", step, done=done, total=splits))
    return p


def league_metrics(
    made: np.ndarray, p_model: np.ndarray, p_base: np.ndarray, zone_group: pd.Series
) -> pd.DataFrame:
    """Log loss and Brier score of the model and the baseline, overall and by zone group."""
    made = np.asarray(made, dtype=int)
    p_model, p_base = np.asarray(p_model), np.asarray(p_base)
    zones = zone_group.to_numpy()
    masks = {"all": np.ones(len(made), dtype=bool)}
    masks.update({str(zone): zones == zone for zone in sorted(set(zones))})

    rows = []
    for subgroup, mask in masks.items():
        y = made[mask]
        for name, p in (("model", p_model[mask]), ("baseline", p_base[mask])):
            rows.append((f"log_loss_{name}", subgroup, float(log_loss(y, p, labels=[0, 1]))))
            rows.append((f"brier_{name}", subgroup, float(brier_score_loss(y, p, labels=[0, 1]))))
    return pd.DataFrame(rows, columns=["metric", "subgroup", "value"])


def calibration(made: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Predicted and observed make rate in each probability bin that has shots."""
    made = np.asarray(made, dtype=float)
    p = np.asarray(p, dtype=float)
    index = np.minimum(np.floor(p * bins).astype(int), bins - 1)

    rows = []
    for b in np.unique(index):
        mask = index == b
        subgroup = f"{b / bins:.1f}-{(b + 1) / bins:.1f}"
        rows.append(("predicted", subgroup, float(p[mask].mean())))
        rows.append(("observed", subgroup, float(made[mask].mean())))
        rows.append(("shots", subgroup, float(mask.sum())))
    return pd.DataFrame(rows, columns=["metric", "subgroup", "value"])

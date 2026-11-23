"""Synthetic shots with the columns of core.fct_shot and a known truth."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit


@dataclass(frozen=True)
class Region:
    center: tuple[float, float]
    sd: float
    logit: float
    action: str
    zone_basic: str
    zone_area: str
    zone_range: str
    value: int


REGIONS = {
    "rim": Region(
        (0.0, 0.5),
        1.5,
        0.3,
        "Driving Layup Shot",
        "Restricted Area",
        "Center(C)",
        "Less Than 8 ft.",
        2,
    ),
    "corner3": Region(
        (-22.0, 1.0),
        1.0,
        -0.5,
        "Jump Shot",
        "Left Corner 3",
        "Left Side(L)",
        "24+ ft.",
        3,
    ),
    "top3": Region(
        (0.0, 25.5),
        2.0,
        -0.6,
        "Jump Shot",
        "Above the Break 3",
        "Center(C)",
        "24+ ft.",
        3,
    ),
}


@dataclass(frozen=True)
class SynthPlayer:
    player_id: int
    shots: int
    diet: dict[str, float]
    effect: float = 0.0
    teams: tuple[int, ...] = (100,)


def make_shots(
    players: list[SynthPlayer], *, season: str = "2024-25", games: int = 40, seed: int = 0
) -> pd.DataFrame:
    """Return shots for the players. The result depends only on the arguments."""
    rng = np.random.default_rng(seed)
    start_year = int(season[:4])
    frames = []
    for player in players:
        names = list(player.diet)
        shares = np.array([player.diet[name] for name in names], dtype=float)
        picks = rng.choice(len(names), size=player.shots, p=shares / shares.sum())
        regions = [REGIONS[names[i]] for i in picks]
        game_numbers = rng.integers(0, games, size=player.shots)
        centers = np.array([r.center for r in regions]).reshape(-1, 2)
        sds = np.array([r.sd for r in regions])
        logits = np.array([r.logit for r in regions]) + player.effect
        frames.append(
            pd.DataFrame(
                {
                    "game_number": game_numbers,
                    "player_id": player.player_id,
                    "team_id": [player.teams[n % len(player.teams)] for n in game_numbers],
                    "period": rng.integers(1, 5, size=player.shots),
                    "seconds_remaining": rng.integers(0, 720, size=player.shots),
                    "action_type": [r.action for r in regions],
                    "shot_value": [r.value for r in regions],
                    "zone_basic": [r.zone_basic for r in regions],
                    "zone_area": [r.zone_area for r in regions],
                    "zone_range": [r.zone_range for r in regions],
                    "loc_x_ft": np.clip(rng.normal(centers[:, 0], sds), -25.0, 25.0),
                    "loc_y_ft": np.clip(rng.normal(centers[:, 1], sds), -5.2, 41.7),
                    "made": rng.random(player.shots) < expit(logits),
                }
            )
        )

    shots = pd.concat(frames, ignore_index=True)
    shots = shots.sort_values(["game_number", "player_id"], kind="stable").reset_index(drop=True)
    shots["season"] = season
    shots["game_id"] = [f"002{start_year % 100:02d}{n:05d}" for n in shots["game_number"]]
    shots["game_event_id"] = shots.groupby("game_number").cumcount().astype("int32") + 1
    shots["shot_id"] = shots["game_id"] + "-" + shots["game_event_id"].astype(str)
    shots["game_date"] = pd.Timestamp(start_year, 11, 1) + pd.to_timedelta(
        shots["game_number"], unit="D"
    )
    shots["shot_distance_ft"] = np.hypot(shots["loc_x_ft"], shots["loc_y_ft"]).astype("int32")
    shots["period"] = shots["period"].astype("int32")
    shots["seconds_remaining"] = shots["seconds_remaining"].astype("int32")
    shots["shot_value"] = shots["shot_value"].astype("int32")
    return shots[
        [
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
    ]

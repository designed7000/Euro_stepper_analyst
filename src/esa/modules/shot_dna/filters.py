"""The table for live filters: sums by player, game, hex cell, shot family, and period."""

import numpy as np
import pandas as pd

from esa.modules.shot_dna.court import hex_index, shot_family

_KEYS = ["season", "player_id", "game_id", "game_date", "hex_q", "hex_r", "family", "period"]


def shot_cells(shots: pd.DataFrame, *, hex_radius_ft: float) -> pd.DataFrame:
    """Sum the shots into hex cells. The result has no exact shot coordinates."""
    hex_q, hex_r = hex_index(
        shots["loc_x_ft"].to_numpy(), shots["loc_y_ft"].to_numpy(), hex_radius_ft
    )
    frame = pd.DataFrame(
        {
            "season": shots["season"].to_numpy(),
            "player_id": shots["player_id"].to_numpy(),
            "game_id": shots["game_id"].to_numpy(),
            "game_date": shots["game_date"].to_numpy(),
            "hex_q": hex_q,
            "hex_r": hex_r,
            "family": shot_family(shots["action_type"]).to_numpy(),
            "period": np.minimum(shots["period"].to_numpy(), 5),
            "made": shots["made"].to_numpy(dtype=int),
            "p": shots["p"].to_numpy(dtype=float),
        }
    )
    groups = frame.groupby(_KEYS, sort=True)
    result = groups.size().rename("attempts").to_frame()
    result["makes"] = groups["made"].sum()
    result["expected_makes"] = groups["p"].sum(min_count=1)
    return result.reset_index()

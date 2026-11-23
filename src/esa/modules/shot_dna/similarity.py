"""Player similarity: a court-aware distance between diets, and a making distance."""

import numpy as np
import ot
import pandas as pd
from sklearn.neighbors import NearestNeighbors

_COLUMNS = [
    "season",
    "player_id",
    "rank",
    "other_season",
    "other_player_id",
    "diet_distance",
    "making_distance",
]


def ground_cost(H: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """The Wasserstein-1 distance in feet between each pair of basis maps."""
    k = len(H)
    cost = np.zeros((k, k))
    for a in range(k):
        for b in range(a + 1, k):
            mask = H[a] + H[b] > 1e-12
            cells = centers[mask]
            mass_a = H[a, mask] / H[a, mask].sum()
            mass_b = H[b, mask] / H[b, mask].sum()
            distance = ot.dist(cells, cells, metric="euclidean")
            cost[a, b] = cost[b, a] = float(
                ot.emd2(mass_a, mass_b, distance, numItermax=10_000_000)
            )
    return cost


def diet_distance(wa: np.ndarray, wb: np.ndarray, cost: np.ndarray) -> float:
    """The Wasserstein distance between two diets, with the bases as the locations."""
    return float(ot.emd2(wa / wa.sum(), wb / wb.sum(), cost))


def making_distance(
    ma: np.ndarray, sa: np.ndarray, mb: np.ndarray, sb: np.ndarray, wa: np.ndarray, wb: np.ndarray
) -> float:
    """The distance between posterior means, scaled by uncertainty and weighted by diet."""
    omega = (wa + wb) / 2
    return float(np.sqrt(np.sum(omega * (ma - mb) ** 2 / (sa**2 + sb**2))))


def _effect_arrays(
    frame: pd.DataFrame, effects: pd.DataFrame, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Means and sds of bases 1 to K, on the rows of frame. NaN if a row has no effects."""
    keys = pd.MultiIndex.from_frame(frame[["season", "player_id"]])
    by_basis = effects[effects["basis_k"].between(1, k)]
    if by_basis.empty:
        empty = np.full((len(frame), k), np.nan)
        return empty, empty.copy()

    def table(column: str) -> np.ndarray:
        wide = by_basis.pivot(index=["season", "player_id"], columns="basis_k", values=column)
        return wide.reindex(index=keys, columns=range(1, k + 1)).to_numpy(dtype=float)

    return table("effect_mean"), table("effect_sd")


def nearest(
    dna: pd.DataFrame, effects: pd.DataFrame, cost: np.ndarray, *, n: int, candidates: int
) -> pd.DataFrame:
    """The n nearest player-seasons of other players, by diet distance."""
    k = len(cost)
    frame = dna.sort_values(["season", "player_id"]).reset_index(drop=True)
    if len(frame) < 2:
        return pd.DataFrame(
            {
                "season": pd.Series(dtype="object"),
                "player_id": pd.Series(dtype="int64"),
                "rank": pd.Series(dtype="int32"),
                "other_season": pd.Series(dtype="object"),
                "other_player_id": pd.Series(dtype="int64"),
                "diet_distance": pd.Series(dtype="float64"),
                "making_distance": pd.Series(dtype="float64"),
            }
        )[_COLUMNS]

    W = frame[[f"w_{i + 1}" for i in range(k)]].to_numpy(dtype=float)
    seasons = frame["season"].to_numpy()
    players = frame["player_id"].to_numpy()
    means, sds = _effect_arrays(frame, effects, k)
    has_effects = np.isfinite(means).all(axis=1) & np.isfinite(sds).all(axis=1)

    # One player has at most one row in each season, so this leaves enough other players.
    n_neighbors = min(candidates + frame["season"].nunique(), len(frame))
    finder = NearestNeighbors(n_neighbors=n_neighbors, metric="manhattan").fit(W)
    _, neighbors = finder.kneighbors(W)

    rows = []
    for i, found in enumerate(neighbors):
        others = found[players[found] != players[i]]
        ranked = sorted(
            (diet_distance(W[i], W[j], cost), str(seasons[j]), int(players[j]), int(j))
            for j in others
        )
        for rank, (distance, other_season, other_player, j) in enumerate(ranked[:n], start=1):
            making = float("nan")
            if has_effects[i] and has_effects[j]:
                making = making_distance(means[i], sds[i], means[j], sds[j], W[i], W[j])
            rows.append(
                (seasons[i], int(players[i]), rank, other_season, other_player, distance, making)
            )
    return pd.DataFrame(rows, columns=_COLUMNS)

"""Shot diet: fixed NMF basis maps of the court, and the weights of each player on them."""

import contextlib
import multiprocessing
import signal
import warnings
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import NMF, non_negative_factorization
from sklearn.exceptions import ConvergenceWarning

from esa import progress
from esa.modules.shot_dna.config import ShotDnaConfig, ShotDnaError
from esa.modules.shot_dna.court import cell_index, grid_shape, in_half_court

PLAYER_SEASON = ("season", "player_id")


def _cell_counts(
    shots: pd.DataFrame, *, cell_ft: float, by: Sequence[str]
) -> tuple[pd.DataFrame, np.ndarray]:
    """Count the half-court shots of each group in each cell."""
    rows, columns = grid_shape(cell_ft)
    cells = rows * columns
    half = shots[in_half_court(shots["loc_y_ft"].to_numpy())]
    if half.empty:
        return pd.DataFrame(columns=[*by, "shots"]), np.zeros((0, cells))

    groups = half.groupby(list(by), sort=True)
    codes = groups.ngroup().to_numpy()
    index = groups.size().reset_index(name="shots")
    cell = cell_index(half["loc_x_ft"].to_numpy(), half["loc_y_ft"].to_numpy(), cell_ft)
    counts = np.bincount(codes * cells + cell, minlength=len(index) * cells)
    return index, counts.reshape(len(index), cells).astype(float)


def densities(
    shots: pd.DataFrame,
    *,
    cell_ft: float,
    sigma_ft: float,
    by: Sequence[str] = PLAYER_SEASON,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return the groups and a smoothed shot map for each. Each row of the map sums to 1."""
    index, counts = _cell_counts(shots, cell_ft=cell_ft, by=by)
    if index.empty:
        return index, counts
    rows, columns = grid_shape(cell_ft)
    grid = counts.reshape(len(index), rows, columns)
    sigma = sigma_ft / cell_ft
    smooth = gaussian_filter(grid, sigma=(0, sigma, sigma), mode="constant")
    X = smooth.reshape(len(index), rows * columns)
    return index, X / X.sum(axis=1, keepdims=True)


def _fit_one(X: np.ndarray, k: int, *, seed: int, max_iter: int) -> tuple[np.ndarray, float]:
    model = NMF(
        n_components=k,
        beta_loss="kullback-leibler",
        solver="mu",
        init="random",
        random_state=seed,
        max_iter=max_iter,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        W = model.fit_transform(X)
    scale = model.components_.sum(axis=1)
    scale[scale == 0] = 1.0
    H = model.components_ / scale[:, None]
    order = np.argsort(-(W * scale).mean(axis=0), kind="stable")
    return H[order], float(model.reconstruction_err_)


def _fit_seed(X: np.ndarray, k: int, seed: int, max_iter: int) -> tuple[np.ndarray, float]:
    return _fit_one(X, k, seed=seed, max_iter=max_iter)


def _ignore_interrupt() -> None:
    """A worker leaves Ctrl-C to the parent, which then stops all workers."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _one_thread() -> contextlib.AbstractContextManager:
    """One BLAS thread in each worker, so that the workers share the cores."""
    try:
        from threadpoolctl import threadpool_limits  # a dependency of scikit-learn
    except ImportError:
        return contextlib.nullcontext()
    return threadpool_limits(1)


def _call_with_one_thread(function: Callable, args: tuple):
    with _one_thread():
        return function(*args)


def _in_workers(
    function: Callable,
    tasks: list[tuple],
    *,
    workers: int,
    on_done: Callable[[int, int], None] | None = None,
) -> list:
    """Run function(*task) for each task. Return the results in the sequence of the tasks.

    With 1 worker the tasks run in this process. `on_done(task, done)` gets the
    position of each finished task and the number of finished tasks.
    """
    if workers <= 1 or len(tasks) <= 1:
        results = []
        for position, task in enumerate(tasks):
            results.append(function(*task))
            if on_done is not None:
                on_done(position, results[-1])
        return results

    pool = ProcessPoolExecutor(
        max_workers=min(workers, len(tasks)),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_ignore_interrupt,
    )
    try:
        futures = [pool.submit(_call_with_one_thread, function, task) for task in tasks]
        positions = {future: position for position, future in enumerate(futures)}
        for future in as_completed(futures):
            result = future.result()
            if on_done is not None:
                on_done(positions[future], result)
        results = [future.result() for future in futures]
    except BaseException:  # also Ctrl-C: do not wait for the running fits
        for process in list((pool._processes or {}).values()):
            process.terminate()
        pool.shutdown(cancel_futures=True)
        raise
    pool.shutdown()
    return results


def fit_bases(
    X: np.ndarray, k: int, *, seeds: int, max_iter: int, base_seed: int, workers: int = 1
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Fit k bases from each seed. Return the best bases and the bases of each seed."""
    fits = _in_workers(
        _fit_seed, [(X, k, base_seed + s, max_iter) for s in range(seeds)], workers=workers
    )
    best = min(range(seeds), key=lambda s: fits[s][1])
    return fits[best][0], [H for H, _ in fits]


def weights(X: np.ndarray, H: np.ndarray, *, max_iter: int) -> np.ndarray:
    """Fit the weights on fixed bases with the KL loss. Each row sums to 1."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        W, _, _ = non_negative_factorization(
            X,
            H=H,
            n_components=len(H),
            update_H=False,
            beta_loss="kullback-leibler",
            solver="mu",
            max_iter=max_iter,
        )
    total = W.sum(axis=1, keepdims=True)
    total[total == 0] = 1.0
    return W / total


def _cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    return a @ b.T


def align_bases(reference: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Return H with its rows in the sequence that matches the reference."""
    row, column = linear_sum_assignment(_cosine(reference, H), maximize=True)
    return H[column[np.argsort(row)]]


def stability(Hs: list[np.ndarray]) -> float:
    """Mean cosine similarity of the bases of each seed to the bases of the first seed."""
    if len(Hs) < 2:
        return 1.0
    scores = []
    for H in Hs[1:]:
        similarity = _cosine(Hs[0], H)
        row, column = linear_sum_assignment(similarity, maximize=True)
        scores.append(float(similarity[row, column].mean()))
    return float(np.mean(scores))


def heldout_loglik(H: np.ndarray, X_a: np.ndarray, counts_b: np.ndarray, *, max_iter: int) -> float:
    """Mean log-likelihood of the shots of half B, with weights from half A."""
    W = weights(X_a, H, max_iter=max_iter)
    p = W @ H
    p = p / p.sum(axis=1, keepdims=True)
    p = 0.99 * p + 0.01 / H.shape[1]
    return float((counts_b * np.log(p)).sum() / counts_b.sum())


def split_by_game(
    shots: pd.DataFrame, by: Sequence[str] = PLAYER_SEASON
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the shots of each group by game: even-ranked games in A, odd-ranked in B."""
    keys = [*by, "game_date", "game_id"]
    games = shots[keys].drop_duplicates().sort_values(keys)
    games = games.assign(_half=games.groupby(list(by), sort=False).cumcount().to_numpy() % 2)
    merged = shots.merge(games, on=keys, how="left")
    columns = list(shots.columns)
    return merged.loc[merged["_half"] == 0, columns], merged.loc[merged["_half"] == 1, columns]


def qualified_half_court(shots: pd.DataFrame, config: ShotDnaConfig) -> pd.DataFrame:
    size = shots.groupby(list(PLAYER_SEASON))["game_id"].transform("size")
    return shots[(size >= config.min_shots) & in_half_court(shots["loc_y_ft"].to_numpy())]


def _common_rows(a: pd.DataFrame, b: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Row positions of the groups that are in both index frames."""
    keys = list(PLAYER_SEASON)
    left = a[keys].assign(_a=np.arange(len(a)))
    right = b[keys].assign(_b=np.arange(len(b)))
    pairs = left.merge(right, on=keys)
    return pairs["_a"].to_numpy(), pairs["_b"].to_numpy()


@dataclass
class Selection:
    k: int
    sigma_ft: float
    grid: pd.DataFrame


def _report_point(row: dict, *, done: int, total: int) -> None:
    point = f"k={row['k']} sigma={row['sigma_ft']}"
    progress.emit(progress.Event("progress", "maps.select", done=done, total=total, text=point))
    for name in ("heldout_ll", "stability"):
        progress.metric("maps.select", name, row[name], text=point)


def _grid_point(
    X_a: np.ndarray, X_held: np.ndarray, counts_held: np.ndarray, k: int, config: ShotDnaConfig
) -> tuple[float, float]:
    """Held-out log-likelihood and stability of one (k, smoothing) pair."""
    H, Hs = fit_bases(
        X_a, k, seeds=config.nmf_seeds, max_iter=config.nmf_max_iter, base_seed=config.seed
    )
    return heldout_loglik(H, X_held, counts_held, max_iter=config.nmf_max_iter), stability(Hs)


def select_config(shots: pd.DataFrame, config: ShotDnaConfig, *, workers: int = 1) -> Selection:
    """Select K and the smoothing width by held-out log-likelihood and stability."""
    fit = qualified_half_court(shots, config)
    if fit.empty:
        raise ShotDnaError("no qualified player-season to fit the bases")
    half_a, half_b = split_by_game(fit)
    index_b, counts_b = _cell_counts(half_b, cell_ft=config.cell_ft, by=PLAYER_SEASON)

    points, tasks = [], []
    for sigma in config.sigmas_ft:
        index_a, X_a = densities(half_a, cell_ft=config.cell_ft, sigma_ft=sigma)
        row_a, row_b = _common_rows(index_a, index_b)
        X_held, counts_held = X_a[row_a], counts_b[row_b]
        for k in config.ks:
            points.append({"k": k, "sigma_ft": sigma})
            tasks.append((X_a, X_held, counts_held, k, config))

    done = []

    def finished(position: int, scores: tuple[float, float]) -> None:
        points[position]["heldout_ll"], points[position]["stability"] = scores
        done.append(position)
        _report_point(points[position], done=len(done), total=len(points))

    _in_workers(_grid_point, tasks, workers=workers, on_done=finished)
    grid = pd.DataFrame(points, columns=["k", "sigma_ft", "heldout_ll", "stability"])

    stable = grid[grid["stability"] >= config.stability_min]
    if stable.empty:
        raise ShotDnaError("no stable basis set")
    near_best = stable[stable["heldout_ll"] >= stable["heldout_ll"].max() - config.ll_tolerance]
    smallest = near_best[near_best["k"] == near_best["k"].min()]
    chosen = smallest["heldout_ll"].idxmax()
    grid["selected"] = grid.index == chosen
    return Selection(int(grid.at[chosen, "k"]), float(grid.at[chosen, "sigma_ft"]), grid)


def cell_owner(H: np.ndarray, mean_weight: np.ndarray) -> np.ndarray:
    """The basis (from 1) with the largest league share in each cell."""
    return np.argmax(mean_weight[:, None] * H, axis=0) + 1


def basis_labels(shots_with_basis: pd.DataFrame) -> pd.DataFrame:
    """Name each basis by the most frequent zone of its shots. Labels are unique."""
    frame = shots_with_basis.assign(
        label=shots_with_basis["zone_basic"] + " · " + shots_with_basis["zone_area"]
    )
    counts = frame.groupby(["basis_k", "label"]).size().reset_index(name="n")
    counts = counts.sort_values(["basis_k", "n", "label"], ascending=[True, False, True])
    top = counts.drop_duplicates("basis_k").reset_index(drop=True)

    seen: dict[str, int] = {}
    labels = []
    for label in top["label"]:
        seen[label] = seen.get(label, 0) + 1
        labels.append(label if seen[label] == 1 else f"{label} ({seen[label]})")

    share = frame.groupby("basis_k").size() / len(frame)
    return pd.DataFrame(
        {
            "basis_k": top["basis_k"],
            "label": labels,
            "league_share": top["basis_k"].map(share),
        }
    )


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _spearman_brown(r: float) -> float:
    return float("nan") if np.isnan(r) or r <= -1 else 2 * r / (1 + r)


def split_half_reliability(
    shots: pd.DataFrame, H: np.ndarray, *, sigma_ft: float, config: ShotDnaConfig
) -> pd.DataFrame:
    """Reliability of the weights of qualified player-seasons between two halves of games."""
    n_bases = len(H)
    scores = np.full(n_bases, np.nan)
    n_players = 0

    fit = qualified_half_court(shots, config)
    if not fit.empty:
        half_a, half_b = split_by_game(fit)
        index_a, X_a = densities(half_a, cell_ft=config.cell_ft, sigma_ft=sigma_ft)
        index_b, X_b = densities(half_b, cell_ft=config.cell_ft, sigma_ft=sigma_ft)
        row_a, row_b = _common_rows(index_a, index_b)
        n_players = len(row_a)
        if n_players:
            W_a = weights(X_a[row_a], H, max_iter=config.nmf_max_iter)
            W_b = weights(X_b[row_b], H, max_iter=config.nmf_max_iter)
            scores = np.array(
                [_spearman_brown(pearson(W_a[:, k], W_b[:, k])) for k in range(n_bases)]
            )

    mean = float(np.nanmean(scores)) if np.isfinite(scores).any() else float("nan")
    rows = [("r_spearman_brown", f"basis {k + 1}", scores[k]) for k in range(n_bases)]
    rows.append(("r_spearman_brown", "mean", mean))
    rows.append(("n_players", "all", float(n_players)))
    return pd.DataFrame(rows, columns=["metric", "subgroup", "value"])

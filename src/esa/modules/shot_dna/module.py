"""The Shot DNA module: its manifest and its three steps."""

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from esa import progress
from esa.modules.context import Context
from esa.modules.contract import VALIDATION_TABLE, Column, Manifest, OutputTable
from esa.modules.shot_dna.config import (
    ShotDnaConfig,
    ShotDnaError,
    module_version,
    required_shots,
)
from esa.modules.shot_dna.court import cell_centers, cell_index, in_half_court, zone_group
from esa.modules.shot_dna.diet import (
    align_bases,
    basis_labels,
    cell_owner,
    densities,
    fit_bases,
    pearson,
    qualified_half_court,
    select_config,
    split_by_game,
    split_half_reliability,
    weights,
)
from esa.modules.shot_dna.filters import shot_cells
from esa.modules.shot_dna.league import (
    calibration,
    fit_boosting,
    fit_zone_baseline,
    league_metrics,
    oof_predict,
)
from esa.modules.shot_dna.making import (
    Posterior,
    aggregate,
    broken_limits,
    check_diagnostics,
    coverage,
    fit_effects,
    summarize,
)
from esa.modules.shot_dna.similarity import ground_cost, nearest

_SHOTS = "core.fct_shot"
_BY_SEASON = ("player_season", "player_dna", "player_making", "shot_cells")
_DIET_COLUMNS = ["season", "player_id", "game_id", "game_date", "loc_x_ft", "loc_y_ft"]
_SHOT_COLUMNS = [
    *_DIET_COLUMNS,
    "team_id",
    "period",
    "action_type",
    "shot_value",
    "zone_basic",
    "zone_area",
    "zone_range",
    "made",
]
_METRICS = ["metric", "subgroup", "value"]


def _columns(dtype: str, *names: str, nullable: bool = False) -> tuple[Column, ...]:
    return tuple(Column(name, dtype, nullable) for name in names)


def manifest_for(config: ShotDnaConfig) -> Manifest:
    outputs = (
        OutputTable(
            "player_season",
            (
                *_columns("VARCHAR", "season"),
                *_columns("BIGINT", "player_id"),
                *_columns("INTEGER", "shots", "half_court_shots", "games"),
                *_columns("BIGINT", "main_team_id"),
                *_columns("BOOLEAN", "qualified", "similar_qualified"),
            ),
            key=("season", "player_id"),
            by_season=True,
        ),
        OutputTable(
            "player_dna",
            (
                *_columns("VARCHAR", "season"),
                *_columns("BIGINT", "player_id"),
                *_columns("INTEGER", "basis_k"),
                *_columns("DOUBLE", "weight"),
            ),
            key=("season", "player_id", "basis_k"),
            by_season=True,
        ),
        OutputTable(
            "player_making",
            (
                *_columns("VARCHAR", "season"),
                *_columns("BIGINT", "player_id"),
                *_columns("INTEGER", "basis_k", "attempts"),
                *_columns("DOUBLE", "effect_mean", "effect_sd"),
                *_columns(
                    "DOUBLE",
                    "pae_per100_mean",
                    "pae_per100_lo",
                    "pae_per100_hi",
                    "raw_pae_per100",
                    nullable=True,
                ),
            ),
            key=("season", "player_id", "basis_k"),
            by_season=True,
        ),
        OutputTable(
            "shot_cells",
            (
                *_columns("VARCHAR", "season"),
                *_columns("BIGINT", "player_id"),
                *_columns("VARCHAR", "game_id"),
                *_columns("DATE", "game_date"),
                *_columns("INTEGER", "hex_q", "hex_r"),
                *_columns("VARCHAR", "family"),
                *_columns("INTEGER", "period", "attempts", "makes"),
                *_columns("DOUBLE", "expected_makes", nullable=True),
            ),
            key=("season", "player_id", "game_id", "hex_q", "hex_r", "family", "period"),
            by_season=True,
        ),
        OutputTable(
            "similar",
            (
                *_columns("VARCHAR", "season"),
                *_columns("BIGINT", "player_id"),
                *_columns("INTEGER", "rank"),
                *_columns("VARCHAR", "other_season"),
                *_columns("BIGINT", "other_player_id"),
                *_columns("DOUBLE", "diet_distance"),
                *_columns("DOUBLE", "making_distance", nullable=True),
            ),
            key=("season", "player_id", "rank"),
            by_season=False,
        ),
        OutputTable(
            "basis_fit",
            (
                *_columns("INTEGER", "k"),
                *_columns("DOUBLE", "sigma_ft", "cell_ft"),
                *_columns("VARCHAR", "fit_seasons"),
                *_columns("INTEGER", "player_seasons"),
            ),
            key=("k",),
            by_season=False,
        ),
        OutputTable(
            "basis",
            (*_columns("INTEGER", "basis_k", "cell_id"), *_columns("DOUBLE", "density")),
            key=("basis_k", "cell_id"),
            by_season=False,
        ),
        OutputTable(
            "basis_info",
            (
                *_columns("INTEGER", "basis_k"),
                *_columns("VARCHAR", "label"),
                *_columns("DOUBLE", "league_share"),
            ),
            key=("basis_k",),
            by_season=False,
        ),
        OutputTable(
            "cell",
            (
                *_columns("INTEGER", "cell_id"),
                *_columns("DOUBLE", "x_ft", "y_ft"),
                *_columns("INTEGER", "owner_k"),
            ),
            key=("cell_id",),
            by_season=False,
        ),
        OutputTable(
            "basis_distance",
            (*_columns("INTEGER", "basis_k", "other_k"), *_columns("DOUBLE", "w1_ft")),
            key=("basis_k", "other_k"),
            by_season=False,
        ),
        VALIDATION_TABLE,
    )
    return Manifest("shot_dna", module_version(config), (_SHOTS,), outputs)


@dataclass
class _Stored:
    """The fixed bases that prepare wrote."""

    H: np.ndarray
    k: int
    sigma_ft: float
    owner: np.ndarray
    fit_seasons: tuple[str, ...]


def _validation(step: str, season: str, check: str, metrics: pd.DataFrame) -> pd.DataFrame:
    frame = metrics.assign(step=step, season=season, check_name=check)
    return frame[list(VALIDATION_TABLE.column_names)]


def _metrics(*rows: tuple[str, str, float]) -> pd.DataFrame:
    return pd.DataFrame(list(rows), columns=_METRICS).astype({"value": "float64"})


def _player_seasons(
    shots: pd.DataFrame, season: str, *, is_current: bool, config: ShotDnaConfig
) -> pd.DataFrame:
    games_played = shots["game_id"].nunique()
    minimum = required_shots(
        games_played, floor=config.min_shots_floor, is_current=is_current, config=config
    )
    similar_minimum = required_shots(
        games_played, floor=config.similar_min_shots_floor, is_current=is_current, config=config
    )
    frame = shots.assign(_half=in_half_court(shots["loc_y_ft"].to_numpy()))
    summary = (
        frame.groupby("player_id", sort=True)
        .agg(
            shots=("game_id", "size"),
            half_court_shots=("_half", "sum"),
            games=("game_id", "nunique"),
        )
        .reset_index()
    )
    teams = (
        frame.groupby(["player_id", "team_id"])
        .size()
        .reset_index(name="n")
        .sort_values(["player_id", "n", "team_id"], ascending=[True, False, True])
        .drop_duplicates("player_id")
        .rename(columns={"team_id": "main_team_id"})[["player_id", "main_team_id"]]
    )
    result = summary.merge(teams, on="player_id")
    result["season"] = season
    result["qualified"] = result["shots"] >= minimum
    result["similar_qualified"] = result["shots"] >= similar_minimum
    return result


class ShotDna:
    """Where a player shoots, how well, and which players are similar."""

    def __init__(
        self, config: ShotDnaConfig | None = None, *, workers: int = 1, strict: bool = True
    ) -> None:
        self.config = config or ShotDnaConfig()
        self.workers = workers  # not in the config: it must not change the module version
        self.strict = strict
        self.manifest = manifest_for(self.config)

    def prepare(self, ctx: Context) -> None:
        """Select and fit the fixed bases on the complete seasons."""
        cfg = self.config
        seasons = ctx.complete_seasons
        if not seasons:
            raise ShotDnaError("no complete season to fit the bases")
        columns = [*_DIET_COLUMNS, "zone_basic", "zone_area"]
        shots = ctx.read(_SHOTS, seasons=seasons, columns=columns)

        with progress.step("maps.select"):
            selection = select_config(shots, cfg, workers=self.workers)
        point = f"k={selection.k} sigma={selection.sigma_ft}"
        progress.metric("maps.select", "chosen_k", selection.k, text=point)
        progress.emit(progress.Event("start", "maps.fit"))
        checks = []
        for row in selection.grid.itertuples():
            subgroup = f"k={row.k} sigma={row.sigma_ft}"
            checks.append(
                _metrics(
                    ("heldout_ll", subgroup, row.heldout_ll),
                    ("stability", subgroup, row.stability),
                    ("selected", subgroup, float(row.selected)),
                )
            )
        validation = _validation("prepare", "all", "basis_selection", pd.concat(checks))

        fit = qualified_half_court(shots, cfg)
        index, X = densities(fit, cell_ft=cfg.cell_ft, sigma_ft=selection.sigma_ft)
        H, _ = fit_bases(
            X,
            selection.k,
            seeds=cfg.nmf_seeds,
            max_iter=cfg.nmf_max_iter,
            base_seed=cfg.seed,
            workers=self.workers,
        )
        owner = cell_owner(H, weights(X, H, max_iter=cfg.nmf_max_iter).mean(axis=0))
        centers = cell_centers(cfg.cell_ft)
        cells = cell_index(fit["loc_x_ft"].to_numpy(), fit["loc_y_ft"].to_numpy(), cfg.cell_ft)
        labels = basis_labels(fit.assign(basis_k=owner[cells]))
        cost = ground_cost(H, centers)

        n_bases, n_cells = H.shape
        ctx.write(
            "basis_fit",
            pd.DataFrame(
                {
                    "k": [selection.k],
                    "sigma_ft": [selection.sigma_ft],
                    "cell_ft": [cfg.cell_ft],
                    "fit_seasons": [",".join(seasons)],
                    "player_seasons": [len(index)],
                }
            ),
            scope={},
        )
        ctx.write(
            "basis",
            pd.DataFrame(
                {
                    "basis_k": np.repeat(np.arange(1, n_bases + 1), n_cells),
                    "cell_id": np.tile(np.arange(n_cells), n_bases),
                    "density": H.ravel(),
                }
            ),
            scope={},
        )
        # A basis can own no cell. It still needs a row, because the pages list each basis.
        all_bases = pd.DataFrame({"basis_k": np.arange(1, n_bases + 1)})
        info = all_bases.merge(labels, on="basis_k", how="left")
        info["label"] = info["label"].where(
            info["label"].notna(), "Basis " + info["basis_k"].astype(str)
        )
        info["league_share"] = info["league_share"].fillna(0.0)
        ctx.write("basis_info", info, scope={})
        ctx.write(
            "cell",
            pd.DataFrame(
                {
                    "cell_id": np.arange(n_cells),
                    "x_ft": centers[:, 0],
                    "y_ft": centers[:, 1],
                    "owner_k": owner,
                }
            ),
            scope={},
        )
        ctx.write(
            "basis_distance",
            pd.DataFrame(
                {
                    "basis_k": np.repeat(np.arange(1, n_bases + 1), n_bases),
                    "other_k": np.tile(np.arange(1, n_bases + 1), n_bases),
                    "w1_ft": cost.ravel(),
                }
            ),
            scope={},
        )
        ctx.write("validation", validation, scope={"step": "prepare"})
        progress.emit(progress.Event("end", "maps.fit"))

    def _stored(self, ctx: Context) -> _Stored:
        fit = ctx.read("shot_dna.basis_fit").iloc[0]
        k = int(fit["k"])
        cells = ctx.read("shot_dna.cell").sort_values("cell_id")
        basis = ctx.read("shot_dna.basis")
        H = np.zeros((k, len(cells)))
        H[basis["basis_k"].to_numpy() - 1, basis["cell_id"].to_numpy()] = basis["density"]
        return _Stored(
            H=H,
            k=k,
            sigma_ft=float(fit["sigma_ft"]),
            owner=cells["owner_k"].to_numpy(),
            fit_seasons=tuple(fit["fit_seasons"].split(",")),
        )

    def _split_half_bases(self, ctx: Context, season: str, stored: _Stored) -> np.ndarray | None:
        """Bases that did not see the season. None if no other season can fit them."""
        if season not in stored.fit_seasons:
            return stored.H
        others = [s for s in stored.fit_seasons if s != season]
        if not others:
            return None
        cfg = self.config
        fit = qualified_half_court(ctx.read(_SHOTS, seasons=others, columns=_DIET_COLUMNS), cfg)
        if fit.empty:
            return None
        _, X = densities(fit, cell_ft=cfg.cell_ft, sigma_ft=stored.sigma_ft)
        H, _ = fit_bases(
            X,
            stored.k,
            seeds=1,
            max_iter=cfg.nmf_max_iter,
            base_seed=cfg.seed,
            workers=self.workers,
        )
        return align_bases(stored.H, H)

    def _player_dna(self, shots: pd.DataFrame, season: str, stored: _Stored) -> pd.DataFrame:
        cfg = self.config
        index, X = densities(shots, cell_ft=cfg.cell_ft, sigma_ft=stored.sigma_ft)
        if index.empty:
            return pd.DataFrame(columns=["season", "player_id", "basis_k", "weight"])
        W = weights(X, stored.H, max_iter=cfg.nmf_max_iter)
        return pd.DataFrame(
            {
                "season": season,
                "player_id": np.repeat(index["player_id"].to_numpy(), stored.k),
                "basis_k": np.tile(np.arange(1, stored.k + 1), len(index)),
                "weight": W.ravel(),
            }
        )

    def _league(self, shots: pd.DataFrame, season: str) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
        cfg = self.config
        progress.emit(progress.Event("start", "league"))
        p = oof_predict(
            shots,
            folds=cfg.folds,
            fit=lambda train: fit_boosting(train, rare_min=cfg.rare_action_min, seed=cfg.seed),
        )
        p_base = oof_predict(shots, folds=cfg.folds, fit=fit_zone_baseline, step=None)
        made = shots["made"].to_numpy(dtype=int)
        scores = league_metrics(made, p, p_base, zone_group(shots["zone_basic"]))
        overall = scores[scores["subgroup"] == "all"].set_index("metric")["value"]
        progress.metric("league", "log_loss", overall["log_loss_model"])
        progress.metric("league", "log_loss_baseline", overall["log_loss_baseline"])
        progress.emit(progress.Event("end", "league"))
        checks = [
            _validation("season", season, "league_model", scores),
            _validation("season", season, "calibration", calibration(made, p)),
        ]
        return shots.assign(p=p), checks

    def _making(
        self, with_p: pd.DataFrame, season: str, stored: _Stored
    ) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
        cfg = self.config
        half = with_p[in_half_court(with_p["loc_y_ft"].to_numpy())]
        cells = cell_index(half["loc_x_ft"].to_numpy(), half["loc_y_ft"].to_numpy(), cfg.cell_ft)
        half = half.assign(basis_k=stored.owner[cells])

        progress.emit(progress.Event("start", "player_model"))
        rows = aggregate(half, bin_width=cfg.logit_bin_width)
        parallel = self.workers > 1
        post = fit_effects(rows, n_bases=stored.k, config=cfg, parallel=parallel)
        progress.metric("player_model", "max_rhat", post.max_rhat)
        progress.metric("player_model", "divergences", post.divergences)
        flags = self._judge(post)
        making = summarize(rows, post).assign(season=season)
        diagnostics = _metrics(
            ("max_rhat", "all", post.max_rhat),
            ("min_ess", "all", post.min_ess),
            ("divergences", "all", float(post.divergences)),
        )
        progress.emit(progress.Event("end", "player_model"))

        progress.emit(progress.Event("start", "coverage"))
        half_a, half_b = split_by_game(half)
        post_a = fit_effects(
            aggregate(half_a, bin_width=cfg.logit_bin_width),
            n_bases=stored.k,
            config=cfg,
            parallel=parallel,
        )
        held_out = coverage(post_a, aggregate(half_b, bin_width=cfg.logit_bin_width), seed=cfg.seed)
        by_key = held_out.set_index(["metric", "subgroup"])["value"]
        progress.metric("coverage", "coverage_90", by_key["coverage_90", "player_total"])
        progress.emit(progress.Event("end", "coverage"))
        checks = [
            _validation("season", season, "mcmc", diagnostics),
            _validation("season", season, "coverage", held_out),
        ]
        if flags:
            rows = _metrics(*((name, "all", 1.0) for name in flags))
            checks.append(_validation("season", season, "flag", rows))
        return making, checks

    def _judge(self, post: Posterior) -> list[str]:
        """Strict: raise for a broken limit. Else warn, and return the names to flag."""
        if self.strict:
            broken = check_diagnostics(post, self.config)
            if broken:
                raise ShotDnaError(broken[0])
            return []
        limits = broken_limits(post, self.config)
        for name, message in limits:
            progress.emit(progress.Event("warning", "player_model", name=name, text=message))
        return [name for name, _ in limits]

    def _split_half(self, ctx: Context, shots: pd.DataFrame, season: str, stored: _Stored):
        with progress.step("split_half"):
            H = self._split_half_bases(ctx, season, stored)
            if H is None:
                metrics = _metrics(("skipped", "no other fit season", 1.0))
            else:
                metrics = split_half_reliability(
                    shots, H, sigma_ft=stored.sigma_ft, config=self.config
                )
                mean = metrics.loc[metrics["subgroup"] == "mean", "value"]
                progress.metric("split_half", "r_mean", mean.iloc[0])
        return _validation("season", season, "split_half", metrics)

    def run_season(self, ctx: Context, season: str) -> None:
        """Write the results of one season. A failure leaves the last good run."""
        with progress.tagged(season):
            self._run_season(ctx, season)

    def _run_season(self, ctx: Context, season: str) -> None:
        cfg = self.config
        scope = {"season": season}
        validation_scope = {"step": "season", "season": season}
        shots = ctx.read(_SHOTS, seasons=[season], columns=_SHOT_COLUMNS)
        if shots.empty:
            for table in _BY_SEASON:
                ctx.write(table, ctx.empty(table), scope=scope)
            ctx.write("validation", ctx.empty("validation"), scope=validation_scope)
            return

        stored = self._stored(ctx)
        player_season = _player_seasons(
            shots, season, is_current=season == ctx.current_season, config=cfg
        )
        dna = self._player_dna(shots, season, stored)
        making = ctx.empty("player_making")

        if shots["game_id"].nunique() < 2:
            with_p = shots.assign(p=np.nan)
            skipped = _metrics(("skipped", "fewer than 2 games", 1.0))
            checks = [_validation("season", season, "league_model", skipped)]
        else:
            with_p, checks = self._league(shots, season)
            if in_half_court(shots["loc_y_ft"].to_numpy()).any():
                making, making_checks = self._making(with_p, season, stored)
                checks += making_checks
            checks.append(self._split_half(ctx, shots, season, stored))

        cells = shot_cells(with_p, hex_radius_ft=cfg.hex_radius_ft)
        ctx.write("player_season", player_season, scope=scope)
        ctx.write("player_dna", dna, scope=scope)
        ctx.write("player_making", making, scope=scope)
        ctx.write("shot_cells", cells, scope=scope)
        ctx.write("validation", pd.concat(checks, ignore_index=True), scope=validation_scope)

    def _year_to_year(
        self, seasons: tuple[str, ...], player_season: pd.DataFrame, making: pd.DataFrame
    ) -> pd.DataFrame:
        volume = player_season[player_season["shots"] >= self.config.min_shots]
        totals = making[making["basis_k"] == 0].merge(
            volume[["season", "player_id"]], on=["season", "player_id"]
        )
        frames = []
        for previous, season in itertools.pairwise(seasons):
            before = totals[totals["season"] == previous]
            after = totals[totals["season"] == season]
            if before.empty or after.empty:
                continue
            pairs = before.merge(after, on="player_id", suffixes=("_a", "_b")).dropna(
                subset=[
                    "pae_per100_mean_a",
                    "pae_per100_mean_b",
                    "raw_pae_per100_a",
                    "raw_pae_per100_b",
                ]
            )
            pooled = pearson(
                pairs["pae_per100_mean_a"].to_numpy(), pairs["pae_per100_mean_b"].to_numpy()
            )
            raw = pearson(
                pairs["raw_pae_per100_a"].to_numpy(), pairs["raw_pae_per100_b"].to_numpy()
            )
            metrics = _metrics(
                ("r_pooled", "all", pooled),
                ("r_raw", "all", raw),
                ("n_players", "all", float(len(pairs))),
            )
            frames.append(_validation("finalize", season, "year_to_year", metrics))
        return pd.concat(frames, ignore_index=True) if frames else None

    def finalize(self, ctx: Context) -> None:
        """Rank the similar player-seasons and check the making effect from year to year."""
        cfg = self.config
        progress.emit(progress.Event("start", "similar"))
        seasons = ctx.published_seasons
        player_season = ctx.read("shot_dna.player_season", seasons=seasons)
        dna = ctx.read("shot_dna.player_dna", seasons=seasons)
        making = ctx.read("shot_dna.player_making", seasons=seasons)

        distance = ctx.read("shot_dna.basis_distance")
        k = int(distance["basis_k"].max())
        cost = (
            distance.pivot(index="basis_k", columns="other_k", values="w1_ft")
            .reindex(index=range(1, k + 1), columns=range(1, k + 1))
            .to_numpy()
        )
        chosen = player_season.loc[player_season["similar_qualified"], ["season", "player_id"]]
        wide = (
            dna.merge(chosen, on=["season", "player_id"])
            .pivot(index=["season", "player_id"], columns="basis_k", values="weight")
            .reindex(columns=range(1, k + 1))
            .fillna(0.0)
        )
        wide.columns = [f"w_{basis}" for basis in wide.columns]
        result = nearest(
            wide.reset_index(),
            making[["season", "player_id", "basis_k", "effect_mean", "effect_sd"]],
            cost,
            n=cfg.similar_n,
            candidates=cfg.similar_candidates,
        )
        ctx.write("similar", result, scope={})

        checks = self._year_to_year(seasons, player_season, making)
        frame = ctx.empty("validation") if checks is None else checks
        ctx.write("validation", frame, scope={"step": "finalize"})
        progress.emit(progress.Event("end", "similar"))

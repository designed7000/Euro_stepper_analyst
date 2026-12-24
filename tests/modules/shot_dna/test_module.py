from dataclasses import replace
from datetime import date

import duckdb
import numpy as np
import pandas as pd
import pytest
from synth import REGIONS, SynthPlayer, make_shots

from esa.modules.context import Context
from esa.modules.runner import published_seasons, run_modules
from esa.modules.shot_dna.config import ShotDnaConfig, ShotDnaError
from esa.modules.shot_dna.making import Posterior
from esa.modules.shot_dna.module import ShotDna, manifest_for
from esa.progress import listening

CONFIG = ShotDnaConfig(
    sigmas_ft=(1.5,),
    ks=(2, 3),
    nmf_seeds=2,
    min_shots=100,
    folds=3,
    mcmc_warmup=100,
    mcmc_samples=100,
    mcmc_chains=1,
    max_rhat_limit=1.5,  # short test chains; the real limit is in ShotDnaConfig
    max_divergence_share=0.5,
    similar_candidates=20,
)
TODAY = date(2025, 11, 15)
TRADED, EDGE, LOW_VOLUME, EARLY = 500, 501, 502, 503
NAMES = list(REGIONS)
BY_SEASON = ("player_season", "player_dna", "player_making", "shot_cells")
TABLES = (*BY_SEASON, "similar", "basis_fit", "basis", "basis_info", "cell", "basis_distance")


def _regulars(n, seed):
    rng = np.random.default_rng(seed)
    return [
        SynthPlayer(i + 1, 300, dict(zip(NAMES, rng.dirichlet(np.ones(3)), strict=True)))
        for i in range(n)
    ]


def _all_shots():
    mixed = {name: 1.0 for name in NAMES}
    first = make_shots(_regulars(12, 1), season="2023-24", games=40, seed=1)
    second = make_shots(
        [
            *_regulars(14, 1),
            SynthPlayer(TRADED, 240, mixed, teams=(100, 100, 200)),
            SynthPlayer(EDGE, 150, mixed),
            SynthPlayer(LOW_VOLUME, 90, mixed),
        ],
        season="2024-25",
        games=40,
        seed=2,
    )
    edge_row = second.index[second["player_id"] == EDGE][0]
    second.loc[edge_row, ["loc_x_ft", "loc_y_ft"]] = [25.0, 87.8]
    current = make_shots(
        [*_regulars(10, 1), SynthPlayer(EARLY, 60, mixed)],
        season="2025-26",
        games=30,
        seed=3,
    )
    return pd.concat([first, second, current], ignore_index=True)


def _load(con, shots):
    con.execute("create schema core")
    con.register("_shots", shots)
    con.execute(
        "create table core.fct_shot as "
        "select * replace (cast(game_date as date) as game_date) from _shots"
    )
    con.unregister("_shots")


def _snapshot(con):
    frames = {}
    for table in (*TABLES, "validation"):
        frame = con.execute(f"select * from shot_dna.{table}").df()
        key = list(manifest_for(CONFIG).output(table).key)
        frames[table] = frame.sort_values(key).reset_index(drop=True)
    return frames


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    con = duckdb.connect(str(tmp_path_factory.mktemp("shot_dna") / "warehouse.duckdb"))
    _load(con, _all_shots())
    module = ShotDna(CONFIG)
    run_modules(con, [module], first_season=2023, today=TODAY)
    first = _snapshot(con)
    run_modules(con, [module], first_season=2023, today=TODAY)
    second = _snapshot(con)
    yield con, module, first, second
    con.close()


@pytest.fixture
def rolled_back(full_run):
    """A test can change the warehouse here. The changes are undone at the end."""
    con, module, *_ = full_run
    con.execute("begin transaction")
    yield con, module
    con.execute("rollback")


def _next_season_context(con, module):
    today = date(2026, 10, 5)
    return Context(
        con,
        module.manifest,
        published_seasons=published_seasons(2023, today),
        current_season="2026-27",
    )


def _count(con, table, season):
    return con.execute(
        f"select count(*) from shot_dna.{table} where season = ?", [season]
    ).fetchall()[0][0]


def _player_season(con, season, player_id):
    frame = con.execute(
        "select * from shot_dna.player_season where season = ? and player_id = ?",
        [season, player_id],
    ).df()
    assert len(frame) == 1
    return frame.iloc[0]


def test_full_run_writes_each_output(full_run):
    con, *_ = full_run
    for table in TABLES:
        assert con.execute(f"select count(*) from shot_dna.{table}").fetchall()[0][0] > 0, table
    assert con.execute("select k from shot_dna.basis_fit").fetchall()[0][0] in (2, 3)


def test_bases_are_fitted_on_complete_seasons_only(full_run):
    con, *_ = full_run
    assert con.execute("select fit_seasons from shot_dna.basis_fit").fetchall() == [
        ("2023-24,2024-25",)
    ]


def test_validation_has_each_check(full_run):
    con, *_ = full_run
    checks = {r[0] for r in con.execute("select check_name from shot_dna.validation").fetchall()}
    assert checks >= {
        "basis_selection",
        "league_model",
        "calibration",
        "mcmc",
        "coverage",
        "split_half",
        "year_to_year",
    }


def test_output_tables_have_no_shot_coordinates(full_run):
    *_, first, _ = full_run
    for table, frame in first.items():
        assert not {"loc_x_ft", "loc_y_ft"} & set(frame.columns), table


def test_second_run_gives_the_same_tables(full_run):
    *_, first, second = full_run
    for table in first:
        pd.testing.assert_frame_equal(
            first[table], second[table], check_exact=False, rtol=1e-6, obj=table
        )


def test_current_season_uses_the_growing_minimum(full_run):
    con, *_ = full_run
    row = _player_season(con, "2025-26", EARLY)
    assert row["shots"] == 60
    assert row["qualified"] and not row["similar_qualified"]


def test_complete_season_uses_the_fixed_minimum(full_run):
    con, *_ = full_run
    row = _player_season(con, "2024-25", LOW_VOLUME)
    assert row["shots"] == 90
    assert not row["qualified"] and not row["similar_qualified"]


def test_similar_lists_only_similar_qualified_player_seasons(full_run):
    con, *_ = full_run
    listed = con.execute(
        """
        select count(*) from shot_dna.similar s
        where (s.season = '2025-26' and s.player_id = ?)
           or (s.other_season = '2025-26' and s.other_player_id = ?)
        """,
        [EARLY, EARLY],
    ).fetchall()[0][0]
    assert listed == 0


def test_split_half_of_a_fit_season_uses_bases_without_it(full_run, monkeypatch):
    con, module, *_ = full_run
    seen = []
    real = __import__("esa.modules.shot_dna.module", fromlist=["fit_bases"]).fit_bases

    def spy(X, k, **kwargs):
        seen.append(X.shape[0])
        return real(X, k, **kwargs)

    monkeypatch.setattr("esa.modules.shot_dna.module.fit_bases", spy)
    ctx = Context(
        con,
        module.manifest,
        published_seasons=published_seasons(2023, TODAY),
        current_season="2025-26",
    )
    stored = module._stored(ctx)
    module._split_half_bases(ctx, "2024-25", stored)
    # 2023-24 has 12 qualified player-seasons. 2024-25 has 16, so they are not in the fit.
    assert seen == [12]


def test_split_half_of_an_unseen_season_uses_the_stored_bases(full_run, monkeypatch):
    con, module, *_ = full_run

    def fail(*args, **kwargs):
        raise AssertionError("must not refit")

    monkeypatch.setattr("esa.modules.shot_dna.module.fit_bases", fail)
    ctx = Context(
        con,
        module.manifest,
        published_seasons=published_seasons(2023, TODAY),
        current_season="2025-26",
    )
    stored = module._stored(ctx)
    assert np.array_equal(module._split_half_bases(ctx, "2025-26", stored), stored.H)


def test_traded_player_has_one_player_season(full_run):
    con, *_ = full_run
    row = _player_season(con, "2024-25", TRADED)
    assert row["shots"] == 240 and row["main_team_id"] == 100


def test_edge_shot_is_not_in_the_diet(full_run):
    con, *_ = full_run
    row = _player_season(con, "2024-25", EDGE)
    assert row["half_court_shots"] == row["shots"] - 1
    attempts = con.execute(
        """
        select attempts from shot_dna.player_making
        where season = '2024-25' and player_id = ? and basis_k = 0
        """,
        [EDGE],
    ).fetchall()[0][0]
    assert attempts == row["shots"] - 1
    in_cells = con.execute(
        "select sum(attempts) from shot_dna.shot_cells where season = '2024-25' and player_id = ?",
        [EDGE],
    ).fetchall()[0][0]
    assert in_cells == row["shots"]


def test_weights_of_each_player_season_sum_to_one(full_run):
    con, *_ = full_run
    totals = con.execute(
        "select sum(weight) from shot_dna.player_dna group by season, player_id"
    ).fetchall()
    assert np.allclose([t[0] for t in totals], 1.0)


def test_season_with_no_shots_writes_no_rows(rolled_back):
    con, module = rolled_back
    con.execute(
        """
        insert into shot_dna.player_season
        values ('2026-27', 1, 5, 5, 1, 100, false, false)
        """
    )
    module.run_season(_next_season_context(con, module), "2026-27")
    for table in BY_SEASON:
        assert _count(con, table, "2026-27") == 0, table


def test_season_with_one_game_skips_the_making_model(rolled_back):
    con, module = rolled_back
    shots = make_shots(_regulars(3, 7), season="2026-27", games=1, seed=9)
    con.register("_new", shots)
    con.execute(
        "insert into core.fct_shot "
        "select * replace (cast(game_date as date) as game_date) from _new"
    )
    con.unregister("_new")
    module.run_season(_next_season_context(con, module), "2026-27")
    assert _count(con, "player_dna", "2026-27") > 0
    assert _count(con, "player_making", "2026-27") == 0
    assert (
        con.execute(
            """
        select count(*) from shot_dna.validation
        where season = '2026-27' and check_name = 'league_model' and metric = 'skipped'
          and subgroup = 'fewer than 2 games'
        """
        ).fetchall()[0][0]
        == 1
    )
    assert (
        con.execute(
            "select count(expected_makes), count(*) from shot_dna.shot_cells where season = '2026-27'"
        ).fetchall()[0][0]
        == 0
    )
    assert _count(con, "shot_cells", "2026-27") > 0


def test_prepare_with_no_complete_season_fails(tmp_path):
    con = duckdb.connect(str(tmp_path / "warehouse.duckdb"))
    shots = make_shots(_regulars(2, 1), season="2025-26", games=2, seed=1)
    _load(con, shots)
    module = ShotDna(CONFIG)
    ctx = Context(con, module.manifest, published_seasons=("2025-26",), current_season="2025-26")
    with pytest.raises(ShotDnaError, match="complete season"):
        module.prepare(ctx)
    con.close()


def test_manifest_is_valid_and_has_the_config_version():
    from esa.modules.contract import check_manifest
    from esa.modules.shot_dna.config import module_version

    manifest = manifest_for(CONFIG)
    check_manifest(manifest)
    assert manifest.name == "shot_dna" and manifest.version == module_version(CONFIG)
    assert manifest.inputs == ("core.fct_shot",)


def test_registry_has_shot_dna():
    from esa.modules.registry import MODULES

    assert [m.manifest.name for m in MODULES] == ["shot_dna"]
    assert isinstance(MODULES[0], ShotDna)


def test_a_fit_that_did_not_converge_is_not_published(full_run, monkeypatch):
    con, module, *_ = full_run
    ctx = Context(
        con,
        module.manifest,
        published_seasons=published_seasons(2023, TODAY),
        current_season="2025-26",
    )
    stored = module._stored(ctx)
    shots = ctx.read("core.fct_shot", seasons=["2025-26"]).assign(p=0.5)

    def not_converged(rows, *, n_bases, config, **_):
        n = rows["player_id"].nunique()
        return Posterior(
            player_ids=np.sort(rows["player_id"].unique()),
            mu=np.zeros((4, n_bases)),
            alpha=np.zeros((4, n)),
            effect=np.zeros((4, n, n_bases)),
            max_rhat=2.0,
            min_ess=2.0,
            divergences=0,
        )

    monkeypatch.setattr("esa.modules.shot_dna.module.fit_effects", not_converged)
    with pytest.raises(ShotDnaError, match="r_hat"):
        module._making(shots, "2025-26", stored)


def test_season_run_emits_league_folds_and_player_model(rolled_back):
    con, module = rolled_back
    ctx = Context(
        con,
        module.manifest,
        published_seasons=published_seasons(2023, TODAY),
        current_season="2025-26",
    )
    events = []
    with listening(events.append):
        module.run_season(ctx, "2024-25")

    folds = [e for e in events if e.step == "league" and e.kind == "progress"]
    assert [(e.done, e.total) for e in folds] == [(i, CONFIG.folds) for i in (1, 2, 3)]
    assert any(e.kind == "metric" and e.name == "divergences" for e in events)
    ends = {e.step for e in events if e.kind == "end"}
    assert ends >= {"league", "player_model", "coverage", "split_half"}
    assert {e.season for e in events} == {"2024-25"}


@pytest.mark.parametrize(("workers", "parallel"), [(1, False), (4, True)])
def test_workers_choose_parallel_chains(full_run, monkeypatch, workers, parallel):
    con, stored_module, *_ = full_run
    module = ShotDna(CONFIG, workers=workers)
    ctx = Context(
        con,
        module.manifest,
        published_seasons=published_seasons(2023, TODAY),
        current_season="2025-26",
    )
    stored = stored_module._stored(ctx)
    shots = ctx.read("core.fct_shot", seasons=["2025-26"]).assign(p=0.5)
    seen = []

    class Stop(Exception):
        pass

    def spy(rows, *, n_bases, config, parallel=False):
        seen.append(parallel)
        raise Stop

    monkeypatch.setattr("esa.modules.shot_dna.module.fit_effects", spy)
    with pytest.raises(Stop):
        module._making(shots, "2025-26", stored)
    assert seen == [parallel]


STRICT_LIMIT = replace(CONFIG, max_rhat_limit=1.05)


def _run_season_with_diagnostics(full_run, monkeypatch, diagnostics, *, strict):
    con = full_run[0]
    module = ShotDna(STRICT_LIMIT, strict=strict)
    ctx = Context(
        con,
        module.manifest,
        published_seasons=published_seasons(2023, TODAY),
        current_season="2025-26",
    )
    monkeypatch.setattr(
        "esa.modules.shot_dna.making.chain_diagnostics", lambda samples: diagnostics
    )
    events = []
    with listening(events.append):
        module.run_season(ctx, "2024-25")
    return events


def _flags(con):
    return con.execute(
        """
        select metric from shot_dna.validation
        where step = 'season' and season = '2024-25' and check_name = 'flag' and value = 1.0
        """
    ).fetchall()


def test_strict_module_raises_on_bad_rhat(rolled_back, full_run, monkeypatch):
    with pytest.raises(ShotDnaError, match="r_hat"):
        _run_season_with_diagnostics(full_run, monkeypatch, (1.2, 10.0), strict=True)


def test_non_strict_module_saves_and_flags(rolled_back, full_run, monkeypatch):
    con, _ = rolled_back
    con.execute("delete from shot_dna.player_making where season = '2024-25'")
    events = _run_season_with_diagnostics(full_run, monkeypatch, (1.2, 10.0), strict=False)
    assert _count(con, "player_making", "2024-25") > 0
    assert _flags(con) == [("max_rhat",)]
    warned = [e for e in events if e.kind == "warning"]
    assert [(e.step, e.season, e.name) for e in warned] == [("player_model", "2024-25", "max_rhat")]
    assert "r_hat 1.200" in warned[0].text


def test_non_finite_diagnostics_are_flagged_too(rolled_back, full_run, monkeypatch):
    con, _ = rolled_back
    nan = float("nan")
    events = _run_season_with_diagnostics(full_run, monkeypatch, (nan, nan), strict=False)
    assert _flags(con) == [("finite",)]
    assert [e.name for e in events if e.kind == "warning"] == ["finite"]

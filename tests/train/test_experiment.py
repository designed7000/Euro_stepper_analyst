import json
import subprocess
import sys

import duckdb
import pytest

from esa.modules.shot_dna.config import ShotDnaConfig, module_version
from esa.train.experiment import (
    STAGES,
    ExperimentError,
    approve,
    can_start,
    create,
    list_all,
    load,
    parse_overrides,
    reject,
    set_stage,
)

from .conftest import TODAY


def _new(settings, name="first", **kwargs):
    kwargs.setdefault("overrides", {})
    return create(settings, name, today=TODAY, **kwargs)


def _rows(exp, sql):
    con = duckdb.connect(str(exp.db_path), read_only=True)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def _folders(settings):
    root = settings.lake_dir / "experiments"
    return sorted(p.name for p in root.iterdir()) if root.exists() else []


def test_create_snapshots_shots_and_fingerprint(settings):
    exp = _new(settings)
    assert exp.path == settings.lake_dir / "experiments" / "first"
    assert _rows(exp, "select count(*) from core.fct_shot") == [(60,)]
    assert sorted(exp.fingerprint) == ["2023-24", "2024-25", "2025-26"]
    assert [rows for rows, _ in exp.fingerprint.values()] == [20, 20, 20]
    assert exp.stages == dict.fromkeys(STAGES, "not_run")
    assert (exp.as_of, exp.first_season, exp.test_season) == (TODAY, 2023, "2024-25")
    assert exp.module_version == module_version(ShotDnaConfig())
    assert len(exp.git_commit) >= 40

    # the same data gives the same fingerprint; a changed shot changes it
    assert _new(settings, "second").fingerprint == exp.fingerprint
    con = duckdb.connect(str(settings.duckdb_path))
    con.execute("update core.fct_shot set made = not made where season = '2024-25'")
    con.close()
    changed = _new(settings, "third").fingerprint
    assert changed["2024-25"] != exp.fingerprint["2024-25"]
    assert changed["2023-24"] == exp.fingerprint["2023-24"]


@pytest.mark.parametrize("name", ["a b", "../x", "a/b", "A", "", "-a", "a" * 41])
def test_bad_names_are_refused(settings, name):
    with pytest.raises(ExperimentError, match="name"):
        _new(settings, name)
    assert _folders(settings) == []


def test_an_existing_name_is_refused(settings):
    _new(settings)
    with pytest.raises(ExperimentError, match="exists"):
        _new(settings)
    assert load(settings, "first").name == "first"


def test_overrides_parse_types():
    assert parse_overrides(["ks=6,8", "prior_mu=0.1", "mcmc_chains=2", "seed=0"]) == {
        "ks": (6, 8),
        "prior_mu": 0.1,
        "mcmc_chains": 2,
        "seed": 0,
    }
    assert parse_overrides(["sigmas_ft=2"]) == {"sigmas_ft": (2.0,)}


@pytest.mark.parametrize(
    "pair",
    [
        "nope=1",
        "ks=6,x",
        "ks=",
        "ks=6,6",
        "ks=0",
        "mcmc_chains=0",
        "mcmc_chains=1.5",
        "folds=1",
        "nmf_seeds=0",
        "cell_ft=0",
        "prior_mu=nan",
        "target_accept=1",
        "seed=-1",
        "prior_mu",
    ],
)
def test_bad_overrides_are_refused(pair):
    with pytest.raises(ExperimentError):
        parse_overrides([pair])


def test_an_override_set_twice_is_refused():
    with pytest.raises(ExperimentError, match="twice"):
        parse_overrides(["seed=1", "seed=2"])


def test_a_test_season_that_is_not_published_is_refused(settings):
    with pytest.raises(ExperimentError, match="2019-20"):
        _new(settings, test_season="2019-20")
    assert _folders(settings) == []


def test_stage_order_is_enforced(settings):
    exp = _new(settings)
    can_start(exp, "maps")
    with pytest.raises(ExperimentError, match="maps"):
        can_start(exp, "season")
    set_stage(exp, "maps", "done")
    with pytest.raises(ExperimentError, match="done"):
        can_start(exp, "maps")
    with pytest.raises(ExperimentError, match="approve"):
        can_start(exp, "season")
    approve(exp, "maps", "looks good")
    can_start(load(settings, "first"), "season")
    for state in ("failed", "stopped"):
        set_stage(exp, "season", state)
        can_start(exp, "season")
    with pytest.raises(ExperimentError, match="stage"):
        can_start(exp, "nope")


def test_approve_needs_done_and_reject_allows_flagged(settings):
    exp = _new(settings)
    with pytest.raises(ExperimentError, match="not_run"):
        approve(exp, "maps", None)
    with pytest.raises(ExperimentError, match="not_run"):
        reject(exp, "maps", None)
    set_stage(exp, "maps", "flagged")
    with pytest.raises(ExperimentError, match="flagged"):
        approve(exp, "maps", None)
    reject(exp, "maps", "bad maps")
    stored = load(settings, "first")
    assert (stored.stages["maps"], stored.notes["maps"]) == ("rejected", "bad maps")
    with pytest.raises(ExperimentError, match="rejected"):
        can_start(stored, "maps")


def _approved_maps(settings):
    """An experiment whose approved maps stage has one row in each map table."""
    exp = _new(settings)
    con = duckdb.connect(str(exp.db_path))
    con.execute("insert into shot_dna.basis_fit values (2, 1.5, 1.0, '2023-24', 5)")
    con.execute("insert into shot_dna.basis values (1, 0, 0.5)")
    con.execute("insert into shot_dna.basis_info values (1, 'rim', 1.0)")
    con.execute("insert into shot_dna.cell values (0, 0.0, 0.0, 1)")
    con.execute("insert into shot_dna.basis_distance values (1, 1, 0.0)")
    con.execute(
        "insert into shot_dna.validation values "
        "('prepare', 'all', 'basis_selection', 'stability', 'k=2', 0.99), "
        "('season', '2024-25', 'mcmc', 'max_rhat', 'all', 1.0)"
    )
    con.execute(
        "insert into ops.module_run (module, version, step, status, started_at, finished_at) "
        "values ('shot_dna', ?, 'prepare', 'ok', now(), now())",
        [exp.module_version],
    )
    con.close()
    set_stage(exp, "maps", "done")
    approve(exp, "maps", None)
    return exp


def test_from_reuses_maps_only_if_maps_settings_unchanged(settings):
    source = _approved_maps(settings)

    reused = _new(settings, "prior", overrides={"prior_mu": 0.1}, from_name="first")
    assert reused.stages["maps"] == "approved"
    assert reused.notes["maps"] == "from first"
    assert reused.from_experiment == "first"
    assert reused.config.prior_mu == 0.1
    assert reused.fingerprint == source.fingerprint
    for table in ("basis_fit", "basis", "basis_info", "cell", "basis_distance"):
        assert _rows(reused, f"select count(*) from shot_dna.{table}") == [(1,)], table
    assert _rows(reused, "select step from shot_dna.validation") == [("prepare",)]
    assert _rows(reused, "select version, step, status from ops.module_run") == [
        (reused.module_version, "prepare", "ok")
    ]

    refit = _new(settings, "other_k", overrides={"ks": (6, 8)}, from_name="first")
    assert refit.stages["maps"] == "not_run"
    assert _rows(refit, "select count(*) from shot_dna.basis") == [(0,)]


def test_from_takes_the_data_and_the_settings_of_the_source(settings):
    source = _new(settings, overrides={"prior_mu": 0.3})
    con = duckdb.connect(str(settings.duckdb_path))
    con.execute("delete from core.fct_shot")
    con.close()
    copy = _new(settings, "copy", from_name="first")
    assert copy.config.prior_mu == 0.3
    assert copy.fingerprint == source.fingerprint
    assert copy.as_of == source.as_of
    assert copy.stages["maps"] == "not_run"  # the source maps were not approved


_HOLD = """
import sys
import time

import duckdb

con = duckdb.connect(sys.argv[1])
print("locked", flush=True)
time.sleep(60)
"""


def test_busy_warehouse_gives_clear_error_and_no_folder(settings):
    command = [sys.executable, "-c", _HOLD, str(settings.duckdb_path)]
    holder = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "locked"
        with pytest.raises(ExperimentError, match="warehouse is busy.*try again"):
            _new(settings)
    finally:
        holder.kill()
        holder.wait()
    assert _folders(settings) == []


def test_no_warehouse_gives_clear_error(settings):
    settings.duckdb_path.unlink()
    with pytest.raises(ExperimentError, match="esa build"):
        _new(settings)
    assert _folders(settings) == []


def test_json_round_trip(settings):
    exp = _new(settings, overrides={"ks": (6, 8)})
    set_stage(exp, "maps", "failed", "boom")
    stored = load(settings, "first")
    assert stored == exp
    assert stored.config.ks == (6, 8)
    assert [e.name for e in list_all(settings)] == ["first"]
    assert json.loads((exp.path / "experiment.json").read_text())["stages"]["maps"] == "failed"
    # a code-*.patch is there too if the source has uncommitted changes
    names = sorted(p.name for p in exp.path.iterdir() if p.suffix != ".patch")
    assert names == ["experiment.duckdb", "experiment.json"]


def test_load_of_an_unknown_name_is_refused(settings):
    for name in ("missing", "../first"):
        with pytest.raises(ExperimentError):
            load(settings, name)


def _git(repo, *args):
    command = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run([*command, "-c", "commit.gpgsign=false", *args], check=True, capture_output=True)


def test_uncommitted_code_is_saved_with_the_experiment(settings, tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "a.py").write_text("x = 1\n")
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "one")
    monkeypatch.setattr("esa.train.experiment.REPO_ROOT", repo)
    assert list(_new(settings, "clean").path.glob("code-*.patch")) == []

    (repo / "src" / "a.py").write_text("x = 2\n")
    (repo / "src" / "new.py").write_text("y = 3\n")
    exp = _new(settings, "changed")
    assert exp.git_commit.endswith("-dirty")
    [patch] = exp.path.glob("code-*.patch")
    # the commit plus the patch is the code of the run
    _git(repo, "checkout", "-q", "--", ".")
    (repo / "src" / "new.py").unlink()
    _git(repo, "apply", str(patch))
    assert (repo / "src" / "a.py").read_text() == "x = 2\n"
    assert (repo / "src" / "new.py").read_text() == "y = 3\n"


def test_from_a_busy_experiment_names_that_experiment(settings):
    source = _new(settings)
    command = [sys.executable, "-c", _HOLD, str(source.db_path)]
    holder = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "locked"
        with pytest.raises(ExperimentError, match="experiment first is busy"):
            _new(settings, "second", from_name="first")
    finally:
        holder.kill()
        holder.wait()
    assert _folders(settings) == ["first"]


def test_an_interrupted_query_in_create_is_ctrl_c(settings, monkeypatch):
    def interrupted(con):
        raise RuntimeError("Query interrupted")  # what DuckDB raises on Ctrl-C

    monkeypatch.setattr("esa.train.experiment._fingerprint", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _new(settings)
    assert _folders(settings) == []

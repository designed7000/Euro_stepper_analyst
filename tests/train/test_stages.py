import json
import shutil
import subprocess
import sys

import duckdb
import numpy as np
import pandas as pd
import pytest
from synth import REGIONS, SynthPlayer, make_shots

from esa.modules.shot_dna.module import ShotDna
from esa.settings import Settings
from esa.train.experiment import STAGES, ExperimentError, approve, create, load, save, set_stage
from esa.train.stages import run_stage

from .conftest import TODAY, write_shots

SMALL = {
    "sigmas_ft": (1.5,),
    "ks": (2, 3),
    "nmf_seeds": 2,
    "min_shots": 100,
    "folds": 3,
    "mcmc_warmup": 100,
    "mcmc_samples": 100,
    "mcmc_chains": 1,
    "max_rhat_limit": 1.5,  # short test chains
    "max_divergence_share": 0.5,
    "similar_candidates": 20,
}


def _shots():
    rng = np.random.default_rng(1)
    names = list(REGIONS)
    players = [
        SynthPlayer(i + 1, 250, dict(zip(names, rng.dirichlet(np.ones(3)), strict=True)))
        for i in range(10)
    ]
    seasons = ("2023-24", "2024-25", "2025-26")
    return pd.concat(
        [make_shots(players, season=s, games=30, seed=n) for n, s in enumerate(seasons)],
        ignore_index=True,
    )


def _run(exp, stage, **kwargs):
    kwargs.setdefault("workers", 1)
    kwargs.setdefault("on_event", lambda event: None)
    return run_stage(exp, stage, **kwargs)


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    """An experiment whose maps and season stages are approved. Tests work on a copy."""
    settings = Settings(lake_dir=tmp_path_factory.mktemp("base"), first_season=2023)
    write_shots(settings.duckdb_path, _shots())
    exp = create(settings, "base", overrides=SMALL, today=TODAY)
    fresh = settings.lake_dir / "fresh"
    shutil.copytree(exp.path, fresh)
    for stage in ("maps", "season"):
        assert _run(exp, stage) == "done", exp.notes
        approve(exp, stage, None)
    return exp.path, fresh


def _copy(source, tmp_path):
    settings = Settings(lake_dir=tmp_path, first_season=2023)
    shutil.copytree(source, tmp_path / "experiments" / "base")
    return settings, load(settings, "base")


@pytest.fixture
def trained(base, tmp_path):
    return _copy(base[0], tmp_path)


@pytest.fixture
def untrained(base, tmp_path):
    return _copy(base[1], tmp_path)


def _query(exp, sql):
    con = duckdb.connect(str(exp.db_path), read_only=True)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def _seasons_of(exp, table):
    return [r[0] for r in _query(exp, f"select distinct season from shot_dna.{table} order by 1")]


def _season_runs(exp):
    return _query(
        exp,
        "select season, status from ops.module_run where step = 'season' order by id",
    )


def _events(exp):
    return [json.loads(line) for line in (exp.path / "events.jsonl").read_text().splitlines()]


def test_stages_run_in_order_and_end_done(trained):
    settings, exp = trained
    assert _seasons_of(exp, "player_making") == ["2024-25"]
    for stage in ("all", "daily-test"):
        assert _run(exp, stage) == "done", exp.notes
        approve(exp, stage, None)
    assert load(settings, "base").stages == dict.fromkeys(STAGES, "approved")
    assert _seasons_of(exp, "player_making") == ["2023-24", "2024-25", "2025-26"]
    assert _query(exp, "select count(*) from shot_dna.similar")[0][0] > 0
    # the test season is not run again by `all`; daily-test runs the current season only
    assert _season_runs(exp) == [
        ("2024-25", "ok"),
        ("2023-24", "ok"),
        ("2025-26", "ok"),
        ("2025-26", "ok"),
    ]
    seconds = _query(
        exp,
        "select season, value from shot_dna.validation "
        "where step = 'daily_test' and metric = 'seconds'",
    )
    assert len(seconds) == 1 and seconds[0][0] == "2025-26" and seconds[0][1] > 0


def test_stage_refused_before_previous_approved(untrained):
    _, exp = untrained
    with pytest.raises(ExperimentError, match="approve maps"):
        _run(exp, "season")
    assert exp.stages["season"] == "not_run"
    assert not (exp.path / "events.jsonl").exists()


def _interrupt_at(season):
    def on_event(event):
        if event.kind == "start" and event.step == "season" and event.season == season:
            raise KeyboardInterrupt

    return on_event


def test_stop_during_all_keeps_finished_seasons_and_resumes(trained):
    settings, exp = trained
    with pytest.raises(KeyboardInterrupt):
        _run(exp, "all", on_event=_interrupt_at("2025-26"))
    assert load(settings, "base").stages["all"] == "stopped"
    assert _seasons_of(exp, "player_making") == ["2023-24", "2024-25"]

    before = len(_season_runs(exp))
    seen = []
    assert _run(exp, "all", on_event=seen.append) == "done"
    assert [e.season for e in seen if e.text == "saved earlier"] == ["2023-24"]
    assert _season_runs(exp)[before:] == [("2025-26", "ok")]
    assert _query(exp, "select count(*) from ops.module_run where step = 'finalize'") == [(1,)]


def test_warning_makes_stage_flagged_and_results_saved(trained, monkeypatch):
    settings, exp = trained
    monkeypatch.setattr(
        "esa.modules.shot_dna.making.chain_diagnostics", lambda samples: (2.0, 10.0)
    )
    seen = []
    assert _run(exp, "all", on_event=seen.append) == "flagged"
    assert load(settings, "base").stages["all"] == "flagged"
    assert any(e.kind == "warning" for e in seen)
    assert _seasons_of(exp, "player_making") == ["2023-24", "2024-25", "2025-26"]


def test_a_flagged_season_stays_flagged_after_a_resume(trained, monkeypatch):
    _, exp = trained
    with monkeypatch.context() as patch:
        patch.setattr("esa.modules.shot_dna.making.chain_diagnostics", lambda samples: (2.0, 10.0))
        with pytest.raises(KeyboardInterrupt):
            _run(exp, "all", on_event=_interrupt_at("2025-26"))
    assert _run(exp, "all") == "flagged"


def test_a_failed_step_keeps_earlier_seasons_and_says_why(trained, monkeypatch):
    settings, exp = trained
    real = ShotDna.run_season

    def fail_on_current(self, ctx, season):
        if season == "2025-26":
            raise RuntimeError("boom")
        real(self, ctx, season)

    monkeypatch.setattr(ShotDna, "run_season", fail_on_current)
    assert _run(exp, "all") == "failed"
    stored = load(settings, "base")
    assert stored.stages["all"] == "failed"
    assert "2025-26" in stored.notes["all"] and "boom" in stored.notes["all"]
    assert _seasons_of(exp, "player_making") == ["2023-24", "2024-25"]
    assert _season_runs(exp)[-1] == ("2025-26", "failed")


def test_daily_test_fails_if_a_past_season_changes(trained, monkeypatch):
    _, exp = trained
    assert _run(exp, "all") == "done"
    approve(exp, "all", None)
    rows = "select count(*) from shot_dna.player_season where season = '2023-24'"
    before = _query(exp, rows)
    real = ShotDna.finalize

    def damage(self, ctx):
        real(self, ctx)
        ctx._con.execute("delete from shot_dna.player_season where season = '2023-24'")

    monkeypatch.setattr(ShotDna, "finalize", damage)
    assert _run(exp, "daily-test") == "failed"
    assert "2023-24" in exp.notes["daily-test"]
    assert _query(exp, rows) == before  # rolled back


def test_daily_test_uses_one_worker_like_esa_daily(trained, monkeypatch):
    _, exp = trained
    assert _run(exp, "all") == "done"
    approve(exp, "all", None)
    seen = []
    real = ShotDna.run_season

    def spy(self, ctx, season):
        seen.append(self.workers)
        real(self, ctx, season)

    monkeypatch.setattr(ShotDna, "run_season", spy)
    assert _run(exp, "daily-test", workers=4) == "done"
    assert seen == [1]


def test_events_are_logged_to_jsonl(untrained, monkeypatch):
    _, exp = untrained
    seen = []
    assert _run(exp, "maps", on_event=seen.append, workers=1) == "done"
    header, *events = _events(exp)
    assert header["kind"] == "stage" and header["stage"] == "maps"
    assert header["git_commit"] and header["workers"] == 1 and header["chains"] == "sequential"
    assert len(events) == len(seen)
    assert [e["kind"] for e in events] == [e.kind for e in seen]
    assert all(e["time"] for e in events)

    approve(exp, "maps", None)
    nan = float("nan")
    monkeypatch.setattr("esa.modules.shot_dna.making.chain_diagnostics", lambda samples: (nan, nan))
    assert _run(exp, "season") == "flagged"
    text = (exp.path / "events.jsonl").read_text()
    assert "NaN" not in text  # not valid JSON
    rhat = [e for e in _events(exp) if e.get("name") == "max_rhat"]
    assert rhat and rhat[0]["value"] is None and rhat[0]["season"] == "2024-25"


def test_main_warehouse_is_never_opened(untrained):
    settings, exp = untrained
    settings.duckdb_path.mkdir()  # a directory: opening it fails
    assert _run(exp, "maps") == "done"


def test_a_stage_left_running_by_a_killed_process_can_run_again(untrained):
    _, exp = untrained
    set_stage(exp, "maps", "running")
    assert _run(exp, "maps") == "done"


_HOLD = """
import sys
import time

import duckdb

con = duckdb.connect(sys.argv[1])
print("locked", flush=True)
time.sleep(60)
"""


def test_a_stage_that_runs_in_another_window_is_refused(untrained):
    settings, exp = untrained
    set_stage(exp, "maps", "running")
    command = [sys.executable, "-c", _HOLD, str(exp.db_path)]
    holder = subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "locked"
        with pytest.raises(ExperimentError, match="busy"):
            _run(exp, "maps")
    finally:
        holder.kill()
        holder.wait()
    assert load(settings, "base").stages["maps"] == "running"


def test_changed_model_code_is_refused(untrained):
    _, exp = untrained
    exp.module_version = "0.9.0+00000000"
    save(exp)
    with pytest.raises(ExperimentError, match="code version"):
        _run(exp, "maps")
    assert exp.stages["maps"] == "not_run"


_INTERRUPT_A_QUERY = """
import os
import signal
import sys
import threading
from pathlib import Path

from esa.modules.shot_dna.module import ShotDna
from esa.settings import Settings
from esa.train.experiment import load
from esa.train.stages import run_stage


def slow_query(self, ctx):
    threading.Timer(1.0, os.kill, (os.getpid(), signal.SIGINT)).start()
    ctx._con.execute("select count(*) from range(20000000000) t where range % 7 = 3").fetchall()


ShotDna.prepare = slow_query
settings = Settings(lake_dir=Path(sys.argv[1]), first_season=2023)
try:
    state = run_stage(load(settings, "base"), "maps", workers=1, on_event=lambda event: None)
except KeyboardInterrupt:
    state = "interrupt"
print(state, load(settings, "base").stages["maps"])
"""


def test_ctrl_c_during_a_query_stops_the_stage(untrained):
    settings, _ = untrained
    command = [sys.executable, "-c", _INTERRUPT_A_QUERY, str(settings.lake_dir)]
    result = subprocess.run(command, check=False, capture_output=True, text=True, timeout=120)
    assert result.stdout.strip() == "interrupt stopped", result.stderr


def test_each_stage_saves_uncommitted_code(untrained, monkeypatch, tmp_path):
    _, exp = untrained
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "a.py").write_text("x = 1\n")
    git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    for args in (
        ["init", "-q"],
        ["add", "."],
        ["-c", "commit.gpgsign=false", "commit", "-qm", "1"],
    ):
        subprocess.run([*git, *args], check=True, capture_output=True)
    (repo / "src" / "a.py").write_text("x = 2\n")
    monkeypatch.setattr("esa.train.experiment.REPO_ROOT", repo)
    assert _run(exp, "maps") == "done"
    header = _events(exp)[0]
    assert header["code_changes"] and "+x = 2" in (exp.path / header["code_changes"]).read_text()


def test_a_query_that_duckdb_interrupted_counts_as_a_stop(untrained, monkeypatch):
    settings, exp = untrained

    def interrupted(self, ctx):
        raise RuntimeError("Query interrupted")  # what DuckDB raises on Ctrl-C

    monkeypatch.setattr(ShotDna, "prepare", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _run(exp, "maps")
    assert load(settings, "base").stages["maps"] == "stopped"

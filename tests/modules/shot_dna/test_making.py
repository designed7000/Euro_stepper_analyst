import os
import subprocess
import sys
import warnings

import jax
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from esa.devices import set_cpu_devices
from esa.modules.shot_dna.config import ShotDnaConfig, ShotDnaError
from esa.modules.shot_dna.making import (
    Posterior,
    aggregate,
    chain_diagnostics,
    check_diagnostics,
    coverage,
    fit_effects,
    summarize,
)
from esa.progress import listening

CONFIG = ShotDnaConfig(mcmc_warmup=300, mcmc_samples=300, mcmc_chains=2)
BASE_LOGIT = {1: 0.3, 2: -0.5, 3: -0.6}
VALUE = {1: 2, 2: 3, 3: 3}
GOOD, SMALL, NO_BASIS_3 = 100, 101, 102


def _shots(spec, seed=0):
    """spec: (player_id, shots, effect, bases). The league chance p does not see the effect."""
    rng = np.random.default_rng(seed)
    frames = []
    for player_id, n, effect, bases in spec:
        basis = rng.choice(bases, size=n)
        base = np.array([BASE_LOGIT[b] for b in basis]) + rng.normal(0, 0.2, n)
        frames.append(
            pd.DataFrame(
                {
                    "player_id": player_id,
                    "basis_k": basis,
                    "shot_value": [VALUE[b] for b in basis],
                    "p": expit(base),
                    "made": rng.random(n) < expit(base + effect),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _league(seed=0):
    rng = np.random.default_rng(seed)
    spec = [(i, 150, float(rng.normal(0, 0.1)), (1, 2, 3)) for i in range(1, 28)]
    spec += [
        (GOOD, 600, 0.8, (1, 2, 3)),
        (SMALL, 6, 1.0, (1, 2, 3)),
        (NO_BASIS_3, 100, 0.0, (1, 2)),
    ]
    return spec


@pytest.fixture(scope="module")
def fitted():
    rows = aggregate(_shots(_league()), bin_width=CONFIG.logit_bin_width)
    post = fit_effects(rows, n_bases=3, config=CONFIG)
    return rows, post, summarize(rows, post)


def _row(summary, player_id, basis_k):
    return summary[(summary["player_id"] == player_id) & (summary["basis_k"] == basis_k)].iloc[0]


def test_aggregate_keeps_attempts_and_makes():
    shots = _shots(_league())
    rows = aggregate(shots, bin_width=0.1)
    assert rows["attempts"].sum() == len(shots)
    assert rows["makes"].sum() == shots["made"].sum()
    assert (rows["makes"] <= rows["attempts"]).all()
    assert list(rows.columns) == [
        "player_id",
        "basis_k",
        "shot_value",
        "bin",
        "attempts",
        "makes",
        "offset",
    ]


def test_aggregate_offset_is_the_mean_logit():
    shots = pd.DataFrame(
        {
            "player_id": [1, 1],
            "basis_k": [1, 1],
            "shot_value": [2, 2],
            "p": expit([0.51, 0.59]),
            "made": [True, False],
        }
    )
    rows = aggregate(shots, bin_width=0.1)
    assert len(rows) == 1
    assert rows["bin"].iloc[0] == 5
    assert rows["offset"].iloc[0] == pytest.approx(0.55)


def test_aggregate_clips_extreme_probabilities():
    shots = pd.DataFrame(
        {
            "player_id": [1, 1],
            "basis_k": [1, 1],
            "shot_value": [2, 2],
            "p": [0.0, 1.0],
            "made": [False, True],
        }
    )
    rows = aggregate(shots, bin_width=0.1)
    assert np.isfinite(rows["offset"]).all()
    assert rows["offset"].abs().max() == pytest.approx(logit(1 - 1e-4))


def test_posterior_shapes(fitted):
    _, post, _ = fitted
    assert isinstance(post, Posterior)
    assert len(post.player_ids) == 30
    assert post.mu.shape == (600, 3)
    assert post.alpha.shape == (600, 30)
    assert post.effect.shape == (600, 30, 3)


def test_summary_has_each_player_and_basis(fitted):
    _, _, summary = fitted
    assert len(summary) == 30 * 4
    assert list(summary.columns) == [
        "player_id",
        "basis_k",
        "attempts",
        "effect_mean",
        "effect_sd",
        "pae_per100_mean",
        "pae_per100_lo",
        "pae_per100_hi",
        "raw_pae_per100",
    ]
    assert _row(summary, GOOD, 0)["attempts"] == 600


def test_planted_good_shooter_is_above_zero(fitted):
    _, _, summary = fitted
    assert _row(summary, GOOD, 0)["pae_per100_lo"] > 0


def test_small_sample_is_pulled_to_the_league(fitted):
    _, _, summary = fitted
    row = _row(summary, SMALL, 0)
    assert abs(row["effect_mean"]) < 0.5
    assert row["pae_per100_lo"] < 0 < row["pae_per100_hi"]


def test_interval_contains_the_mean(fitted):
    _, _, summary = fitted
    known = summary.dropna(subset=["pae_per100_mean"])
    assert (known["pae_per100_lo"] <= known["pae_per100_mean"]).all()
    assert (known["pae_per100_mean"] <= known["pae_per100_hi"]).all()


def test_raw_points_use_the_makes_and_the_league_chance():
    rows = pd.DataFrame(
        {
            "player_id": [1, 1],
            "basis_k": [1, 2],
            "shot_value": [2, 3],
            "bin": [0, 0],
            "attempts": [10, 10],
            "makes": [6, 4],
            "offset": [0.0, 0.0],
        }
    )
    post = Posterior(
        player_ids=np.array([1]),
        mu=np.zeros((4, 2)),
        alpha=np.zeros((4, 1)),
        effect=np.zeros((4, 1, 2)),
        max_rhat=1.0,
        min_ess=100.0,
        divergences=0,
    )
    summary = summarize(rows, post)
    # 100 × (2 × (6 − 5) + 3 × (4 − 5)) / 20 = −5
    assert _row(summary, 1, 0)["raw_pae_per100"] == pytest.approx(-5.0)
    # 100 × 2 × (6 − 5) / 10 = 20
    assert _row(summary, 1, 1)["raw_pae_per100"] == pytest.approx(20.0)
    assert _row(summary, 1, 0)["pae_per100_mean"] == pytest.approx(0.0)


def test_points_above_expected_formula():
    rows = pd.DataFrame(
        {
            "player_id": [1],
            "basis_k": [1],
            "shot_value": [2],
            "bin": [0],
            "attempts": [10],
            "makes": [5],
            "offset": [0.0],
        }
    )
    post = Posterior(
        player_ids=np.array([1]),
        mu=np.full((2, 1), 0.2),
        alpha=np.full((2, 1), 0.3),
        effect=np.full((2, 1, 1), 0.5),
        max_rhat=1.0,
        min_ess=100.0,
        divergences=0,
    )
    expected = 100 * 2 * (expit(0.7) - expit(0.2))
    assert _row(summarize(rows, post), 1, 1)["pae_per100_mean"] == pytest.approx(expected, abs=1e-4)


def test_basis_with_no_attempts_has_null_points_and_an_effect(fitted):
    _, _, summary = fitted
    row = _row(summary, NO_BASIS_3, 3)
    assert row["attempts"] == 0
    assert np.isnan(row["pae_per100_mean"]) and np.isnan(row["raw_pae_per100"])
    assert np.isfinite(row["effect_mean"]) and row["effect_sd"] > 0


def test_diagnostics_are_reported(fitted):
    _, post, _ = fitted
    assert np.isfinite(post.max_rhat)
    assert post.min_ess > 0
    assert isinstance(post.divergences, int)


def test_coverage_is_near_ninety_on_synthetic_data():
    shots = _shots(_league(), seed=2)
    half = np.random.default_rng(0).random(len(shots)) < 0.5
    rows_a = aggregate(shots[half], bin_width=CONFIG.logit_bin_width)
    rows_b = aggregate(shots[~half], bin_width=CONFIG.logit_bin_width)
    result = coverage(fit_effects(rows_a, n_bases=3, config=CONFIG), rows_b, seed=0)
    assert list(result.columns) == ["metric", "subgroup", "value"]
    values = result.set_index(["metric", "subgroup"])["value"]
    assert 0.75 <= values["coverage_90", "player_basis"] <= 1.0
    assert 0.75 <= values["coverage_90", "player_total"] <= 1.0
    assert values["n_groups", "player_total"] == rows_b["player_id"].nunique()


def test_coverage_uses_only_known_players():
    rows = pd.DataFrame(
        {
            "player_id": [1, 2],
            "basis_k": [1, 1],
            "shot_value": [2, 2],
            "bin": [0, 0],
            "attempts": [10, 10],
            "makes": [5, 5],
            "offset": [0.0, 0.0],
        }
    )
    post = Posterior(
        player_ids=np.array([1]),
        mu=np.zeros((50, 1)),
        alpha=np.zeros((50, 1)),
        effect=np.zeros((50, 1, 1)),
        max_rhat=1.0,
        min_ess=100.0,
        divergences=0,
    )
    values = coverage(post, rows, seed=0).set_index(["metric", "subgroup"])["value"]
    assert values["n_groups", "player_total"] == 1
    assert values["coverage_90", "player_total"] == 1.0


def test_coverage_with_no_known_player_has_no_error():
    rows = pd.DataFrame(
        {
            "player_id": [2],
            "basis_k": [1],
            "shot_value": [2],
            "bin": [0],
            "attempts": [10],
            "makes": [5],
            "offset": [0.0],
        }
    )
    post = Posterior(
        player_ids=np.array([1]),
        mu=np.zeros((5, 1)),
        alpha=np.zeros((5, 1)),
        effect=np.zeros((5, 1, 1)),
        max_rhat=1.0,
        min_ess=100.0,
        divergences=0,
    )
    values = coverage(post, rows, seed=0).set_index(["metric", "subgroup"])["value"]
    assert values["n_groups", "player_basis"] == 0
    assert np.isnan(values["coverage_90", "player_basis"])


def test_same_seed_gives_the_same_draws():
    spec = [(i, 40, 0.0, (1, 2)) for i in range(1, 6)]
    rows = aggregate(_shots(spec), bin_width=0.1)
    config = ShotDnaConfig(mcmc_warmup=50, mcmc_samples=50, mcmc_chains=1)
    first = fit_effects(rows, n_bases=2, config=config)
    second = fit_effects(rows, n_bases=2, config=config)
    assert np.array_equal(first.effect, second.effect)
    assert np.array_equal(first.mu, second.mu)


def _fixed_posterior(player_ids, *, n_bases=1, draws=500, effect=0.0, **diagnostics):
    n = len(player_ids)
    values = {"max_rhat": 1.0, "min_ess": 100.0, "divergences": 0, **diagnostics}
    return Posterior(
        player_ids=np.array(player_ids),
        mu=np.zeros((draws, n_bases)),
        alpha=np.full((draws, n), effect),
        effect=np.full((draws, n, n_bases), effect),
        **values,
    )


def _held_out(n_players, attempts, true_logit, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "player_id": np.arange(1, n_players + 1),
            "basis_k": 1,
            "shot_value": 2,
            "bin": 0,
            "attempts": attempts,
            "makes": rng.binomial(attempts, expit(true_logit), n_players),
            "offset": 0.0,
        }
    )


def _coverage_values(post, rows):
    return coverage(post, rows, seed=0).set_index(["metric", "subgroup"])["value"]


def test_coverage_is_not_inflated_by_small_counts():
    rows = _held_out(1000, 3, 0.0)
    values = _coverage_values(_fixed_posterior(rows["player_id"].tolist()), rows)
    assert 0.87 <= values["coverage_90", "player_total"] <= 0.93


def test_coverage_detects_a_wrong_posterior():
    rows = _held_out(200, 100, 1.0)
    values = _coverage_values(_fixed_posterior(rows["player_id"].tolist()), rows)
    assert values["coverage_90", "player_basis attempts 50+"] < 0.2


def test_coverage_uses_the_player_effects():
    rows = _held_out(400, 100, 1.0)
    post = _fixed_posterior(rows["player_id"].tolist(), effect=1.0)
    assert 0.85 <= _coverage_values(post, rows)["coverage_90", "player_basis attempts 50+"] <= 0.95


def test_coverage_has_attempts_subgroups():
    rows = pd.concat(
        [
            _held_out(3, 5, 0.0),
            _held_out(4, 30, 0.0).assign(player_id=lambda f: f["player_id"] + 10),
            _held_out(5, 80, 0.0).assign(player_id=lambda f: f["player_id"] + 20),
        ],
        ignore_index=True,
    )
    values = _coverage_values(_fixed_posterior(sorted(rows["player_id"])), rows)
    assert values["n_groups", "player_basis attempts 1-19"] == 3
    assert values["n_groups", "player_basis attempts 20-49"] == 4
    assert values["n_groups", "player_basis attempts 50+"] == 5


def test_points_match_brute_force_with_unsorted_player_ids():
    rows = pd.DataFrame(
        {
            "player_id": [30, 7, 30, 7, 30],
            "basis_k": [2, 1, 1, 2, 2],
            "shot_value": [3, 2, 2, 3, 2],
            "bin": [0, 1, 2, 3, 4],
            "attempts": [4, 9, 6, 3, 5],
            "makes": [1, 5, 4, 2, 3],
            "offset": [-0.4, 0.2, 0.5, -0.7, 0.1],
        }
    )
    rng = np.random.default_rng(0)
    mu, effect = rng.normal(size=(3, 2)), rng.normal(size=(3, 2, 2))
    post = Posterior(
        player_ids=np.array([7, 30]),
        mu=mu,
        alpha=rng.normal(size=(3, 2)),
        effect=effect,
        max_rhat=1.0,
        min_ess=100.0,
        divergences=0,
    )
    summary = summarize(rows, post)
    for j, player_id in enumerate(post.player_ids):
        for basis in (0, 1, 2):
            part = rows[
                (rows["player_id"] == player_id) & ((basis == 0) | (rows["basis_k"] == basis))
            ]
            draws = []
            for d in range(3):
                total = 0.0
                for r in part.itertuples():
                    k = r.basis_k - 1
                    league = r.offset + mu[d, k]
                    total += (
                        r.attempts
                        * r.shot_value
                        * (expit(league + effect[d, j, k]) - expit(league))
                    )
                draws.append(100 * total / part["attempts"].sum())
            row = _row(summary, player_id, basis)
            assert row["attempts"] == part["attempts"].sum()
            assert row["pae_per100_mean"] == pytest.approx(np.mean(draws), abs=1e-4)


def test_fit_puts_an_effect_on_its_own_basis():
    rng = np.random.default_rng(4)
    n = 6000
    basis = rng.integers(1, 4, n)
    base = rng.normal(0, 0.2, n)
    shots = pd.DataFrame(
        {
            "player_id": rng.integers(1, 11, n),
            "basis_k": basis,
            "shot_value": 2,
            "p": expit(base),
            "made": rng.random(n) < expit(base + 0.5 * (basis == 2)),
        }
    )
    config = ShotDnaConfig(mcmc_warmup=200, mcmc_samples=200, mcmc_chains=1, prior_mu=1.0)
    post = fit_effects(aggregate(shots, bin_width=0.1), n_bases=3, config=config)
    mu = post.mu.mean(axis=0)
    assert mu[1] > 0.3 and abs(mu[0]) < 0.15 and abs(mu[2]) < 0.15


def test_fit_reports_the_diagnostics_of_its_chains(monkeypatch):
    monkeypatch.setattr("esa.modules.shot_dna.making.chain_diagnostics", lambda s: (7.0, 3.0))
    rows = aggregate(_shots([(1, 30, 0.0, (1, 2)), (2, 30, 0.0, (1, 2))]), bin_width=0.1)
    config = ShotDnaConfig(mcmc_warmup=20, mcmc_samples=20, mcmc_chains=1)
    post = fit_effects(rows, n_bases=2, config=config)
    assert (post.max_rhat, post.min_ess) == (7.0, 3.0)


def test_chain_diagnostics_detect_chains_that_disagree():
    rng = np.random.default_rng(0)
    chains = np.stack([rng.normal(0, 1, 300), rng.normal(5, 1, 300)])
    assert chain_diagnostics({"x": chains})[0] > 1.5


def test_chain_diagnostics_of_good_chains():
    rng = np.random.default_rng(0)
    max_rhat, min_ess = chain_diagnostics({"x": rng.normal(size=(4, 500, 3))})
    assert max_rhat < 1.02 and min_ess > 500


def test_chain_diagnostics_do_not_hide_a_nan():
    rng = np.random.default_rng(0)
    bad = rng.normal(size=(2, 200, 3))
    bad[:, :, 1] = np.nan
    max_rhat, min_ess = chain_diagnostics({"good": rng.normal(size=(2, 200)), "bad": bad})
    assert np.isnan(max_rhat) and np.isnan(min_ess)


def test_check_diagnostics_accepts_a_healthy_fit():
    assert check_diagnostics(_fixed_posterior([1]), ShotDnaConfig()) == []


@pytest.mark.parametrize(
    ("diagnostics", "message"),
    [
        ({"max_rhat": float("nan")}, "not finite"),
        ({"min_ess": float("nan")}, "not finite"),
        ({"max_rhat": 1.5}, "r_hat"),
        ({"divergences": 50}, "divergen"),
    ],
)
def test_check_diagnostics_rejects_a_bad_fit(diagnostics, message):
    broken = check_diagnostics(_fixed_posterior([1], **diagnostics), ShotDnaConfig())
    assert len(broken) == 1 and message in broken[0]


def test_check_diagnostics_names_each_broken_limit():
    post = _fixed_posterior([1], max_rhat=1.5, divergences=50)
    broken = check_diagnostics(post, ShotDnaConfig())
    assert len(broken) == 2 and "r_hat" in broken[0] and "divergen" in broken[1]


@pytest.mark.parametrize("basis_k", [0, 3])
def test_basis_out_of_range_is_rejected(basis_k):
    rows = _held_out(1, 10, 0.0).assign(basis_k=basis_k)
    post = _fixed_posterior([1], n_bases=2)
    with pytest.raises(ShotDnaError, match="basis"):
        summarize(rows, post)
    with pytest.raises(ShotDnaError, match="basis"):
        fit_effects(rows, n_bases=2, config=ShotDnaConfig())


_PARALLEL_SCRIPT = """
from esa.devices import set_cpu_devices

set_cpu_devices(4)

import jax
import numpy as np
import pandas as pd
from numpyro.diagnostics import effective_sample_size

from esa.modules.shot_dna.config import ShotDnaConfig
from esa.modules.shot_dna.making import fit_effects

assert jax.local_device_count() == 4
rng = np.random.default_rng(0)
rows = pd.DataFrame(
    {
        "player_id": np.repeat(np.arange(8), 3),
        "basis_k": np.tile([1, 2, 3], 8),
        "shot_value": 2,
        "offset": rng.normal(0, 0.3, 24),
        "attempts": 40,
        "makes": rng.binomial(40, 0.5, 24),
    }
)
config = ShotDnaConfig(mcmc_warmup=500, mcmc_samples=500, mcmc_chains=4)
serial = fit_effects(rows, n_bases=3, config=config)
first = fit_effects(rows, n_bases=3, config=config, parallel=True)
second = fit_effects(rows, n_bases=3, config=config, parallel=True)

# the same seed gives the same draws, run after run
assert np.array_equal(first.mu, second.mu)
assert np.array_equal(first.alpha, second.alpha)
assert np.array_equal(first.effect, second.effect)


def mean_and_error(draws):
    by_chain = draws.reshape(4, 500, *draws.shape[1:])
    return draws.mean(axis=0), draws.std(axis=0) / np.sqrt(effective_sample_size(by_chain))


for name in ("mu", "effect"):
    mean_s, error_s = mean_and_error(getattr(serial, name))
    mean_p, error_p = mean_and_error(getattr(first, name))
    z = np.abs(mean_p - mean_s) / np.sqrt(error_s**2 + error_p**2)
    assert z.max() < 5, (name, z.max())
assert serial.divergences == 0 and first.divergences == 0
print("ok")
"""


def test_parallel_chains_repeat_and_agree_with_sequential():
    # A subprocess: the number of JAX devices is fixed when jax is first imported.
    command = [sys.executable, "-c", _PARALLEL_SCRIPT]
    result = subprocess.run(command, check=False, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"
    assert "one after the other" not in result.stderr


def test_parallel_with_too_few_devices_runs_sequentially_and_says_so(capsys):
    # one chain more than there are devices, so the fallback is certain
    chains = jax.local_device_count() + 1
    config = ShotDnaConfig(mcmc_warmup=50, mcmc_samples=50, mcmc_chains=chains)
    rows = aggregate(_shots([(1, 60, 0.0, (1, 2))]), bin_width=config.logit_bin_width)
    serial = fit_effects(rows, n_bases=2, config=config)
    assert capsys.readouterr().err == ""
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)  # numpyro warns if it must fall back itself
        parallel = fit_effects(rows, n_bases=2, config=config, parallel=True)
    notice = capsys.readouterr().err.strip().splitlines()
    assert len(notice) == 1 and "one after the other" in notice[0]
    assert np.array_equal(parallel.mu, serial.mu)


def test_set_cpu_devices_replaces_only_its_own_xla_flag(monkeypatch):
    monkeypatch.delitem(sys.modules, "jax", raising=False)
    monkeypatch.setenv("XLA_FLAGS", "--a=1 --xla_force_host_platform_device_count=2")
    set_cpu_devices(4)
    assert os.environ["XLA_FLAGS"] == "--a=1 --xla_force_host_platform_device_count=4"


def test_set_cpu_devices_after_jax_is_refused():
    assert "jax" in sys.modules
    with pytest.raises(RuntimeError, match="before jax is imported"):
        set_cpu_devices(4)


def test_the_sequential_note_is_an_event_when_someone_listens(capsys):
    chains = jax.local_device_count() + 1
    config = ShotDnaConfig(mcmc_warmup=50, mcmc_samples=50, mcmc_chains=chains)
    rows = aggregate(_shots([(1, 60, 0.0, (1, 2))]), bin_width=config.logit_bin_width)
    events = []
    with listening(events.append):
        fit_effects(rows, n_bases=2, config=config, parallel=True)
    assert capsys.readouterr().err == ""  # the live screen owns the terminal
    [note] = events
    assert (note.kind, note.name) == ("metric", "note")  # not a warning: that flags the stage
    assert "one after the other" in note.text

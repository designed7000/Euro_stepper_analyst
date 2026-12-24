import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from esa.modules.shot_dna.config import ShotDnaConfig
from esa.modules.shot_dna.making import Posterior, aggregate, coverage, fit_effects, summarize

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
    spec += [(GOOD, 600, 0.8, (1, 2, 3)), (SMALL, 6, 1.0, (1, 2, 3)), (NO_BASIS_3, 100, 0.0, (1, 2))]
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

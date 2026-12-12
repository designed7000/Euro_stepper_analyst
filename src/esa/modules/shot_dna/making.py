"""Player making model: hierarchical Bayesian effects on top of the league make model."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from numpyro.diagnostics import summary as mcmc_summary
from numpyro.infer import MCMC, NUTS
from scipy.sparse import csr_matrix
from scipy.special import expit, logit

from esa import progress
from esa.modules.shot_dna.config import ShotDnaConfig, ShotDnaError
from esa.parallel import in_workers

_P_MIN = 1e-4
_DRAW_CHUNK = 100  # draws × rows can be too large for memory in one array
_ATTEMPT_BUCKETS = (("1-19", 1, 19), ("20-49", 20, 49), ("50+", 50, None))


@dataclass
class Posterior:
    player_ids: np.ndarray
    mu: np.ndarray  # (draws, K)
    alpha: np.ndarray  # (draws, players)
    effect: np.ndarray  # (draws, players, K): alpha + beta
    max_rhat: float
    min_ess: float
    divergences: int


def aggregate(shots: pd.DataFrame, *, bin_width: float) -> pd.DataFrame:
    """Sum the shots by player, basis, shot value, and bin of the league logit."""
    log_odds = logit(np.clip(shots["p"].to_numpy(dtype=float), _P_MIN, 1 - _P_MIN))
    frame = pd.DataFrame(
        {
            "player_id": shots["player_id"].to_numpy(),
            "basis_k": shots["basis_k"].to_numpy(),
            "shot_value": shots["shot_value"].to_numpy(),
            "bin": np.floor(log_odds / bin_width).astype(int),
            "made": shots["made"].to_numpy(dtype=int),
            "log_odds": log_odds,
        }
    )
    keys = ["player_id", "basis_k", "shot_value", "bin"]
    return (
        frame.groupby(keys, sort=True)
        .agg(
            attempts=("made", "size"),
            makes=("made", "sum"),
            offset=("log_odds", "mean"),
        )
        .reset_index()
    )


def model(player_idx, basis_idx, offset, attempts, n_players, n_bases, cfg, makes=None):
    mu = numpyro.sample("mu", dist.Normal(0, cfg.prior_mu).expand([n_bases]))
    s_a = numpyro.sample("s_a", dist.HalfNormal(cfg.prior_alpha))
    s_b = numpyro.sample("s_b", dist.HalfNormal(cfg.prior_beta).expand([n_bases]))
    z_a = numpyro.sample("z_a", dist.Normal(0, 1).expand([n_players]))
    z_b = numpyro.sample("z_b", dist.Normal(0, 1).expand([n_players, n_bases]))
    effect = s_a * z_a[:, None] + s_b[None, :] * z_b
    log_odds = offset + mu[basis_idx] + effect[player_idx, basis_idx]
    numpyro.sample("makes", dist.Binomial(attempts, logits=log_odds), obs=makes)


def _check_basis(rows: pd.DataFrame, n_bases: int) -> None:
    if not rows["basis_k"].between(1, n_bases).all():
        raise ShotDnaError(f"a basis_k is out of the range 1 to {n_bases}")


def chain_diagnostics(samples: Mapping[str, Any]) -> tuple[float, float]:
    """The largest R-hat and the smallest ESS. Both are NaN if any value is not finite."""
    stats = mcmc_summary(dict(samples), group_by_chain=True)
    r_hat = np.concatenate([np.ravel(site["r_hat"]) for site in stats.values()])
    n_eff = np.concatenate([np.ravel(site["n_eff"]) for site in stats.values()])
    if not (np.isfinite(r_hat).all() and np.isfinite(n_eff).all()):
        return float("nan"), float("nan")
    return float(r_hat.max()), float(n_eff.min())


def check_diagnostics(post: Posterior, config: ShotDnaConfig) -> None:
    """Raise ShotDnaError for a fit that must not replace the last good results."""
    if not (np.isfinite(post.max_rhat) and np.isfinite(post.min_ess)):
        raise ShotDnaError("MCMC diagnostics are not finite")
    if post.max_rhat > config.max_rhat_limit:
        raise ShotDnaError(
            f"MCMC did not converge: r_hat {post.max_rhat:.3f} > {config.max_rhat_limit}"
        )
    share = post.divergences / len(post.mu)
    if share > config.max_divergence_share:
        raise ShotDnaError(
            f"MCMC has too many divergences: {post.divergences} of {len(post.mu)} draws"
        )


def _run_chains(
    key: np.ndarray,
    data: tuple[np.ndarray, ...],
    n_players: int,
    n_bases: int,
    config: ShotDnaConfig,
    chains: int,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Draw the chains one after the other. Return the draws and divergences by chain."""
    player_idx, basis_idx, offset, attempts, makes = data
    mcmc = MCMC(
        NUTS(model, target_accept_prob=config.target_accept),
        num_warmup=config.mcmc_warmup,
        num_samples=config.mcmc_samples,
        num_chains=chains,
        chain_method="sequential",
        progress_bar=False,
    )
    mcmc.run(
        jnp.asarray(key),
        jnp.asarray(player_idx),
        jnp.asarray(basis_idx),
        jnp.asarray(offset),
        jnp.asarray(attempts),
        n_players,
        n_bases,
        config,
        makes=jnp.asarray(makes),
        extra_fields=("diverging",),
    )
    samples = mcmc.get_samples(group_by_chain=True)
    diverging = mcmc.get_extra_fields(group_by_chain=True)["diverging"]
    return {name: np.asarray(value) for name, value in samples.items()}, np.asarray(diverging)


def fit_effects(
    rows: pd.DataFrame,
    *,
    n_bases: int,
    config: ShotDnaConfig,
    workers: int = 1,
    step: str = "player_model",
) -> Posterior:
    """Fit the player effects with NUTS and return the draws and the diagnostics.

    With more than 1 worker, each chain runs in its own process with the same
    program and the same seed as in one process, so the draws are the same. jax
    `chain_method="parallel"` is not used: it compiles a different program, and
    its rounding changes the draws. Each finished chain sends a progress event.
    """
    _check_basis(rows, n_bases)
    player_ids, player_idx = np.unique(rows["player_id"].to_numpy(), return_inverse=True)
    data = (
        player_idx,
        rows["basis_k"].to_numpy() - 1,
        rows["offset"].to_numpy(dtype=float),
        rows["attempts"].to_numpy(dtype=int),
        rows["makes"].to_numpy(dtype=int),
    )
    key = jax.random.PRNGKey(config.seed)
    chains = config.mcmc_chains
    if workers > 1 and chains > 1:
        done = []

        def finished(position: int, result: object) -> None:
            done.append(position)
            progress.emit(progress.Event("progress", step, done=len(done), total=chains))

        parts = in_workers(
            _run_chains,
            [
                (np.asarray(chain_key), data, len(player_ids), n_bases, config, 1)
                for chain_key in jax.random.split(key, chains)
            ],
            workers=workers,
            on_done=finished,
        )
        grouped = {name: np.concatenate([z[name] for z, _ in parts]) for name in parts[0][0]}
        diverging = np.concatenate([d for _, d in parts])
    else:
        grouped, diverging = _run_chains(
            np.asarray(key), data, len(player_ids), n_bases, config, chains
        )

    max_rhat, min_ess = chain_diagnostics(grouped)

    samples = {name: value.reshape(-1, *value.shape[2:]) for name, value in grouped.items()}
    alpha = samples["s_a"][:, None] * samples["z_a"]
    effect = alpha[:, :, None] + samples["s_b"][:, None, :] * samples["z_b"]
    return Posterior(
        player_ids=player_ids,
        mu=samples["mu"],
        alpha=alpha,
        effect=effect,
        max_rhat=max_rhat,
        min_ess=min_ess,
        divergences=int(diverging.sum()),
    )


def _group_matrix(groups: list[np.ndarray], n_groups: int) -> csr_matrix:
    """A matrix that sums the rows into groups. A row can be in more than one group."""
    n_rows = len(groups[0])
    row = np.concatenate([np.arange(n_rows)] * len(groups))
    group = np.concatenate(groups)
    return csr_matrix((np.ones(len(row)), (group, row)), shape=(n_groups, n_rows))


def summarize(rows: pd.DataFrame, post: Posterior) -> pd.DataFrame:
    """One row for each player and basis (0 = all bases), with a 90% interval."""
    n_players, n_bases = post.effect.shape[1:]
    _check_basis(rows, n_bases)
    width = n_bases + 1
    j = np.searchsorted(post.player_ids, rows["player_id"].to_numpy())
    k = rows["basis_k"].to_numpy() - 1
    n = rows["attempts"].to_numpy(dtype=float)
    value = rows["shot_value"].to_numpy(dtype=float)
    offset = rows["offset"].to_numpy(dtype=float)
    makes = rows["makes"].to_numpy(dtype=float)

    G = _group_matrix([j * width + k + 1, j * width], n_players * width)
    attempts = np.asarray(G @ n)
    has_shots = attempts > 0

    draws = len(post.mu)
    points = np.empty((draws, int(has_shots.sum())), dtype=np.float32)
    for start in range(0, draws, _DRAW_CHUNK):
        chunk = np.arange(start, min(start + _DRAW_CHUNK, draws))
        league = offset + post.mu[chunk][:, k]
        player = league + post.effect[chunk][:, j, k]
        gain = (expit(player) - expit(league)) * n * value
        points[chunk] = np.asarray(G @ gain.T).T[:, has_shots]
    per100 = 100 * points / attempts[has_shots].astype(np.float32)

    def on_groups(values: np.ndarray) -> np.ndarray:
        result = np.full(n_players * width, np.nan)
        result[has_shots] = values
        return result

    low, high = np.quantile(per100, [0.05, 0.95], axis=0)
    raw = 100 * np.asarray(G @ (value * (makes - n * expit(offset))))[has_shots]
    effect_mean = np.column_stack([post.alpha.mean(axis=0), post.effect.mean(axis=0)])
    effect_sd = np.column_stack([post.alpha.std(axis=0, ddof=1), post.effect.std(axis=0, ddof=1)])
    return pd.DataFrame(
        {
            "player_id": np.repeat(post.player_ids, width),
            "basis_k": np.tile(np.arange(width), n_players),
            "attempts": attempts.astype(int),
            "effect_mean": effect_mean.ravel().astype(float),
            "effect_sd": effect_sd.ravel().astype(float),
            "pae_per100_mean": on_groups(per100.mean(axis=0)),
            "pae_per100_lo": on_groups(low),
            "pae_per100_hi": on_groups(high),
            "raw_pae_per100": on_groups(raw / attempts[has_shots]),
        }
    )


def _randomized_pit(
    simulated: np.ndarray, observed: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """P(X < y) + V · P(X = y). Without V, integer counts over-cover small groups."""
    below = (simulated < observed).mean(axis=0)
    equal = (simulated == observed).mean(axis=0)
    return below + rng.random(len(observed)) * equal


def _coverage_rows(subgroup: str, pit: np.ndarray) -> list[tuple[str, str, float]]:
    share = float(((pit >= 0.05) & (pit <= 0.95)).mean()) if len(pit) else float("nan")
    return [("coverage_90", subgroup, share), ("n_groups", subgroup, float(len(pit)))]


def _coverage_frame(
    pit_basis: np.ndarray, attempts_basis: np.ndarray, pit_total: np.ndarray
) -> pd.DataFrame:
    rows = _coverage_rows("player_basis", pit_basis)
    for label, low, high in _ATTEMPT_BUCKETS:
        mask = attempts_basis >= low
        if high is not None:
            mask &= attempts_basis <= high
        rows += _coverage_rows(f"player_basis attempts {label}", pit_basis[mask])
    rows += _coverage_rows("player_total", pit_total)
    return pd.DataFrame(rows, columns=["metric", "subgroup", "value"])


def coverage(
    post_a: Posterior, rows_b: pd.DataFrame, *, seed: int, max_draws: int = 2000
) -> pd.DataFrame:
    """The share of held-out groups whose makes are in the 90% predictive interval."""
    known = rows_b[rows_b["player_id"].isin(post_a.player_ids)]
    if known.empty:
        return _coverage_frame(np.empty(0), np.empty(0), np.empty(0))

    n_bases = post_a.effect.shape[2]
    _check_basis(known, n_bases)
    j = np.searchsorted(post_a.player_ids, known["player_id"].to_numpy())
    k = known["basis_k"].to_numpy() - 1
    n = known["attempts"].to_numpy(dtype=int)
    offset = known["offset"].to_numpy(dtype=float)
    makes = known["makes"].to_numpy(dtype=float)

    _, basis_group = np.unique(j * n_bases + k, return_inverse=True)
    _, total_group = np.unique(j, return_inverse=True)
    n_basis, n_total = int(basis_group.max()) + 1, int(total_group.max()) + 1
    G_basis = _group_matrix([basis_group], n_basis)
    G_total = _group_matrix([total_group], n_total)

    draws = len(post_a.mu)
    chosen = np.unique(np.linspace(0, draws - 1, min(draws, max_draws)).astype(int))
    rng = np.random.default_rng(seed)
    sim_basis = np.empty((len(chosen), n_basis), dtype=np.int32)
    sim_total = np.empty((len(chosen), n_total), dtype=np.int32)
    for start in range(0, len(chosen), _DRAW_CHUNK):
        chunk = chosen[start : start + _DRAW_CHUNK]
        log_odds = offset + post_a.mu[chunk][:, k] + post_a.effect[chunk][:, j, k]
        simulated = rng.binomial(n, expit(log_odds.astype(float))).astype(float)
        positions = np.arange(start, start + len(chunk))
        sim_basis[positions] = np.asarray(G_basis @ simulated.T).T
        sim_total[positions] = np.asarray(G_total @ simulated.T).T

    pit_basis = _randomized_pit(sim_basis, np.asarray(G_basis @ makes), rng)
    pit_total = _randomized_pit(sim_total, np.asarray(G_total @ makes), rng)
    return _coverage_frame(pit_basis, np.asarray(G_basis @ n), pit_total)

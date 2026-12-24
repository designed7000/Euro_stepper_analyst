"""Player making model: hierarchical Bayesian effects on top of the league make model."""

from dataclasses import dataclass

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

from esa.modules.shot_dna.config import ShotDnaConfig

_P_MIN = 1e-4
_DRAW_CHUNK = 100  # draws × rows can be too large for memory in one array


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


def fit_effects(rows: pd.DataFrame, *, n_bases: int, config: ShotDnaConfig) -> Posterior:
    """Fit the player effects with NUTS and return the draws and the diagnostics."""
    player_ids, player_idx = np.unique(rows["player_id"].to_numpy(), return_inverse=True)
    mcmc = MCMC(
        NUTS(model, target_accept_prob=config.target_accept),
        num_warmup=config.mcmc_warmup,
        num_samples=config.mcmc_samples,
        num_chains=config.mcmc_chains,
        chain_method="sequential",
        progress_bar=False,
    )
    mcmc.run(
        jax.random.PRNGKey(config.seed),
        jnp.asarray(player_idx),
        jnp.asarray(rows["basis_k"].to_numpy() - 1),
        jnp.asarray(rows["offset"].to_numpy(dtype=float)),
        jnp.asarray(rows["attempts"].to_numpy(dtype=int)),
        len(player_ids),
        n_bases,
        config,
        makes=jnp.asarray(rows["makes"].to_numpy(dtype=int)),
        extra_fields=("diverging",),
    )

    stats = mcmc_summary(mcmc.get_samples(group_by_chain=True), group_by_chain=True)
    max_rhat = max(float(np.nanmax(site["r_hat"])) for site in stats.values())
    min_ess = min(float(np.nanmin(site["n_eff"])) for site in stats.values())

    samples = {name: np.asarray(value) for name, value in mcmc.get_samples().items()}
    alpha = samples["s_a"][:, None] * samples["z_a"]
    effect = alpha[:, :, None] + samples["s_b"][:, None, :] * samples["z_b"]
    return Posterior(
        player_ids=player_ids,
        mu=samples["mu"],
        alpha=alpha,
        effect=effect,
        max_rhat=max_rhat,
        min_ess=min_ess,
        divergences=int(np.sum(np.asarray(mcmc.get_extra_fields()["diverging"]))),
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
    points = 100 * points / attempts[has_shots].astype(np.float32)

    def on_groups(values: np.ndarray) -> np.ndarray:
        result = np.full(n_players * width, np.nan)
        result[has_shots] = values
        return result

    low, high = np.quantile(points, [0.05, 0.95], axis=0)
    raw = 100 * np.asarray(G @ (value * (makes - n * expit(offset))))[has_shots]
    effect_mean = np.column_stack([post.alpha.mean(axis=0), post.effect.mean(axis=0)])
    effect_sd = np.column_stack(
        [post.alpha.std(axis=0, ddof=1), post.effect.std(axis=0, ddof=1)]
    )
    return pd.DataFrame(
        {
            "player_id": np.repeat(post.player_ids, width),
            "basis_k": np.tile(np.arange(width), n_players),
            "attempts": attempts.astype(int),
            "effect_mean": effect_mean.ravel().astype(float),
            "effect_sd": effect_sd.ravel().astype(float),
            "pae_per100_mean": on_groups(points.mean(axis=0)),
            "pae_per100_lo": on_groups(low),
            "pae_per100_hi": on_groups(high),
            "raw_pae_per100": on_groups(raw / attempts[has_shots]),
        }
    )


def _coverage_rows(subgroup: str, simulated: np.ndarray, observed: np.ndarray) -> list[tuple]:
    n_groups = len(observed)
    share = float("nan")
    if n_groups:
        low, high = np.quantile(simulated, [0.05, 0.95], axis=0)
        share = float(((observed >= low) & (observed <= high)).mean())
    return [("coverage_90", subgroup, share), ("n_groups", subgroup, float(n_groups))]


def coverage(
    post_a: Posterior, rows_b: pd.DataFrame, *, seed: int, max_draws: int = 2000
) -> pd.DataFrame:
    """The share of held-out groups whose makes are in the 90% predictive interval."""
    known = rows_b[rows_b["player_id"].isin(post_a.player_ids)]
    columns = ["metric", "subgroup", "value"]
    if known.empty:
        empty = np.empty((0, 0))
        rows = _coverage_rows("player_basis", empty, np.empty(0))
        rows += _coverage_rows("player_total", empty, np.empty(0))
        return pd.DataFrame(rows, columns=columns)

    n_bases = post_a.effect.shape[2]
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

    rows = _coverage_rows("player_basis", sim_basis, np.asarray(G_basis @ makes))
    rows += _coverage_rows("player_total", sim_total, np.asarray(G_total @ makes))
    return pd.DataFrame(rows, columns=columns)

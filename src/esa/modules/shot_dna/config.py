"""Configuration of the Shot DNA module and its version."""

from dataclasses import dataclass
from hashlib import sha256

MODEL_VERSION = "1.0.0"  # change it when model code changes


class ShotDnaError(Exception):
    """The Shot DNA model cannot produce a valid result."""


@dataclass(frozen=True)
class ShotDnaConfig:
    min_shots: int = 200
    min_shots_floor: int = 50
    similar_min_shots_floor: int = 100
    full_season_games: int = 1230
    cell_ft: float = 1.0
    sigmas_ft: tuple[float, ...] = (1.5, 3.0)
    ks: tuple[int, ...] = (4, 6, 8, 10, 12, 14)
    nmf_seeds: int = 4
    nmf_max_iter: int = 500
    stability_min: float = 0.90
    ll_tolerance: float = 0.005
    folds: int = 5
    rare_action_min: int = 50
    hex_radius_ft: float = 1.5
    logit_bin_width: float = 0.1
    mcmc_warmup: int = 1000
    mcmc_samples: int = 1000
    mcmc_chains: int = 4
    target_accept: float = 0.9
    max_rhat_limit: float = 1.05
    max_divergence_share: float = 0.01
    prior_mu: float = 0.2
    prior_alpha: float = 0.3
    prior_beta: float = 0.3
    similar_n: int = 10
    similar_candidates: int = 100
    seed: int = 0


def module_version(config: ShotDnaConfig) -> str:
    """The model version plus a digest of the config: a config change reruns all seasons."""
    return f"{MODEL_VERSION}+{sha256(repr(config).encode()).hexdigest()[:8]}"


def required_shots(
    games_played: int, *, floor: int, is_current: bool, config: ShotDnaConfig
) -> int:
    """The minimum shots to qualify. In the current season it grows with the games played."""
    if not is_current:
        return config.min_shots
    games = min(games_played, config.full_season_games)
    grown = -(-config.min_shots * games // config.full_season_games)  # integer ceiling
    return min(config.min_shots, max(floor, grown))

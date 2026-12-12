"""The registered analysis modules: one line for each module."""

from esa.modules.contract import Module
from esa.modules.shot_dna.config import ShotDnaConfig
from esa.modules.shot_dna.module import ShotDna


def build_modules(shot_dna: ShotDnaConfig | None = None) -> list[Module]:
    """Make each module. `shot_dna` replaces the default settings of Shot DNA."""
    return [ShotDna(shot_dna)]


MODULES: list[Module] = build_modules()
